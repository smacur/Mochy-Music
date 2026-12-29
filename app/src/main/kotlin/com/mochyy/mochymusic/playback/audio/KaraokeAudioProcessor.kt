package com.mochyy.mochymusic.playback.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.AudioProcessor.AudioFormat
import androidx.media3.common.util.UnstableApi
import timber.log.Timber
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

private const val KARAOKE_TAG = "KaraokeAudio"

// Shared ONNX Runtime session & inference workspace so multiple ExoPlayer instances
// (primary, crossmix secondary, quality upgrader) never load duplicate 50+ MB models
// or fight over CPU cores.
internal object KaraokeOnnxRuntime {
    private val loadLock = Any()
    private val loading = AtomicBoolean(false)
    @Volatile private var loadFailed = false
    @Volatile var shared: SharedMdxEngine? = null
        private set

    // Adaptive overlap level (exact Hann^2 COLA for both levels):
    //   0 -> 4x overlap (hop=1920 for nFft=7680 -> 10.04s @48kHz per ONNX call)
    //   1 -> 3x overlap (hop=2560 for nFft=7680 -> 13.44s @48kHz per ONNX call)
    // Switches live mid-song at chunk boundary if thermal throttling pushes RTF > 0.65.
    @Volatile var preferredStepLevel: Int = 0

    private val loaderExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-model-loader").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }

    // Background priority (below Compose UI and AudioTrack) so UI stays 120 Hz smooth.
    val workerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-ai-worker").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }

    fun ensureLoaded(context: Context) {
        if (shared != null || loadFailed) return
        if (!KaraokeModelManager.isModelReady(context)) return
        if (!loading.compareAndSet(false, true)) return

        val appContext = context.applicationContext
        loaderExecutor.execute {
            try {
                val file = KaraokeModelManager.modelFile(appContext)
                if (!file.exists() || file.length() < 1_000_000L) {
                    return@execute
                }
                val env = OrtEnvironment.getEnvironment()
                val cores = Runtime.getRuntime().availableProcessors()
                // Pure MLAS ARM64 NEON/DotProd CPU EP with a single unified threadpool:
                // avoids XNNPACK's NCHW<->NHWC layout transposes around ConvTranspose/InstanceNorm
                // and avoids dual-threadpool contention that triggers SIOP thermal throttling.
                val threads = when {
                    cores >= 8 -> 4
                    cores >= 6 -> 3
                    else -> 2
                }
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                    setMemoryPatternOptimization(true)
                    setCPUArenaAllocator(true)
                    // Disable busy-spinning so threads sleep between ops instead of heating up SoC
                    runCatching { addConfigEntry("session.intra_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.inter_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.set_denormal_as_zero", "1") }
                }
                val session = env.createSession(file.absolutePath, opts)
                val engine = SharedMdxEngine(env, session)
                synchronized(loadLock) {
                    shared?.close()
                    shared = engine
                }
                Timber.tag(KARAOKE_TAG).i(
                    "Karaoke ONNX ready (MLAS CPU, $threads threads): input=${engine.inputName}, " +
                        "dimF=${engine.dimF}, dimT=${engine.dimT}, nFft=${engine.nFft}"
                )
            } catch (e: Throwable) {
                loadFailed = true
                Timber.tag(KARAOKE_TAG).e(e, "Failed to initialize Karaoke ONNX session, using DSP fallback")
            } finally {
                loading.set(false)
            }
        }
    }

    fun unload() {
        synchronized(loadLock) {
            shared?.close()
            shared = null
            loadFailed = false
            preferredStepLevel = 0
        }
    }

    fun reportChunkTiming(elapsedMs: Long, stepSamples: Int, sampleRate: Int, usedStepLevel: Int) {
        if (sampleRate <= 0 || stepSamples <= 0) return
        val audioMs = (stepSamples * 1000L) / sampleRate
        val rtf = if (audioMs > 0L) elapsedMs.toFloat() / audioMs.toFloat() else 0f
        if (rtf > 0.65f && usedStepLevel == 0 && preferredStepLevel == 0) {
            preferredStepLevel = 1
            Timber.tag(KARAOKE_TAG).i(
                "Karaoke live-tuned overlap 4x -> 3x mid-song (elapsed=${elapsedMs}ms for ${audioMs}ms audio)"
            )
        }
    }
}

// Per-player streaming AI Karaoke audio processor:
// - Exact 1:1 input/output pacing after banking a 3-chunk (~30-40s) lookahead cushion, fixing
//   buffer exhaustion during sustained playback (even on 20 ms Opus frames).
// - Live mid-song adaptive overlap switching (4x -> 3x COLA) with zero sample loss or clicks.
// - Compact 16-bit ShortArray chunk storage (50% less RAM & GC pressure).
@UnstableApi
class KaraokeAudioProcessor(
    private val context: Context,
) : AudioProcessor {

    private var inputFormat = AudioFormat.NOT_SET
    private var outputFormat = AudioFormat.NOT_SET
    private var buffer: ByteBuffer = AudioProcessor.EMPTY_BUFFER
    private var outputBuffer: ByteBuffer = AudioProcessor.EMPTY_BUFFER
    private var inputEnded = false
    private var eosDispatched = false

    // Streaming AI state
    private val generation = AtomicInteger(0)
    private val pendingJobs = AtomicInteger(0)
    private val readyQueue = LinkedBlockingQueue<KaraokeReadyChunk>()
    private var currentReady: KaraokeReadyChunk? = null
    private var currentReadyPos = 0

    // Per-stream overlap tail (owned exclusively by workerExecutor for active generation)
    private val overlapTail = KaraokeOverlapTail(FADE_SAMPLES)

    // Active chunk geometry (can switch seamlessly at any chunk boundary mid-song)
    private var activeStepLevel = 0
    private var activeHop = 1920
    private var activeChunkSize = 0
    private var activeStep = 0
    private var aiInL = FloatArray(0)
    private var aiInR = FloatArray(0)
    private var aiInCount = 0
    private var aiSubmittedChunks = 0
    private var aiActive = false

    // Smooth vocal gain ramp to avoid zipper noise when dragging slider
    private var smoothedVocalGain = 0.15f

    // Fallback 4th-order Butterworth LP (140 Hz) + HP (7000 Hz) for Mid channel
    private val lp1 = KaraokeBiquad()
    private val lp2 = KaraokeBiquad()
    private val hp1 = KaraokeBiquad()
    private val hp2 = KaraokeBiquad()

    fun canBypass(): Boolean {
        if (!KaraokeState.enabled || outputFormat == AudioFormat.NOT_SET) {
            if (aiActive) {
                resetAiStreamState()
                aiActive = false
            }
            return true
        }
        return false
    }

    // Pause MediaCodec ingestion once 4 chunks (~40-50s) are queued/ready in the AI pipeline.
    fun isBackpressured(): Boolean {
        if (!aiActive || inputEnded || KaraokeOnnxRuntime.shared == null) return false
        return pendingJobs.get() + readyQueue.size >= MAX_IN_FLIGHT_CHUNKS
    }

    // Non-blocking ~21ms drain called by AudioFxChainProcessor while backpressured.
    fun drainReadyOutput(): ByteBuffer {
        if (outputFormat == AudioFormat.NOT_SET) return AudioProcessor.EMPTY_BUFFER
        val bytesPerFrame = if (inputFormat.encoding == C.ENCODING_PCM_FLOAT) 8 else 4
        val emitted = emitMixedFrames(DRAIN_SLICE_FRAMES, bytesPerFrame)
        return if (emitted > 0) getOutput() else AudioProcessor.EMPTY_BUFFER
    }

    override fun configure(inputAudioFormat: AudioFormat): AudioFormat {
        val supportedEncoding = inputAudioFormat.encoding == C.ENCODING_PCM_16BIT ||
            inputAudioFormat.encoding == C.ENCODING_PCM_FLOAT
        if (!supportedEncoding || inputAudioFormat.channelCount != 2 || inputAudioFormat.sampleRate <= 0) {
            inputFormat = AudioFormat.NOT_SET
            outputFormat = AudioFormat.NOT_SET
            return AudioFormat.NOT_SET
        }
        inputFormat = inputAudioFormat
        outputFormat = inputAudioFormat
        configureFallbackFilters(inputAudioFormat.sampleRate.toFloat())
        resetAiStreamState()
        if (KaraokeState.enabled) {
            KaraokeOnnxRuntime.ensureLoaded(context)
        }
        return outputFormat
    }

    override fun isActive(): Boolean = outputFormat != AudioFormat.NOT_SET

    override fun queueInput(inputBuffer: ByteBuffer) {
        val remaining = inputBuffer.remaining()

        if (KaraokeState.enabled) {
            KaraokeOnnxRuntime.ensureLoaded(context)
        }

        val eng = KaraokeOnnxRuntime.shared
        if (eng == null) {
            if (remaining == 0) return
            processFallback(inputBuffer, remaining)
            return
        }

        if (!aiActive || activeChunkSize == 0) {
            initAiStream(eng)
        }

        val bytesPerFrame = if (inputFormat.encoding == C.ENCODING_PCM_FLOAT) 8 else 4
        val inputFrames = remaining / bytesPerFrame

        // 1. Ingest incoming PCM into chunk accumulator
        if (inputFrames > 0) {
            ingestFrames(inputBuffer, inputFrames, eng)
        }

        // 2. Submit final partial chunk on EOS
        if (inputEnded && !eosDispatched) {
            dispatchEosChunk(eng)
        }

        // 3. Emit output frames with exact rate matching (zero cushion drain bug!):
        //    - While in-flight chunks < TARGET_CUSHION_CHUNKS (3 = ~30-40s ahead), emit small
        //      256-frame slices so ExoPlayer rapidly decodes & feeds chunks #1..#3 while SoC is cool.
        //    - Once cushion >= 3 chunks, emit EXACTLY inputFrames (1:1 pacing: 960 in -> 960 out)
        //      so the lookahead cushion stays rock-solid for the entire song!
        val inFlight = pendingJobs.get() + readyQueue.size
        val targetEmit = when {
            inputEnded -> EOS_DRAIN_SLICE_FRAMES
            inFlight < TARGET_CUSHION_CHUNKS -> {
                if (inputFrames > 0) min(inputFrames, FAST_INGEST_EMIT_FRAMES) else FAST_INGEST_EMIT_FRAMES
            }
            else -> if (inputFrames > 0) inputFrames else DRAIN_SLICE_FRAMES
        }

        val emitted = emitMixedFrames(targetEmit, bytesPerFrame)
        if (emitted == 0) {
            outputBuffer = AudioProcessor.EMPTY_BUFFER
        }
    }

    private fun initAiStream(eng: SharedMdxEngine) {
        resetAiStreamState()
        applyStepLevel(eng, KaraokeOnnxRuntime.preferredStepLevel, preserveSamples = 0)
        aiActive = true
        smoothedVocalGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
    }

    private fun applyStepLevel(eng: SharedMdxEngine, stepLevel: Int, preserveSamples: Int) {
        val newHop = eng.resolveHop(stepLevel)
        val newChunkSize = newHop * (eng.dimT - 1)
        val newStep = newChunkSize - 2 * MARGIN_SAMPLES
        activeStepLevel = stepLevel
        activeHop = newHop
        activeChunkSize = newChunkSize
        activeStep = newStep
        if (aiInL.size < newChunkSize) {
            val nextL = FloatArray(newChunkSize)
            val nextR = FloatArray(newChunkSize)
            if (preserveSamples > 0) {
                System.arraycopy(aiInL, 0, nextL, 0, preserveSamples)
                System.arraycopy(aiInR, 0, nextR, 0, preserveSamples)
            }
            aiInL = nextL
            aiInR = nextR
        }
    }

    private fun ingestFrames(inputBuffer: ByteBuffer, inputFrames: Int, eng: SharedMdxEngine) {
        val isFloat = inputFormat.encoding == C.ENCODING_PCM_FLOAT
        val keep = 2 * MARGIN_SAMPLES

        var remainingFrames = inputFrames
        while (remainingFrames > 0) {
            val chunkSize = activeChunkSize
            val step = activeStep
            val take = min(remainingFrames, chunkSize - aiInCount)
            if (isFloat) {
                for (i in 0 until take) {
                    aiInL[aiInCount + i] = inputBuffer.float
                    aiInR[aiInCount + i] = inputBuffer.float
                }
            } else {
                for (i in 0 until take) {
                    aiInL[aiInCount + i] = inputBuffer.short.toFloat() * (1f / 32768f)
                    aiInR[aiInCount + i] = inputBuffer.short.toFloat() * (1f / 32768f)
                }
            }
            aiInCount += take
            remainingFrames -= take

            if (aiInCount == chunkSize) {
                val chunkL = aiInL.copyOf(chunkSize)
                val chunkR = aiInR.copyOf(chunkSize)
                submitChunkJob(
                    eng = eng,
                    chunkL = chunkL,
                    chunkR = chunkR,
                    validLen = chunkSize,
                    isEos = false,
                    usedHop = activeHop,
                    usedStep = step,
                    usedStepLevel = activeStepLevel,
                )
                System.arraycopy(aiInL, step, aiInL, 0, keep)
                System.arraycopy(aiInR, step, aiInR, 0, keep)
                aiInCount = keep

                // Seamlessly apply mid-song adaptive overlap change at chunk boundary
                val desiredLevel = KaraokeOnnxRuntime.preferredStepLevel
                if (desiredLevel != activeStepLevel) {
                    applyStepLevel(eng, desiredLevel, preserveSamples = keep)
                }
            }
        }
    }

    private fun dispatchEosChunk(eng: SharedMdxEngine) {
        eosDispatched = true
        val minNeeded = if (aiSubmittedChunks > 0) MARGIN_SAMPLES - FADE_SAMPLES else 0
        if (aiInCount > minNeeded) {
            val chunkSize = activeChunkSize
            val chunkL = FloatArray(chunkSize)
            val chunkR = FloatArray(chunkSize)
            System.arraycopy(aiInL, 0, chunkL, 0, aiInCount)
            System.arraycopy(aiInR, 0, chunkR, 0, aiInCount)
            submitChunkJob(
                eng = eng,
                chunkL = chunkL,
                chunkR = chunkR,
                validLen = aiInCount,
                isEos = true,
                usedHop = activeHop,
                usedStep = activeStep,
                usedStepLevel = activeStepLevel,
            )
            aiInCount = 0
        }
    }

    private fun submitChunkJob(
        eng: SharedMdxEngine,
        chunkL: FloatArray,
        chunkR: FloatArray,
        validLen: Int,
        isEos: Boolean,
        usedHop: Int,
        usedStep: Int,
        usedStepLevel: Int,
    ) {
        val gen = generation.get()
        val idx = aiSubmittedChunks++
        val sampleRate = inputFormat.sampleRate
        pendingJobs.incrementAndGet()

        KaraokeOnnxRuntime.workerExecutor.execute {
            try {
                if (gen != generation.get()) return@execute
                val tStart = System.nanoTime()
                val ready = eng.processChunk(
                    chunkL = chunkL,
                    chunkR = chunkR,
                    validLen = validLen,
                    chunkIdx = idx,
                    isEos = isEos,
                    hop = usedHop,
                    margin = MARGIN_SAMPLES,
                    fade = FADE_SAMPLES,
                    tail = overlapTail,
                    isCancelled = { gen != generation.get() },
                )
                val elapsedMs = (System.nanoTime() - tStart) / 1_000_000L
                if (ready != null && ready.length > 0 && gen == generation.get()) {
                    if (!isEos) {
                        KaraokeOnnxRuntime.reportChunkTiming(elapsedMs, usedStep, sampleRate, usedStepLevel)
                    }
                    readyQueue.offer(ready)
                }
            } catch (e: Throwable) {
                Timber.tag(KARAOKE_TAG).e(e, "ONNX inference failed on chunk #$idx, passing original audio")
                if (gen == generation.get()) {
                    val passthroughLen = if (idx == 0) {
                        if (isEos) validLen else chunkL.size - MARGIN_SAMPLES - FADE_SAMPLES
                    } else {
                        if (isEos) (validLen - (MARGIN_SAMPLES - FADE_SAMPLES)).coerceAtLeast(0) else usedStep
                    }
                    if (passthroughLen > 0) {
                        val start = if (idx == 0) 0 else MARGIN_SAMPLES - FADE_SAMPLES
                        val ml = ShortArray(passthroughLen)
                        val mr = ShortArray(passthroughLen)
                        val copyLen = min(passthroughLen, (chunkL.size - start).coerceAtLeast(0))
                        for (i in 0 until copyLen) {
                            ml[i] = (chunkL[start + i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                            mr[i] = (chunkR[start + i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                        }
                        readyQueue.offer(
                            KaraokeReadyChunk(ml, mr, ShortArray(passthroughLen), ShortArray(passthroughLen))
                        )
                    }
                }
            } finally {
                pendingJobs.decrementAndGet()
            }
        }
    }

    private fun emitMixedFrames(maxFrames: Int, bytesPerFrame: Int): Int {
        if (currentReady == null) {
            currentReady = readyQueue.poll()
            currentReadyPos = 0
        }
        if (currentReady == null) return 0

        val outBytesNeeded = maxFrames * bytesPerFrame
        if (buffer.capacity() < outBytesNeeded) {
            buffer = ByteBuffer.allocateDirect(outBytesNeeded).order(ByteOrder.nativeOrder())
        } else {
            buffer.clear()
        }

        val isFloat = inputFormat.encoding == C.ENCODING_PCM_FLOAT
        val targetGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
        val invMix = 1f / 32767f
        val invVoc = 1f / 16383f
        var written = 0

        while (written < maxFrames) {
            var cur = currentReady
            if (cur == null) {
                cur = readyQueue.poll()
                currentReady = cur
                currentReadyPos = 0
                if (cur == null) break
            }
            val avail = cur.length - currentReadyPos
            if (avail <= 0) {
                currentReady = null
                currentReadyPos = 0
                continue
            }
            val take = min(maxFrames - written, avail)
            val mL = cur.mixL
            val mR = cur.mixR
            val vL = cur.vocL
            val vR = cur.vocR
            var pos = currentReadyPos
            var g = smoothedVocalGain

            if (isFloat) {
                for (i in 0 until take) {
                    g += (targetGain - g) * 0.002f
                    val remove = 1f - g
                    val oL = (mL[pos] * invMix - vL[pos] * invVoc * remove).coerceIn(-1f, 1f)
                    val oR = (mR[pos] * invMix - vR[pos] * invVoc * remove).coerceIn(-1f, 1f)
                    buffer.putFloat(oL)
                    buffer.putFloat(oR)
                    pos++
                }
            } else {
                for (i in 0 until take) {
                    g += (targetGain - g) * 0.002f
                    val remove = 1f - g
                    val oL = ((mL[pos] * invMix - vL[pos] * invVoc * remove).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val oR = ((mR[pos] * invMix - vR[pos] * invVoc * remove).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    buffer.putShort(oL)
                    buffer.putShort(oR)
                    pos++
                }
            }
            smoothedVocalGain = g
            currentReadyPos = pos
            written += take
            if (currentReadyPos >= cur.length) {
                currentReady = null
                currentReadyPos = 0
            }
        }

        if (written > 0) {
            buffer.flip()
            outputBuffer = buffer
        }
        return written
    }

    // --- Upgraded 4th-order DSP fallback (only while model is not downloaded or initializing) ---

    private fun processFallback(inputBuffer: ByteBuffer, remaining: Int) {
        if (buffer.capacity() < remaining) {
            buffer = ByteBuffer.allocateDirect(remaining).order(ByteOrder.nativeOrder())
        } else {
            buffer.clear()
        }

        val targetGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
        when (inputFormat.encoding) {
            C.ENCODING_PCM_16BIT -> {
                val frames = remaining / 4
                var g = smoothedVocalGain
                for (i in 0 until frames) {
                    g += (targetGain - g) * 0.002f
                    val l = inputBuffer.short.toFloat() * (1f / 32768f)
                    val r = inputBuffer.short.toFloat() * (1f / 32768f)
                    val mid = 0.5f * (l + r)
                    val side = 0.5f * (l - r)
                    val lowMid = lp2.process(lp1.process(mid))
                    val highMid = hp2.process(hp1.process(mid))
                    val keepMid = lowMid + highMid
                    val newMid = keepMid + (mid - keepMid) * g
                    buffer.putShort(((newMid + side).coerceIn(-1f, 1f) * 32767f).toInt().toShort())
                    buffer.putShort(((newMid - side).coerceIn(-1f, 1f) * 32767f).toInt().toShort())
                }
                smoothedVocalGain = g
            }
            C.ENCODING_PCM_FLOAT -> {
                val frames = remaining / 8
                var g = smoothedVocalGain
                for (i in 0 until frames) {
                    g += (targetGain - g) * 0.002f
                    val l = inputBuffer.float
                    val r = inputBuffer.float
                    val mid = 0.5f * (l + r)
                    val side = 0.5f * (l - r)
                    val lowMid = lp2.process(lp1.process(mid))
                    val highMid = hp2.process(hp1.process(mid))
                    val keepMid = lowMid + highMid
                    val newMid = keepMid + (mid - keepMid) * g
                    buffer.putFloat((newMid + side).coerceIn(-1f, 1f))
                    buffer.putFloat((newMid - side).coerceIn(-1f, 1f))
                }
                smoothedVocalGain = g
            }
            else -> buffer.put(inputBuffer)
        }
        buffer.flip()
        outputBuffer = buffer
    }

    private fun configureFallbackFilters(sampleRate: Float) {
        val q = (1.0 / sqrt(2.0)).toFloat()
        lp1.setLowPass(sampleRate, 140f, q)
        lp2.setLowPass(sampleRate, 140f, q)
        hp1.setHighPass(sampleRate, 7000f, q)
        hp2.setHighPass(sampleRate, 7000f, q)
        resetFallbackFilters()
    }

    private fun resetFallbackFilters() {
        lp1.reset(); lp2.reset(); hp1.reset(); hp2.reset()
    }

    private fun resetAiStreamState() {
        generation.incrementAndGet()
        readyQueue.clear()
        currentReady = null
        currentReadyPos = 0
        aiInCount = 0
        aiSubmittedChunks = 0
        eosDispatched = false
        activeChunkSize = 0
        activeStep = 0
    }

    override fun queueEndOfStream() {
        inputEnded = true
        val eng = KaraokeOnnxRuntime.shared
        if (aiActive && eng != null && !eosDispatched) {
            dispatchEosChunk(eng)
        }
    }

    override fun getOutput(): ByteBuffer {
        val out = outputBuffer
        outputBuffer = AudioProcessor.EMPTY_BUFFER
        return out
    }

    override fun isEnded(): Boolean {
        if (!inputEnded || outputBuffer !== AudioProcessor.EMPTY_BUFFER) return false
        if (!aiActive || KaraokeOnnxRuntime.shared == null) return true
        return eosDispatched && currentReady == null && readyQueue.isEmpty() && pendingJobs.get() == 0
    }

    @Deprecated("Deprecated in Java")
    override fun flush() {
        outputBuffer = AudioProcessor.EMPTY_BUFFER
        inputEnded = false
        resetFallbackFilters()
        resetAiStreamState()
        aiActive = false
        if (!KaraokeModelManager.isModelReady(context)) {
            KaraokeOnnxRuntime.unload()
        }
    }

    override fun reset() {
        flush()
        buffer = AudioProcessor.EMPTY_BUFFER
        inputFormat = AudioFormat.NOT_SET
        outputFormat = AudioFormat.NOT_SET
        aiInL = FloatArray(0)
        aiInR = FloatArray(0)
    }

    private companion object {
        const val MARGIN_SAMPLES = 3840
        const val FADE_SAMPLES = 2048
        const val TARGET_CUSHION_CHUNKS = 3
        const val MAX_IN_FLIGHT_CHUNKS = 4
        const val DRAIN_SLICE_FRAMES = 1024
        const val EOS_DRAIN_SLICE_FRAMES = 2048
        const val FAST_INGEST_EMIT_FRAMES = 256
    }
}

// Compact 16-bit chunk storage (50% less RAM & GC than FloatArray):
// mixL/mixR stored at full scale (32767f -> [-1, +1]), vocL/vocR at half scale (16383f -> [-2, +2])
internal class KaraokeReadyChunk(
    val mixL: ShortArray,
    val mixR: ShortArray,
    val vocL: ShortArray,
    val vocR: ShortArray,
) {
    val length: Int get() = mixL.size
}

internal class KaraokeOverlapTail(fade: Int) {
    val mixL = FloatArray(fade)
    val mixR = FloatArray(fade)
    val vocL = FloatArray(fade)
    val vocR = FloatArray(fade)

    fun clear() {
        mixL.fill(0f)
        mixR.fill(0f)
        vocL.fill(0f)
        vocR.fill(0f)
    }
}

private class KaraokeBiquad {
    private var b0 = 0f; private var b1 = 0f; private var b2 = 0f
    private var a1 = 0f; private var a2 = 0f
    private var x1 = 0f; private var x2 = 0f; private var y1 = 0f; private var y2 = 0f

    fun setLowPass(sr: Float, fc: Float, q: Float) {
        val w = (2.0 * PI * fc / sr).toFloat()
        val c = cos(w)
        val alpha = sin(w) / (2f * q)
        val a0 = 1f + alpha
        b0 = ((1f - c) * 0.5f) / a0
        b1 = (1f - c) / a0
        b2 = ((1f - c) * 0.5f) / a0
        a1 = (-2f * c) / a0
        a2 = (1f - alpha) / a0
    }

    fun setHighPass(sr: Float, fc: Float, q: Float) {
        val w = (2.0 * PI * fc / sr).toFloat()
        val c = cos(w)
        val alpha = sin(w) / (2f * q)
        val a0 = 1f + alpha
        b0 = ((1f + c) * 0.5f) / a0
        b1 = (-(1f + c)) / a0
        b2 = ((1f + c) * 0.5f) / a0
        a1 = (-2f * c) / a0
        a2 = (1f - alpha) / a0
    }

    fun process(x: Float): Float {
        val y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1; x1 = x
        y2 = y1; y1 = y
        return y
    }

    fun reset() {
        x1 = 0f; x2 = 0f; y1 = 0f; y2 = 0f
    }
}

// Shared UVR-MDX-NET ONNX inference engine with factored Radix-3x5x512 FFT & COLA overlap-add
internal class SharedMdxEngine(
    private val env: OrtEnvironment,
    private val session: OrtSession,
) {
    private val inferLock = Any()
    @Volatile private var closed = false

    val inputName: String
    val dimF: Int
    val dimT: Int
    val nFft: Int
    private val pad: Int
    private val window: FloatArray
    private val fft: FastMixedRadixFft

    // Reusable inference buffers (guarded by inferLock)
    private val planeSize: Int
    private val inArr: FloatArray
    private val outArr: FloatArray
    private val inDirectBuf: FloatBuffer
    private val zRe: FloatArray
    private val zIm: FloatArray

    // Dynamic buffers sized to active hop
    private var cachedHop = -1
    private var cachedChunkSize = 0
    private var cachedTotalPadLen = 0
    private var invWsum = FloatArray(0)
    private var accL = FloatArray(0)
    private var accR = FloatArray(0)
    private var stemL = FloatArray(0)
    private var stemR = FloatArray(0)

    private var modelOutputsVocals = true
    private var polarityLocked = false
    private val compensate = 1.035f

    init {
        val entry = session.inputInfo.entries.first()
        inputName = entry.key
        val shape = (entry.value.info as? TensorInfo)?.shape
        dimF = shape?.getOrNull(2)?.toInt()?.takeIf { it > 0 } ?: 2048
        dimT = shape?.getOrNull(3)?.toInt()?.takeIf { it > 0 } ?: 256
        nFft = when (dimF) {
            2048 -> 7680
            3072 -> 6144
            else -> (dimF * 2).coerceAtLeast(4096)
        }
        pad = nFft / 2
        window = FloatArray(nFft) { n ->
            (0.5 * (1.0 - cos(2.0 * PI * n / nFft))).toFloat()
        }
        fft = FastMixedRadixFft(nFft)
        planeSize = dimF * dimT
        inArr = FloatArray(4 * planeSize)
        outArr = FloatArray(4 * planeSize)
        inDirectBuf = ByteBuffer.allocateDirect(4 * planeSize * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        zRe = FloatArray(nFft)
        zIm = FloatArray(nFft)
    }

    fun resolveHop(stepLevel: Int): Int {
        return when (nFft) {
            7680 -> if (stepLevel >= 1) 2560 else 1920
            6144 -> if (stepLevel >= 1) 2048 else 1536
            else -> 1024
        }
    }

    private fun ensureHopBuffers(hop: Int) {
        if (cachedHop == hop) return
        cachedHop = hop
        cachedChunkSize = hop * (dimT - 1)
        cachedTotalPadLen = cachedChunkSize + 2 * pad
        val wsum = DoubleArray(cachedTotalPadLen)
        for (t in 0 until dimT) {
            val s = t * hop
            for (n in 0 until nFft) {
                val wv = window[n].toDouble()
                wsum[s + n] += wv * wv
            }
        }
        invWsum = FloatArray(cachedChunkSize) { i ->
            val d = wsum[pad + i]
            if (d > 1e-8) (1.0 / d).toFloat() else 0f
        }
        accL = FloatArray(cachedTotalPadLen)
        accR = FloatArray(cachedTotalPadLen)
        stemL = FloatArray(cachedChunkSize)
        stemR = FloatArray(cachedChunkSize)
    }

    fun processChunk(
        chunkL: FloatArray,
        chunkR: FloatArray,
        validLen: Int,
        chunkIdx: Int,
        isEos: Boolean,
        hop: Int,
        margin: Int,
        fade: Int,
        tail: KaraokeOverlapTail,
        isCancelled: () -> Boolean,
    ): KaraokeReadyChunk? = synchronized(inferLock) {
        if (closed || isCancelled()) return null
        ensureHopBuffers(hop)
        val chunkSize = cachedChunkSize
        if (chunkL.size != chunkSize || chunkR.size != chunkSize) return null
        if (chunkIdx == 0) tail.clear()

        val t0 = System.nanoTime()
        val p0 = 0
        val p1 = planeSize
        val p2 = 2 * planeSize
        val p3 = 3 * planeSize

        // 1. Fast forward stereo STFT (packed L + j*R -> 1 complex FFT per frame)
        for (t in 0 until dimT) {
            val base = t * hop - pad
            for (i in 0 until nFft) {
                var idx = base + i
                if (idx < 0) idx = -idx
                else if (idx >= chunkSize) idx = 2 * chunkSize - 2 - idx
                val wv = window[i]
                zRe[i] = chunkL[idx] * wv
                zIm[i] = chunkR[idx] * wv
            }
            fft.transform(zRe, zIm, inverse = false)
            for (f in 0 until dimF) {
                val nf = if (f == 0) 0 else nFft - f
                val outIdx = f * dimT + t
                inArr[p0 + outIdx] = 0.5f * (zRe[f] + zRe[nf])
                inArr[p1 + outIdx] = 0.5f * (zIm[f] - zIm[nf])
                inArr[p2 + outIdx] = 0.5f * (zIm[f] + zIm[nf])
                inArr[p3 + outIdx] = 0.5f * (-zRe[f] + zRe[nf])
            }
        }
        val tStft = System.nanoTime()
        if (closed || isCancelled()) return null

        // 2. ONNX MDX-Net inference
        inDirectBuf.clear()
        inDirectBuf.put(inArr)
        inDirectBuf.flip()
        val tensorShape = longArrayOf(1L, 4L, dimF.toLong(), dimT.toLong())
        OnnxTensor.createTensor(env, inDirectBuf, tensorShape).use { inputTensor ->
            session.run(Collections.singletonMap(inputName, inputTensor)).use { result ->
                val outTensor = result.get(0) as OnnxTensor
                val outFb = outTensor.floatBuffer
                outFb.rewind()
                val count = min(outArr.size, outFb.remaining())
                outFb.get(outArr, 0, count)
            }
        }
        val tOnnx = System.nanoTime()
        if (closed || isCancelled()) return null

        // 3. Auto-detect stem polarity (Vocals vs Instrumental) via sub-bass bins 5..18
        if (!polarityLocked) {
            var bassOut = 0.0
            var bassRes = 0.0
            val fEnd = min(18, dimF)
            for (f in 5 until fEnd) {
                val row = f * dimT
                for (t in 0 until dimT) {
                    val idx = row + t
                    val y0 = outArr[p0 + idx]; val y1 = outArr[p1 + idx]
                    val y2 = outArr[p2 + idx]; val y3 = outArr[p3 + idx]
                    val r0 = inArr[p0 + idx] - y0; val r1 = inArr[p1 + idx] - y1
                    val r2 = inArr[p2 + idx] - y2; val r3 = inArr[p3 + idx] - y3
                    bassOut += (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3).toDouble()
                    bassRes += (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3).toDouble()
                }
            }
            val maxBass = if (bassOut > bassRes) bassOut else bassRes
            if (maxBass > 1e2) {
                if (bassOut < bassRes * 0.35) {
                    modelOutputsVocals = true
                    polarityLocked = true
                    Timber.tag(KARAOKE_TAG).i(
                        "Detected ONNX stem polarity: VOCALS (bassOut=${bassOut.toLong()}, bassRes=${bassRes.toLong()})"
                    )
                } else if (bassRes < bassOut * 0.35) {
                    modelOutputsVocals = false
                    polarityLocked = true
                    Timber.tag(KARAOKE_TAG).i(
                        "Detected ONNX stem polarity: INSTRUMENTAL (bassOut=${bassOut.toLong()}, bassRes=${bassRes.toLong()})"
                    )
                }
            }
        }

        // 4. Fast inverse stereo STFT
        accL.fill(0f)
        accR.fill(0f)
        val half = nFft / 2
        val maxF = min(dimF, half)
        for (t in 0 until dimT) {
            zRe.fill(0f)
            zIm.fill(0f)
            run {
                val lr = outArr[p0 + t]; val li = outArr[p1 + t]
                val rr = outArr[p2 + t]; val ri = outArr[p3 + t]
                zRe[0] = lr - ri
                zIm[0] = li + rr
            }
            for (f in 1 until maxF) {
                val idx = f * dimT + t
                val lr = outArr[p0 + idx]; val li = outArr[p1 + idx]
                val rr = outArr[p2 + idx]; val ri = outArr[p3 + idx]
                zRe[f] = lr - ri
                zIm[f] = li + rr
                zRe[nFft - f] = lr + ri
                zIm[nFft - f] = -li + rr
            }
            fft.transform(zRe, zIm, inverse = true)
            val s = t * hop
            for (i in 0 until nFft) {
                val wv = window[i]
                accL[s + i] += zRe[i] * wv
                accR[s + i] += zIm[i] * wv
            }
        }

        if (modelOutputsVocals) {
            for (i in 0 until chunkSize) {
                val scale = invWsum[i] * compensate
                stemL[i] = accL[pad + i] * scale
                stemR[i] = accR[pad + i] * scale
            }
        } else {
            for (i in 0 until chunkSize) {
                val scale = invWsum[i] * compensate
                stemL[i] = chunkL[i] - accL[pad + i] * scale
                stemR[i] = chunkR[i] - accR[pad + i] * scale
            }
        }

        val tEnd = System.nanoTime()
        Timber.tag(KARAOKE_TAG).i(
            "ONNX chunk #$chunkIdx hop=$hop stft=${(tStft - t0) / 1_000_000L}ms " +
                "onnx=${(tOnnx - tStft) / 1_000_000L}ms istft=${(tEnd - tOnnx) / 1_000_000L}ms " +
                "total=${(tEnd - t0) / 1_000_000L}ms"
        )

        return buildReadyChunk(chunkL, chunkR, stemL, stemR, chunkSize, validLen, chunkIdx, isEos, margin, fade, tail)
    }

    private fun packMix(v: Float): Short = (v.coerceIn(-1f, 1f) * 32767f).toInt().toShort()

    private fun packVoc(v: Float): Short = (v * 16383f).coerceIn(-32767f, 32767f).toInt().toShort()

    private fun buildReadyChunk(
        mixL: FloatArray,
        mixR: FloatArray,
        vocL: FloatArray,
        vocR: FloatArray,
        chunkSize: Int,
        validLen: Int,
        chunkIdx: Int,
        isEos: Boolean,
        margin: Int,
        fade: Int,
        tail: KaraokeOverlapTail,
    ): KaraokeReadyChunk {
        if (chunkIdx == 0) {
            val emitLen = if (isEos) validLen else chunkSize - margin - fade
            val outML = ShortArray(emitLen)
            val outMR = ShortArray(emitLen)
            val outVL = ShortArray(emitLen)
            val outVR = ShortArray(emitLen)
            for (i in 0 until emitLen) {
                outML[i] = packMix(mixL[i])
                outMR[i] = packMix(mixR[i])
                outVL[i] = packVoc(vocL[i])
                outVR[i] = packVoc(vocR[i])
            }
            if (!isEos) {
                System.arraycopy(mixL, emitLen, tail.mixL, 0, fade)
                System.arraycopy(mixR, emitLen, tail.mixR, 0, fade)
                System.arraycopy(vocL, emitLen, tail.vocL, 0, fade)
                System.arraycopy(vocR, emitLen, tail.vocR, 0, fade)
            }
            return KaraokeReadyChunk(outML, outMR, outVL, outVR)
        }

        val fadeStart = margin - fade
        val cfEnd = if (isEos) min(margin, validLen) else margin
        val cfLen = (cfEnd - fadeStart).coerceAtLeast(0)
        val bodyStart = margin
        val bodyEnd = if (isEos) validLen else chunkSize - margin - fade
        val bodyLen = (bodyEnd - bodyStart).coerceAtLeast(0)
        val totalOut = cfLen + bodyLen

        val outML = ShortArray(totalOut)
        val outMR = ShortArray(totalOut)
        val outVL = ShortArray(totalOut)
        val outVR = ShortArray(totalOut)

        val invFade = 1f / fade.toFloat()
        for (i in 0 until cfLen) {
            val wCur = i * invFade
            val wPrev = 1f - wCur
            val src = fadeStart + i
            outML[i] = packMix(tail.mixL[i] * wPrev + mixL[src] * wCur)
            outMR[i] = packMix(tail.mixR[i] * wPrev + mixR[src] * wCur)
            outVL[i] = packVoc(tail.vocL[i] * wPrev + vocL[src] * wCur)
            outVR[i] = packVoc(tail.vocR[i] * wPrev + vocR[src] * wCur)
        }

        for (i in 0 until bodyLen) {
            val src = bodyStart + i
            val dst = cfLen + i
            outML[dst] = packMix(mixL[src])
            outMR[dst] = packMix(mixR[src])
            outVL[dst] = packVoc(vocL[src])
            outVR[dst] = packVoc(vocR[src])
        }

        if (!isEos) {
            System.arraycopy(mixL, bodyEnd, tail.mixL, 0, fade)
            System.arraycopy(mixR, bodyEnd, tail.mixR, 0, fade)
            System.arraycopy(vocL, bodyEnd, tail.vocL, 0, fade)
            System.arraycopy(vocR, bodyEnd, tail.vocR, 0, fade)
        }

        return KaraokeReadyChunk(outML, outMR, outVL, outVR)
    }

    fun close() = synchronized(inferLock) {
        if (!closed) {
            closed = true
            runCatching { session.close() }
        }
    }
}

// Allocation-free factored Cooley-Tukey FFT:
// - N = 7680 = 3 * 5 * 512 (unrolled Radix-3 x Radix-5 + precomputed Radix-2 twiddles)
// - N = 6144 = 3 * 2048 (unrolled Radix-3 + precomputed Radix-2 twiddles)
// - N = power-of-2 (precomputed Radix-2 twiddles)
private class FastMixedRadixFft(private val n: Int) {
    private val p: Int = n and -n
    private val m: Int = n / p
    private val bitRev = IntArray(p)
    private val subRe = Array(m) { FloatArray(p) }
    private val subIm = Array(m) { FloatArray(p) }
    private val twRe = FloatArray(m * p)
    private val twIm = FloatArray(m * p)

    private val r2TwRe: Array<FloatArray>
    private val r2TwIm: Array<FloatArray>

    private val w15Re = FloatArray(15)
    private val w15Im = FloatArray(15)
    private val tmpRe = FloatArray(m)
    private val tmpIm = FloatArray(m)
    private val gRe = FloatArray(15)
    private val gIm = FloatArray(15)

    private val dftRe = if (m != 1 && m != 3 && m != 15) FloatArray(m * m) else FloatArray(0)
    private val dftIm = if (m != 1 && m != 3 && m != 15) FloatArray(m * m) else FloatArray(0)

    private val c3 = -0.5f
    private val s3 = (-sqrt(3.0) / 2.0).toFloat()
    private val c51 = cos(2.0 * PI / 5.0).toFloat()
    private val s51 = (-sin(2.0 * PI / 5.0)).toFloat()
    private val c52 = cos(4.0 * PI / 5.0).toFloat()
    private val s52 = (-sin(4.0 * PI / 5.0)).toFloat()

    init {
        val bits = p.countTrailingZeroBits()
        for (i in 0 until p) {
            var r = 0
            var x = i
            for (b in 0 until bits) {
                r = (r shl 1) or (x and 1)
                x = x ushr 1
            }
            bitRev[i] = r
        }
        r2TwRe = Array(bits) { stage ->
            val half = 1 shl stage
            val len = half shl 1
            FloatArray(half) { k -> cos(-2.0 * PI * k / len).toFloat() }
        }
        r2TwIm = Array(bits) { stage ->
            val half = 1 shl stage
            val len = half shl 1
            FloatArray(half) { k -> sin(-2.0 * PI * k / len).toFloat() }
        }
        for (r in 0 until m) {
            for (k in 0 until p) {
                val ang = -2.0 * PI * r * k / n
                twRe[r * p + k] = cos(ang).toFloat()
                twIm[r * p + k] = sin(ang).toFloat()
            }
        }
        for (r3 in 0 until 3) {
            for (q5 in 0 until 5) {
                val ang = -2.0 * PI * r3 * q5 / 15.0
                w15Re[r3 * 5 + q5] = cos(ang).toFloat()
                w15Im[r3 * 5 + q5] = sin(ang).toFloat()
            }
        }
        if (dftRe.isNotEmpty()) {
            for (q in 0 until m) {
                for (r in 0 until m) {
                    val ang = -2.0 * PI * r * q / m
                    dftRe[q * m + r] = cos(ang).toFloat()
                    dftIm[q * m + r] = sin(ang).toFloat()
                }
            }
        }
    }

    private fun radix2(re: FloatArray, im: FloatArray, imSign: Float) {
        for (i in 0 until p) {
            val j = bitRev[i]
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        val stages = r2TwRe.size
        for (stage in 0 until stages) {
            val half = 1 shl stage
            val len = half shl 1
            val wre = r2TwRe[stage]
            val wim = r2TwIm[stage]
            var i = 0
            while (i < p) {
                for (k in 0 until half) {
                    val idx1 = i + k
                    val idx2 = idx1 + half
                    val wr = wre[k]
                    val wi = wim[k] * imSign
                    val vr = re[idx2]
                    val vi = im[idx2]
                    val tr = vr * wr - vi * wi
                    val ti = vr * wi + vi * wr
                    val ur = re[idx1]
                    val ui = im[idx1]
                    re[idx1] = ur + tr
                    im[idx1] = ui + ti
                    re[idx2] = ur - tr
                    im[idx2] = ui - ti
                }
                i += len
            }
        }
    }

    fun transform(re: FloatArray, im: FloatArray, inverse: Boolean) {
        val imSign = if (inverse) -1f else 1f
        if (m == 1) {
            radix2(re, im, imSign)
            if (inverse) {
                val invN = 1f / n.toFloat()
                for (i in 0 until n) {
                    re[i] *= invN
                    im[i] *= invN
                }
            }
            return
        }

        for (r in 0 until m) {
            val sr = subRe[r]
            val si = subIm[r]
            var src = r
            for (k in 0 until p) {
                sr[k] = re[src]
                si[k] = im[src]
                src += m
            }
            radix2(sr, si, imSign)
        }

        val invN = if (inverse) 1f / n.toFloat() else 1f
        val ss3 = s3 * imSign
        val ss51 = s51 * imSign
        val ss52 = s52 * imSign

        when (m) {
            15 -> {
                for (k in 0 until p) {
                    for (r in 0 until 15) {
                        val twIdx = r * p + k
                        val c = twRe[twIdx]
                        val s = twIm[twIdx] * imSign
                        val sr = subRe[r][k]
                        val si = subIm[r][k]
                        tmpRe[r] = sr * c - si * s
                        tmpIm[r] = sr * s + si * c
                    }
                    for (r3 in 0 until 3) {
                        val x0r = tmpRe[r3]; val x0i = tmpIm[r3]
                        val x1r = tmpRe[r3 + 3]; val x1i = tmpIm[r3 + 3]
                        val x2r = tmpRe[r3 + 6]; val x2i = tmpIm[r3 + 6]
                        val x3r = tmpRe[r3 + 9]; val x3i = tmpIm[r3 + 9]
                        val x4r = tmpRe[r3 + 12]; val x4i = tmpIm[r3 + 12]

                        val t1r = x1r + x4r; val t1i = x1i + x4i
                        val t2r = x2r + x3r; val t2i = x2i + x3i
                        val t3r = x1r - x4r; val t3i = x1i - x4i
                        val t4r = x2r - x3r; val t4i = x2i - x3i

                        val a1r = x0r + c51 * t1r + c52 * t2r
                        val a1i = x0i + c51 * t1i + c52 * t2i
                        val a2r = x0r + c52 * t1r + c51 * t2r
                        val a2i = x0i + c52 * t1i + c51 * t2i
                        val b1r = ss51 * t3r + ss52 * t4r
                        val b1i = ss51 * t3i + ss52 * t4i
                        val b2r = ss52 * t3r - ss51 * t4r
                        val b2i = ss52 * t3i - ss51 * t4i

                        val row = r3 * 5
                        gRe[row] = x0r + t1r + t2r
                        gIm[row] = x0i + t1i + t2i
                        run {
                            val ur = a1r - b1i; val ui = a1i + b1r
                            val c = w15Re[row + 1]; val s = w15Im[row + 1] * imSign
                            gRe[row + 1] = ur * c - ui * s
                            gIm[row + 1] = ur * s + ui * c
                        }
                        run {
                            val ur = a2r - b2i; val ui = a2i + b2r
                            val c = w15Re[row + 2]; val s = w15Im[row + 2] * imSign
                            gRe[row + 2] = ur * c - ui * s
                            gIm[row + 2] = ur * s + ui * c
                        }
                        run {
                            val ur = a2r + b2i; val ui = a2i - b2r
                            val c = w15Re[row + 3]; val s = w15Im[row + 3] * imSign
                            gRe[row + 3] = ur * c - ui * s
                            gIm[row + 3] = ur * s + ui * c
                        }
                        run {
                            val ur = a1r + b1i; val ui = a1i - b1r
                            val c = w15Re[row + 4]; val s = w15Im[row + 4] * imSign
                            gRe[row + 4] = ur * c - ui * s
                            gIm[row + 4] = ur * s + ui * c
                        }
                    }
                    for (q5 in 0 until 5) {
                        val x0r = gRe[q5]; val x0i = gIm[q5]
                        val x1r = gRe[5 + q5]; val x1i = gIm[5 + q5]
                        val x2r = gRe[10 + q5]; val x2i = gIm[10 + q5]
                        val sr = x1r + x2r; val si = x1i + x2i
                        val dr = x1r - x2r; val di = x1i - x2i
                        val tr = x0r + c3 * sr; val ti = x0i + c3 * si
                        val i0 = k + q5 * p
                        val i1 = i0 + 5 * p
                        val i2 = i0 + 10 * p
                        re[i0] = (x0r + sr) * invN
                        im[i0] = (x0i + si) * invN
                        re[i1] = (tr - ss3 * di) * invN
                        im[i1] = (ti + ss3 * dr) * invN
                        re[i2] = (tr + ss3 * di) * invN
                        im[i2] = (ti - ss3 * dr) * invN
                    }
                }
            }
            3 -> {
                for (k in 0 until p) {
                    val x0r = subRe[0][k]; val x0i = subIm[0][k]
                    val c1 = twRe[p + k]; val s1 = twIm[p + k] * imSign
                    val sr1 = subRe[1][k]; val si1 = subIm[1][k]
                    val x1r = sr1 * c1 - si1 * s1; val x1i = sr1 * s1 + si1 * c1
                    val c2 = twRe[2 * p + k]; val s2 = twIm[2 * p + k] * imSign
                    val sr2 = subRe[2][k]; val si2 = subIm[2][k]
                    val x2r = sr2 * c2 - si2 * s2; val x2i = sr2 * s2 + si2 * c2

                    val sr = x1r + x2r; val si = x1i + x2i
                    val dr = x1r - x2r; val di = x1i - x2i
                    val tr = x0r + c3 * sr; val ti = x0i + c3 * si
                    re[k] = (x0r + sr) * invN
                    im[k] = (x0i + si) * invN
                    re[k + p] = (tr - ss3 * di) * invN
                    im[k + p] = (ti + ss3 * dr) * invN
                    re[k + 2 * p] = (tr + ss3 * di) * invN
                    im[k + 2 * p] = (ti - ss3 * dr) * invN
                }
            }
            else -> {
                for (k in 0 until p) {
                    for (r in 0 until m) {
                        val twIdx = r * p + k
                        val c = twRe[twIdx]
                        val s = twIm[twIdx] * imSign
                        val sr = subRe[r][k]
                        val si = subIm[r][k]
                        tmpRe[r] = sr * c - si * s
                        tmpIm[r] = sr * s + si * c
                    }
                    for (q in 0 until m) {
                        var accRe = 0f
                        var accIm = 0f
                        val base = q * m
                        for (r in 0 until m) {
                            val c = dftRe[base + r]
                            val s = dftIm[base + r] * imSign
                            accRe += tmpRe[r] * c - tmpIm[r] * s
                            accIm += tmpRe[r] * s + tmpIm[r] * c
                        }
                        val outIdx = k + q * p
                        re[outIdx] = accRe * invN
                        im[outIdx] = accIm * invN
                    }
                }
            }
        }
    }
}
