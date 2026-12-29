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

internal object KaraokeOnnxRuntime {
    private val loadLock = Any()
    private val loading = AtomicBoolean(false)
    @Volatile private var loadFailed = false
    @Volatile var shared: SharedMdxEngine? = null
        private set

    private val loaderExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-model-loader").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
        }
    }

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
                // 3 threads on 8-core SoCs keeps work on big cores and reduces thermal throttling
                val threads = when {
                    cores >= 8 -> 3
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
                        "dimF=${engine.dimF}, dimT=${engine.dimT}, nFft=${engine.nFft}, hop=${engine.hop}"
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
        }
    }
}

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

    private val generation = AtomicInteger(0)
    private val pendingJobs = AtomicInteger(0)
    private val readyQueue = LinkedBlockingQueue<KaraokeReadyChunk>()
    private var currentReady: KaraokeReadyChunk? = null
    private var currentReadyPos = 0

    private val overlapTail = KaraokeOverlapTail(FADE_SAMPLES)

    private var activeChunkSize = 0
    private var activeStep = 0
    private var aiInL = FloatArray(0)
    private var aiInR = FloatArray(0)
    private var aiInCount = 0
    private var aiSubmittedChunks = 0
    private var aiActive = false

    private var smoothedVocalGain = 0.15f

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

    fun isBackpressured(): Boolean {
        if (!aiActive || inputEnded || KaraokeOnnxRuntime.shared == null) return false
        return pendingJobs.get() + readyQueue.size >= MAX_IN_FLIGHT_CHUNKS
    }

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

        if (inputFrames > 0) {
            ingestFrames(inputBuffer, inputFrames, eng)
        }

        if (inputEnded && !eosDispatched) {
            dispatchEosChunk(eng)
        }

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
        val newChunkSize = eng.chunkSize
        activeChunkSize = newChunkSize
        activeStep = newChunkSize - 2 * MARGIN_SAMPLES
        if (aiInL.size < newChunkSize) {
            aiInL = FloatArray(newChunkSize)
            aiInR = FloatArray(newChunkSize)
        }
        aiActive = true
        smoothedVocalGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
    }

    private fun ingestFrames(inputBuffer: ByteBuffer, inputFrames: Int, eng: SharedMdxEngine) {
        val isFloat = inputFormat.encoding == C.ENCODING_PCM_FLOAT
        val keep = 2 * MARGIN_SAMPLES
        val chunkSize = activeChunkSize
        val step = activeStep

        var remainingFrames = inputFrames
        while (remainingFrames > 0) {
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
                    usedStep = step,
                )
                System.arraycopy(aiInL, step, aiInL, 0, keep)
                System.arraycopy(aiInR, step, aiInR, 0, keep)
                aiInCount = keep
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
                usedStep = activeStep,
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
        usedStep: Int,
    ) {
        val gen = generation.get()
        val idx = aiSubmittedChunks++
        pendingJobs.incrementAndGet()

        KaraokeOnnxRuntime.workerExecutor.execute {
            try {
                if (gen != generation.get()) return@execute
                val ready = eng.processChunk(
                    chunkL = chunkL,
                    chunkR = chunkR,
                    validLen = validLen,
                    chunkIdx = idx,
                    isEos = isEos,
                    margin = MARGIN_SAMPLES,
                    fade = FADE_SAMPLES,
                    tail = overlapTail,
                    isCancelled = { gen != generation.get() },
                )
                if (ready != null && ready.length > 0 && gen == generation.get()) {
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
                            val sL = (chunkL[start + i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                            val sR = (chunkR[start + i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                            ml[i] = sL
                            mr[i] = sR
                        }
                        // Pass original as both mix and instrumental so music never drops out
                        readyQueue.offer(KaraokeReadyChunk(ml, mr, ml, mr))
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
        val inv16 = 1f / 32767f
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
            val iL = cur.instL
            val iR = cur.instR
            var pos = currentReadyPos
            var g = smoothedVocalGain

            if (isFloat) {
                for (i in 0 until take) {
                    g += (targetGain - g) * 0.002f
                    val invG = 1f - g
                    val oL = ((iL[pos] * invG + mL[pos] * g) * inv16).coerceIn(-1f, 1f)
                    val oR = ((iR[pos] * invG + mR[pos] * g) * inv16).coerceIn(-1f, 1f)
                    buffer.putFloat(oL)
                    buffer.putFloat(oR)
                    pos++
                }
            } else {
                for (i in 0 until take) {
                    g += (targetGain - g) * 0.002f
                    val invG = 1f - g
                    val oL = (iL[pos] * invG + mL[pos] * g).toInt().coerceIn(-32768, 32767).toShort()
                    val oR = (iR[pos] * invG + mR[pos] * g).toInt().coerceIn(-32768, 32767).toShort()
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
        const val MARGIN_SAMPLES = 2048
        const val FADE_SAMPLES = 1024
        const val TARGET_CUSHION_CHUNKS = 3
        const val MAX_IN_FLIGHT_CHUNKS = 5
        const val DRAIN_SLICE_FRAMES = 1024
        const val EOS_DRAIN_SLICE_FRAMES = 2048
        const val FAST_INGEST_EMIT_FRAMES = 256
    }
}

// Stores original mix and separated instrumental at full 16-bit scale
internal class KaraokeReadyChunk(
    val mixL: ShortArray,
    val mixR: ShortArray,
    val instL: ShortArray,
    val instR: ShortArray,
) {
    val length: Int get() = mixL.size
}

internal class KaraokeOverlapTail(fade: Int) {
    val mixL = FloatArray(fade)
    val mixR = FloatArray(fade)
    val instL = FloatArray(fade)
    val instR = FloatArray(fade)

    fun clear() {
        mixL.fill(0f)
        mixR.fill(0f)
        instL.fill(0f)
        instR.fill(0f)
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

// Shared UVR-MDX-NET ONNX inference engine with native hop=1024 and Radix-3x5x512 FFT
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
    val hop: Int = 1024
    val chunkSize: Int
    private val pad: Int
    private val totalPadLen: Int
    private val window: FloatArray
    private val invWsum: FloatArray
    private val fft: FastMixedRadixFft

    private val planeSize: Int
    private val inArr: FloatArray
    private val outArr: FloatArray
    private val inDirectBuf: FloatBuffer
    private val zRe: FloatArray
    private val zIm: FloatArray
    private val accL: FloatArray
    private val accR: FloatArray
    private val instL: FloatArray
    private val instR: FloatArray

    // UVR_MDXNET_KARA_2 outputs INSTRUMENTAL by default (verified via sub-bass energy)
    private var modelOutputsVocals = false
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
        chunkSize = hop * (dimT - 1)
        totalPadLen = chunkSize + 2 * pad
        window = FloatArray(nFft) { n ->
            (0.5 * (1.0 - cos(2.0 * PI * n / nFft))).toFloat()
        }
        val wsum = DoubleArray(totalPadLen)
        for (t in 0 until dimT) {
            val s = t * hop
            for (n in 0 until nFft) {
                val wv = window[n].toDouble()
                wsum[s + n] += wv * wv
            }
        }
        invWsum = FloatArray(chunkSize) { i ->
            val d = wsum[pad + i]
            if (d > 1e-8) (1.0 / d).toFloat() else 0f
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
        accL = FloatArray(totalPadLen)
        accR = FloatArray(totalPadLen)
        instL = FloatArray(chunkSize)
        instR = FloatArray(chunkSize)
    }

    fun processChunk(
        chunkL: FloatArray,
        chunkR: FloatArray,
        validLen: Int,
        chunkIdx: Int,
        isEos: Boolean,
        margin: Int,
        fade: Int,
        tail: KaraokeOverlapTail,
        isCancelled: () -> Boolean,
    ): KaraokeReadyChunk? = synchronized(inferLock) {
        if (closed || isCancelled()) return null
        if (chunkL.size != chunkSize || chunkR.size != chunkSize) return null
        if (chunkIdx == 0) tail.clear()

        val t0 = System.nanoTime()
        val p0 = 0
        val p1 = planeSize
        val p2 = 2 * planeSize
        val p3 = 3 * planeSize

        // 1. Forward stereo STFT (packed L + j*R)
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

        // 3. Auto-verify stem polarity via sub-bass bins 5..18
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

        // 4. Inverse stereo STFT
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

        // Compute instrumental directly
        if (modelOutputsVocals) {
            for (i in 0 until chunkSize) {
                val scale = invWsum[i] * compensate
                instL[i] = chunkL[i] - accL[pad + i] * scale
                instR[i] = chunkR[i] - accR[pad + i] * scale
            }
        } else {
            for (i in 0 until chunkSize) {
                val scale = invWsum[i] * compensate
                instL[i] = accL[pad + i] * scale
                instR[i] = accR[pad + i] * scale
            }
        }

        val tEnd = System.nanoTime()
        Timber.tag(KARAOKE_TAG).i(
            "ONNX chunk #$chunkIdx hop=$hop stft=${(tStft - t0) / 1_000_000L}ms " +
                "onnx=${(tOnnx - tStft) / 1_000_000L}ms istft=${(tEnd - tOnnx) / 1_000_000L}ms " +
                "total=${(tEnd - t0) / 1_000_000L}ms"
        )

        return buildReadyChunk(chunkL, chunkR, instL, instR, validLen, chunkIdx, isEos, margin, fade, tail)
    }

    private fun pack16(v: Float): Short = (v.coerceIn(-1f, 1f) * 32767f).toInt().toShort()

    private fun buildReadyChunk(
        mixL: FloatArray,
        mixR: FloatArray,
        instL: FloatArray,
        instR: FloatArray,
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
            val outIL = ShortArray(emitLen)
            val outIR = ShortArray(emitLen)
            for (i in 0 until emitLen) {
                outML[i] = pack16(mixL[i])
                outMR[i] = pack16(mixR[i])
                outIL[i] = pack16(instL[i])
                outIR[i] = pack16(instR[i])
            }
            if (!isEos) {
                System.arraycopy(mixL, emitLen, tail.mixL, 0, fade)
                System.arraycopy(mixR, emitLen, tail.mixR, 0, fade)
                System.arraycopy(instL, emitLen, tail.instL, 0, fade)
                System.arraycopy(instR, emitLen, tail.instR, 0, fade)
            }
            return KaraokeReadyChunk(outML, outMR, outIL, outIR)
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
        val outIL = ShortArray(totalOut)
        val outIR = ShortArray(totalOut)

        val invFade = 1f / fade.toFloat()
        for (i in 0 until cfLen) {
            val wCur = i * invFade
            val wPrev = 1f - wCur
            val src = fadeStart + i
            outML[i] = pack16(tail.mixL[i] * wPrev + mixL[src] * wCur)
            outMR[i] = pack16(tail.mixR[i] * wPrev + mixR[src] * wCur)
            outIL[i] = pack16(tail.instL[i] * wPrev + instL[src] * wCur)
            outIR[i] = pack16(tail.instR[i] * wPrev + instR[src] * wCur)
        }

        for (i in 0 until bodyLen) {
            val src = bodyStart + i
            val dst = cfLen + i
            outML[dst] = pack16(mixL[src])
            outMR[dst] = pack16(mixR[src])
            outIL[dst] = pack16(instL[src])
            outIR[dst] = pack16(instR[src])
        }

        if (!isEos) {
            System.arraycopy(mixL, bodyEnd, tail.mixL, 0, fade)
            System.arraycopy(mixR, bodyEnd, tail.mixR, 0, fade)
            System.arraycopy(instL, bodyEnd, tail.instL, 0, fade)
            System.arraycopy(instR, bodyEnd, tail.instR, 0, fade)
        }

        return KaraokeReadyChunk(outML, outMR, outIL, outIR)
    }

    fun close() = synchronized(inferLock) {
        if (!closed) {
            closed = true
            runCatching { session.close() }
        }
    }
}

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
