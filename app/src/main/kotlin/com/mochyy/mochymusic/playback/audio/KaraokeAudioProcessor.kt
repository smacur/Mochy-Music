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
import java.util.HashMap
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// Real-time streaming AI Karaoke audio processor:
// - Runs the downloaded UVR-MDX-NET ONNX model (e.g. UVR_MDXNET_KARA_2.onnx) on a dedicated
//   background worker thread using exact PyTorch-compatible STFT/ISTFT and overlap-add crossfading.
// - Emits small PCM slices matching ExoPlayer's render cadence so synced lyrics stay 100% locked
//   and the vocal slider responds instantaneously (~20 ms) with zero clicks.
// - Falls back to an upgraded 4th-order (24 dB/oct) frequency-selective Mid vocal attenuator
//   while the model is not downloaded or still initializing.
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

    // Session & engine state (guarded by sessionLock for safe close)
    private val sessionLock = Any()
    @Volatile private var engine: MdxOnnxEngine? = null
    private val modelLoading = AtomicBoolean(false)
    @Volatile private var modelLoadFailed = false

    private val loaderExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-model-loader").apply { isDaemon = true }
    }
    private val workerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-ai-worker").apply {
            isDaemon = true
            priority = Thread.MAX_PRIORITY - 1
        }
    }

    // Streaming AI state
    private val generation = AtomicInteger(0)
    private val pendingJobs = AtomicInteger(0)
    private val readyQueue = LinkedBlockingQueue<ReadyChunk>()
    private var currentReady: ReadyChunk? = null
    private var currentReadyPos = 0

    // Input accumulator for AI chunking
    private var aiInL = FloatArray(0)
    private var aiInR = FloatArray(0)
    private var aiInCount = 0
    private var aiSubmittedChunks = 0
    private var aiActive = false

    // Smooth vocal gain ramp to avoid zipper noise when dragging slider
    private var smoothedVocalGain = 0.15f

    // Fallback 4th-order (cascaded 2nd-order) Butterworth LP (140 Hz) + HP (7000 Hz) for Mid channel
    private val lp1 = Biquad()
    private val lp2 = Biquad()
    private val hp1 = Biquad()
    private val hp2 = Biquad()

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
            ensureModelLoaded()
        }
        return outputFormat
    }

    override fun isActive(): Boolean = outputFormat != AudioFormat.NOT_SET

    private fun ensureModelLoaded() {
        if (engine != null || modelLoadFailed) return
        if (!KaraokeModelManager.isModelReady(context)) return
        if (!modelLoading.compareAndSet(false, true)) return

        loaderExecutor.execute {
            try {
                val file = KaraokeModelManager.modelFile(context)
                if (!file.exists() || file.length() < 1_000_000L) {
                    modelLoading.set(false)
                    return@execute
                }
                val env = OrtEnvironment.getEnvironment()
                val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                    runCatching {
                        val xnnOpts = HashMap<String, String>()
                        xnnOpts["intra_op_num_threads"] = threads.toString()
                        val m = javaClass.getMethod("addXnnpack", Map::class.java)
                        m.invoke(this, xnnOpts)
                        Timber.tag(TAG).i("XNNPACK EP enabled ($threads threads)")
                    }.onFailure {
                        Timber.tag(TAG).d("XNNPACK EP unavailable, using standard CPU EP")
                    }
                }
                val session = env.createSession(file.absolutePath, opts)
                val created = MdxOnnxEngine(env, session)
                synchronized(sessionLock) {
                    engine?.close()
                    engine = created
                }
                Timber.tag(TAG).i(
                    "Karaoke ONNX ready: input=${created.inputName}, dimF=${created.dimF}, " +
                        "dimT=${created.dimT}, nFft=${created.nFft}, chunkSamples=${created.chunkSize}"
                )
            } catch (e: Throwable) {
                modelLoadFailed = true
                Timber.tag(TAG).e(e, "Failed to initialize Karaoke ONNX session, using DSP fallback")
            } finally {
                modelLoading.set(false)
            }
        }
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        val remaining = inputBuffer.remaining()

        if (KaraokeState.enabled) {
            ensureModelLoaded()
        }

        val eng = engine
        if (eng == null) {
            if (remaining == 0) return
            processFallback(inputBuffer, remaining)
            return
        }

        if (!aiActive || aiInL.size != eng.chunkSize) {
            resetAiStreamState()
            aiInL = FloatArray(eng.chunkSize)
            aiInR = FloatArray(eng.chunkSize)
            aiActive = true
            smoothedVocalGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
        }

        val bytesPerFrame = if (inputFormat.encoding == C.ENCODING_PCM_FLOAT) 8 else 4
        val inputFrames = remaining / bytesPerFrame

        if (inputFrames > 0) {
            ingestFrames(inputBuffer, inputFrames, eng)
        }

        if (inputEnded && !eosDispatched) {
            dispatchEosChunk(eng)
        }

        val targetEmit = if (inputFrames > 0) inputFrames else 2048

        if (currentReady == null && readyQueue.isEmpty()) {
            val pending = pendingJobs.get()
            if (pending > 0 && (pending >= 2 || inputEnded)) {
                val waitMs = if (pending >= 3 || inputEnded) 180L else 60L
                val polled = try {
                    readyQueue.poll(waitMs, TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    null
                }
                if (polled != null) {
                    currentReady = polled
                    currentReadyPos = 0
                }
            }
        }

        val emitted = emitMixedFrames(targetEmit, bytesPerFrame)
        if (emitted == 0) {
            outputBuffer = AudioProcessor.EMPTY_BUFFER
        }
    }

    private fun ingestFrames(inputBuffer: ByteBuffer, inputFrames: Int, eng: MdxOnnxEngine) {
        val isFloat = inputFormat.encoding == C.ENCODING_PCM_FLOAT
        val chunkSize = eng.chunkSize
        val keep = 2 * eng.margin
        val step = eng.step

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
                val chunkL = aiInL.copyOf()
                val chunkR = aiInR.copyOf()
                submitChunkJob(eng, chunkL, chunkR, validLen = chunkSize, isEos = false)
                System.arraycopy(aiInL, step, aiInL, 0, keep)
                System.arraycopy(aiInR, step, aiInR, 0, keep)
                aiInCount = keep
            }
        }
    }

    private fun dispatchEosChunk(eng: MdxOnnxEngine) {
        eosDispatched = true
        val minNeeded = if (aiSubmittedChunks > 0) eng.margin - eng.fade else 0
        if (aiInCount > minNeeded) {
            val chunkL = FloatArray(eng.chunkSize)
            val chunkR = FloatArray(eng.chunkSize)
            System.arraycopy(aiInL, 0, chunkL, 0, aiInCount)
            System.arraycopy(aiInR, 0, chunkR, 0, aiInCount)
            submitChunkJob(eng, chunkL, chunkR, validLen = aiInCount, isEos = true)
            aiInCount = 0
        }
    }

    private fun submitChunkJob(
        eng: MdxOnnxEngine,
        chunkL: FloatArray,
        chunkR: FloatArray,
        validLen: Int,
        isEos: Boolean,
    ) {
        val gen = generation.get()
        val idx = aiSubmittedChunks++
        pendingJobs.incrementAndGet()

        workerExecutor.execute {
            try {
                if (gen != generation.get()) return@execute
                val ready = synchronized(sessionLock) {
                    if (gen != generation.get() || engine !== eng) return@synchronized null
                    eng.processChunk(chunkL, chunkR, validLen, idx, isEos)
                }
                if (ready != null && ready.length > 0 && gen == generation.get()) {
                    readyQueue.offer(ready)
                }
            } catch (e: Throwable) {
                Timber.tag(TAG).e(e, "ONNX inference failed on chunk #$idx, passing original audio")
                if (gen == generation.get()) {
                    val passthroughLen = if (idx == 0) {
                        if (isEos) validLen else eng.chunkSize - eng.margin - eng.fade
                    } else {
                        if (isEos) (validLen - (eng.margin - eng.fade)).coerceAtLeast(0) else eng.step
                    }
                    if (passthroughLen > 0) {
                        val start = if (idx == 0) 0 else eng.margin - eng.fade
                        val ml = FloatArray(passthroughLen)
                        val mr = FloatArray(passthroughLen)
                        val copyLen = min(passthroughLen, (chunkL.size - start).coerceAtLeast(0))
                        if (copyLen > 0) {
                            System.arraycopy(chunkL, start, ml, 0, copyLen)
                            System.arraycopy(chunkR, start, mr, 0, copyLen)
                        }
                        readyQueue.offer(
                            ReadyChunk(ml, mr, FloatArray(passthroughLen), FloatArray(passthroughLen))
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
                    val oL = (mL[pos] - vL[pos] * remove).coerceIn(-1f, 1f)
                    val oR = (mR[pos] - vR[pos] * remove).coerceIn(-1f, 1f)
                    buffer.putFloat(oL)
                    buffer.putFloat(oR)
                    pos++
                }
            } else {
                for (i in 0 until take) {
                    g += (targetGain - g) * 0.002f
                    val remove = 1f - g
                    val oL = ((mL[pos] - vL[pos] * remove).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                    val oR = ((mR[pos] - vR[pos] * remove).coerceIn(-1f, 1f) * 32767f).toInt().toShort()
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

    // --- Upgraded 4th-order DSP fallback (only used if AI model is not downloaded yet) ---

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
        synchronized(sessionLock) {
            engine?.resetOverlapTail()
        }
    }

    override fun queueEndOfStream() {
        inputEnded = true
        val eng = engine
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
        if (!aiActive || engine == null) return true
        return eosDispatched && currentReady == null && readyQueue.isEmpty() && pendingJobs.get() == 0
    }

    @Deprecated("Deprecated in Java")
    override fun flush() {
        outputBuffer = AudioProcessor.EMPTY_BUFFER
        inputEnded = false
        resetFallbackFilters()
        resetAiStreamState()
        if (!KaraokeModelManager.isModelReady(context)) {
            synchronized(sessionLock) {
                engine?.close()
                engine = null
            }
            modelLoadFailed = false
            aiActive = false
        }
    }

    override fun reset() {
        flush()
        buffer = AudioProcessor.EMPTY_BUFFER
        inputFormat = AudioFormat.NOT_SET
        outputFormat = AudioFormat.NOT_SET
        aiInL = FloatArray(0)
        aiInR = FloatArray(0)
        aiActive = false
        synchronized(sessionLock) {
            engine?.close()
            engine = null
        }
        modelLoadFailed = false
    }

    private class ReadyChunk(
        val mixL: FloatArray,
        val mixR: FloatArray,
        val vocL: FloatArray,
        val vocR: FloatArray,
    ) {
        val length: Int get() = mixL.size
    }

    private class Biquad {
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

    // Complete UVR-MDX-NET ONNX inference engine with exact PyTorch STFT/ISTFT & overlap-add
    private class MdxOnnxEngine(
        private val env: OrtEnvironment,
        private val session: OrtSession,
    ) {
        val inputName: String
        val dimF: Int
        val dimT: Int
        val hop = 1024
        val nFft: Int
        val chunkSize: Int
        val margin = 8192
        val fade = 4096
        val step: Int

        private val pad: Int
        private val totalPadLen: Int
        private val window: FloatArray
        private val invWsum: FloatArray
        private val fft: MixedRadixFft

        private val planeSize: Int
        private val inArr: FloatArray
        private val outArr: FloatArray
        private val inDirectBuf: FloatBuffer
        private val zRe: FloatArray
        private val zIm: FloatArray
        private val accL: FloatArray
        private val accR: FloatArray
        private val stemL: FloatArray
        private val stemR: FloatArray

        private val tailMixL = FloatArray(fade)
        private val tailMixR = FloatArray(fade)
        private val tailVocL = FloatArray(fade)
        private val tailVocR = FloatArray(fade)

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
            chunkSize = hop * (dimT - 1)
            step = chunkSize - 2 * margin
            pad = nFft / 2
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

            fft = MixedRadixFft(nFft)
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
            stemL = FloatArray(chunkSize)
            stemR = FloatArray(chunkSize)
        }

        fun resetOverlapTail() {
            tailMixL.fill(0f)
            tailMixR.fill(0f)
            tailVocL.fill(0f)
            tailVocR.fill(0f)
        }

        fun processChunk(
            chunkL: FloatArray,
            chunkR: FloatArray,
            validLen: Int,
            chunkIdx: Int,
            isEos: Boolean,
        ): ReadyChunk {
            val t0 = System.nanoTime()

            val p0 = 0
            val p1 = planeSize
            val p2 = 2 * planeSize
            val p3 = 3 * planeSize

            // 1. Forward stereo STFT (packed L + j*R -> 1 complex FFT per frame)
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

            // 3. Auto-detect stem polarity (Vocals vs Instrumental) via sub-bass bins 5..18 (~30-115 Hz)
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
                        Timber.tag(TAG).i(
                            "Detected ONNX stem polarity: VOCALS (bassOut=${bassOut.toLong()}, bassRes=${bassRes.toLong()})"
                        )
                    } else if (bassRes < bassOut * 0.35) {
                        modelOutputsVocals = false
                        polarityLocked = true
                        Timber.tag(TAG).i(
                            "Detected ONNX stem polarity: INSTRUMENTAL (bassOut=${bassOut.toLong()}, bassRes=${bassRes.toLong()})"
                        )
                    }
                }
            }

            // 4. Inverse stereo STFT (packed L + j*R -> 1 complex IFFT per frame)
            accL.fill(0f)
            accR.fill(0f)
            val half = nFft / 2
            for (t in 0 until dimT) {
                zRe.fill(0f)
                zIm.fill(0f)
                run {
                    val lr = outArr[p0 + t]; val li = outArr[p1 + t]
                    val rr = outArr[p2 + t]; val ri = outArr[p3 + t]
                    zRe[0] = lr - ri
                    zIm[0] = li + rr
                }
                val maxF = min(dimF, half)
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

            val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
            Timber.tag(TAG).d(
                "ONNX chunk #$chunkIdx done in ${elapsedMs}ms (vocals=$modelOutputsVocals, eos=$isEos)"
            )

            return buildReadyChunk(chunkL, chunkR, stemL, stemR, validLen, chunkIdx, isEos)
        }

        private fun buildReadyChunk(
            mixL: FloatArray,
            mixR: FloatArray,
            vocL: FloatArray,
            vocR: FloatArray,
            validLen: Int,
            chunkIdx: Int,
            isEos: Boolean,
        ): ReadyChunk {
            if (chunkIdx == 0) {
                val emitLen = if (isEos) validLen else chunkSize - margin - fade
                val outML = FloatArray(emitLen)
                val outMR = FloatArray(emitLen)
                val outVL = FloatArray(emitLen)
                val outVR = FloatArray(emitLen)
                System.arraycopy(mixL, 0, outML, 0, emitLen)
                System.arraycopy(mixR, 0, outMR, 0, emitLen)
                System.arraycopy(vocL, 0, outVL, 0, emitLen)
                System.arraycopy(vocR, 0, outVR, 0, emitLen)
                if (!isEos) {
                    System.arraycopy(mixL, emitLen, tailMixL, 0, fade)
                    System.arraycopy(mixR, emitLen, tailMixR, 0, fade)
                    System.arraycopy(vocL, emitLen, tailVocL, 0, fade)
                    System.arraycopy(vocR, emitLen, tailVocR, 0, fade)
                }
                return ReadyChunk(outML, outMR, outVL, outVR)
            }

            val fadeStart = margin - fade
            val cfEnd = if (isEos) min(margin, validLen) else margin
            val cfLen = (cfEnd - fadeStart).coerceAtLeast(0)
            val bodyStart = margin
            val bodyEnd = if (isEos) validLen else chunkSize - margin - fade
            val bodyLen = (bodyEnd - bodyStart).coerceAtLeast(0)
            val totalOut = cfLen + bodyLen

            val outML = FloatArray(totalOut)
            val outMR = FloatArray(totalOut)
            val outVL = FloatArray(totalOut)
            val outVR = FloatArray(totalOut)

            val invFade = 1f / fade.toFloat()
            for (i in 0 until cfLen) {
                val wCur = i * invFade
                val wPrev = 1f - wCur
                val src = fadeStart + i
                outML[i] = tailMixL[i] * wPrev + mixL[src] * wCur
                outMR[i] = tailMixR[i] * wPrev + mixR[src] * wCur
                outVL[i] = tailVocL[i] * wPrev + vocL[src] * wCur
                outVR[i] = tailVocR[i] * wPrev + vocR[src] * wCur
            }

            if (bodyLen > 0) {
                System.arraycopy(mixL, bodyStart, outML, cfLen, bodyLen)
                System.arraycopy(mixR, bodyStart, outMR, cfLen, bodyLen)
                System.arraycopy(vocL, bodyStart, outVL, cfLen, bodyLen)
                System.arraycopy(vocR, bodyStart, outVR, cfLen, bodyLen)
            }

            if (!isEos) {
                System.arraycopy(mixL, bodyEnd, tailMixL, 0, fade)
                System.arraycopy(mixR, bodyEnd, tailMixR, 0, fade)
                System.arraycopy(vocL, bodyEnd, tailVocL, 0, fade)
                System.arraycopy(vocR, bodyEnd, tailVocR, 0, fade)
            }

            return ReadyChunk(outML, outMR, outVL, outVR)
        }

        fun close() {
            runCatching { session.close() }
        }
    }

    // Allocation-free mixed-radix FFT for N = M * P (e.g. 7680 = 15 * 512, 6144 = 3 * 2048)
    private class MixedRadixFft(private val n: Int) {
        private val p: Int = n and -n
        private val m: Int = n / p
        private val bitRev = IntArray(p)
        private val subRe = Array(m) { FloatArray(p) }
        private val subIm = Array(m) { FloatArray(p) }
        private val twRe = FloatArray(m * p)
        private val twIm = FloatArray(m * p)
        private val dftRe = FloatArray(m * m)
        private val dftIm = FloatArray(m * m)
        private val tmpRe = FloatArray(m)
        private val tmpIm = FloatArray(m)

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
            for (r in 0 until m) {
                for (k in 0 until p) {
                    val ang = -2.0 * PI * r * k / n
                    twRe[r * p + k] = cos(ang).toFloat()
                    twIm[r * p + k] = sin(ang).toFloat()
                }
            }
            for (q in 0 until m) {
                for (r in 0 until m) {
                    val ang = -2.0 * PI * r * q / m
                    dftRe[q * m + r] = cos(ang).toFloat()
                    dftIm[q * m + r] = sin(ang).toFloat()
                }
            }
        }

        private fun radix2(re: FloatArray, im: FloatArray, inverse: Boolean) {
            for (i in 0 until p) {
                val j = bitRev[i]
                if (i < j) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
            }
            val sign = if (inverse) 1.0 else -1.0
            var len = 2
            while (len <= p) {
                val half = len ushr 1
                val ang = sign * 2.0 * PI / len
                val wLenRe = cos(ang).toFloat()
                val wLenIm = sin(ang).toFloat()
                var i = 0
                while (i < p) {
                    var wRe = 1f
                    var wIm = 0f
                    for (k in 0 until half) {
                        val idx1 = i + k
                        val idx2 = idx1 + half
                        val uRe = re[idx1]; val uIm = im[idx1]
                        val vRe = re[idx2]; val vIm = im[idx2]
                        val tRe = vRe * wRe - vIm * wIm
                        val tIm = vRe * wIm + vIm * wRe
                        re[idx1] = uRe + tRe
                        im[idx1] = uIm + tIm
                        re[idx2] = uRe - tRe
                        im[idx2] = uIm - tIm
                        val nextWRe = wRe * wLenRe - wIm * wLenIm
                        wIm = wRe * wLenIm + wIm * wLenRe
                        wRe = nextWRe
                    }
                    i += len
                }
                len = len shl 1
            }
        }

        fun transform(re: FloatArray, im: FloatArray, inverse: Boolean) {
            if (m == 1) {
                radix2(re, im, inverse)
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
                radix2(sr, si, inverse)
            }

            val imSign = if (inverse) -1f else 1f
            val invN = if (inverse) 1f / n.toFloat() else 1f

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
                        val tr = tmpRe[r]
                        val ti = tmpIm[r]
                        accRe += tr * c - ti * s
                        accIm += tr * s + ti * c
                    }
                    val outIdx = k + q * p
                    re[outIdx] = accRe * invN
                    im[outIdx] = accIm * invN
                }
            }
        }
    }

    private companion object {
        const val TAG = "KaraokeAudio"
    }
}
