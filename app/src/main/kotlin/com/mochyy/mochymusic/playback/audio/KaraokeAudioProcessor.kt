package com.mochyy.mochymusic.playback.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.AudioProcessor.AudioFormat
import androidx.media3.common.util.UnstableApi
import androidx.media3.datasource.DataSource
import androidx.media3.datasource.DataSpec
import androidx.media3.exoplayer.audio.AudioSink
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import timber.log.Timber
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

private const val KARAOKE_TAG = "KaraokeAudio"
private const val CACHE_DIR_NAME = "karaoke_cache"
private const val CACHE_MAGIC = 0x4B415232 // "KAR2"
private const val CACHE_HEADER_BYTES = 24L
private const val BYTES_PER_CACHED_FRAME = 8 // 4x Short: mixL, mixR, instL, instR
private const val MAX_CACHE_BYTES = 250L * 1024L * 1024L
private const val MAX_SOURCE_BYTES = 120L * 1024L * 1024L

sealed interface KaraokeCacheState {
    data object Idle : KaraokeCacheState
    data object ModelMissing : KaraokeCacheState
    data class Preparing(val mediaId: String, val progress: Float) : KaraokeCacheState
    data class Ready(val mediaId: String) : KaraokeCacheState
    data class Error(val mediaId: String, val message: String) : KaraokeCacheState
}

internal class KaraokeCacheSession(
    val mediaId: String,
    val file: File,
    @Volatile var sampleRate: Int,
    @Volatile var readyFrames: Long,
    @Volatile var complete: Boolean,
)

object KaraokeCacheManager {
    private val sessions = ConcurrentHashMap<String, KaraokeCacheSession>()
    private val _state = MutableStateFlow<KaraokeCacheState>(KaraokeCacheState.Idle)
    val state: StateFlow<KaraokeCacheState> = _state.asStateFlow()

    private val jobLock = Any()
    private val jobGen = AtomicInteger(0)
    private var activeMediaId: String? = null
    private var activeFuture: Future<*>? = null

    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-cache-worker").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY
        }
    }

    internal fun getSession(mediaId: String): KaraokeCacheSession? {
        sessions[mediaId]?.let { if (it.file.exists()) return it }
        return null
    }

    fun cancelActive() {
        synchronized(jobLock) {
            jobGen.incrementAndGet()
            activeFuture?.cancel(true)
            activeFuture = null
            activeMediaId = null
        }
        _state.value = KaraokeCacheState.Idle
    }

    @UnstableApi
    fun ensureTrack(
        context: Context,
        mediaId: String,
        uri: Uri,
        cacheKey: String,
        dataSourceFactory: DataSource.Factory,
    ) {
        val appContext = context.applicationContext
        if (!KaraokeModelManager.isModelReady(appContext)) {
            _state.value = KaraokeCacheState.ModelMissing
            return
        }

        val cacheFile = cacheFileFor(appContext, mediaId)
        readCompletedHeader(cacheFile, mediaId)?.let { existing ->
            sessions[mediaId] = existing
            existing.file.setLastModified(System.currentTimeMillis())
            _state.value = KaraokeCacheState.Ready(mediaId)
            return
        }

        synchronized(jobLock) {
            if (activeMediaId == mediaId && activeFuture?.isDone == false) return
            val myGen = jobGen.incrementAndGet()
            activeFuture?.cancel(true)
            activeMediaId = mediaId
            _state.value = KaraokeCacheState.Preparing(mediaId, 0f)
            activeFuture = worker.submit {
                runCatching {
                    processTrackToCache(
                        context = appContext,
                        mediaId = mediaId,
                        uri = uri,
                        cacheKey = cacheKey,
                        dataSourceFactory = dataSourceFactory,
                        cacheFile = cacheFile,
                        isCancelled = { myGen != jobGen.get() || Thread.currentThread().isInterrupted },
                    )
                }.onFailure { e ->
                    if (myGen == jobGen.get()) {
                        Timber.tag(KARAOKE_TAG).e(e, "Background karaoke pre-computation failed for $mediaId")
                        _state.value = KaraokeCacheState.Error(mediaId, e.message ?: e.javaClass.simpleName)
                    }
                }
            }
        }
    }

    fun clearCache(context: Context) {
        cancelActive()
        sessions.clear()
        runCatching { cacheDir(context).listFiles()?.forEach { it.delete() } }
    }

    private fun cacheDir(context: Context): File =
        File(context.cacheDir, CACHE_DIR_NAME).apply { mkdirs() }

    private fun cacheFileFor(context: Context, mediaId: String): File {
        val digest = MessageDigest.getInstance("SHA-1").digest(mediaId.toByteArray())
        val hex = digest.joinToString("") { "%02x".format(it) }
        return File(cacheDir(context), "$hex.kcache")
    }

    private fun readCompletedHeader(file: File, mediaId: String): KaraokeCacheSession? {
        if (!file.exists() || file.length() <= CACHE_HEADER_BYTES) return null
        return runCatching {
            RandomAccessFile(file, "r").use { raf ->
                val hdr = ByteArray(CACHE_HEADER_BYTES.toInt())
                if (raf.read(hdr) != hdr.size) return null
                val bb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN)
                val magic = bb.int
                val sampleRate = bb.int
                val totalFrames = bb.long
                val complete = bb.int
                if (magic != CACHE_MAGIC || sampleRate <= 0 || complete != 1 || totalFrames <= 0L) {
                    return null
                }
                val expectedBytes = CACHE_HEADER_BYTES + totalFrames * BYTES_PER_CACHED_FRAME
                if (file.length() < expectedBytes) return null
                KaraokeCacheSession(
                    mediaId = mediaId,
                    file = file,
                    sampleRate = sampleRate,
                    readyFrames = totalFrames,
                    complete = true,
                )
            }
        }.getOrNull()
    }

    private fun evictOldCacheFiles(context: Context, keepFile: File) {
        val dir = cacheDir(context)
        val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".kcache") } ?: return
        var total = files.sumOf { it.length() }
        if (total <= MAX_CACHE_BYTES) return
        val sorted = files.sortedBy { it.lastModified() }
        for (f in sorted) {
            if (total <= MAX_CACHE_BYTES) break
            if (f.absolutePath == keepFile.absolutePath) continue
            val len = f.length()
            if (f.delete()) {
                total -= len
                sessions.entries.removeIf { it.value.file.absolutePath == f.absolutePath }
            }
        }
    }

    @UnstableApi
    private fun processTrackToCache(
        context: Context,
        mediaId: String,
        uri: Uri,
        cacheKey: String,
        dataSourceFactory: DataSource.Factory,
        cacheFile: File,
        isCancelled: () -> Boolean,
    ) {
        val engine = KaraokeOnnxRuntime.ensureLoadedBlocking(context)
            ?: throw IllegalStateException("ONNX engine unavailable")
        if (isCancelled()) return

        evictOldCacheFiles(context, cacheFile)

        var tempSourceFile: File? = null
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        var writerRaf: RandomAccessFile? = null

        try {
            val scheme = uri.scheme
            if (scheme == "content" || scheme == "file") {
                extractor.setDataSource(context, uri, null)
            } else {
                val srcFile = File(cacheDir(context), "${cacheFile.nameWithoutExtension}.src.tmp")
                tempSourceFile = srcFile
                copyStreamToFile(dataSourceFactory, uri, cacheKey, srcFile, isCancelled)
                if (isCancelled()) return
                extractor.setDataSource(srcFile.absolutePath)
            }

            var audioTrackIndex = -1
            var trackFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    trackFormat = fmt
                    break
                }
            }
            if (audioTrackIndex < 0 || trackFormat == null) {
                throw IllegalStateException("No audio track found")
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = trackFormat.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalStateException("Missing audio MIME")
            val durationUs = if (trackFormat.containsKey(MediaFormat.KEY_DURATION)) {
                trackFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            var sampleRate = if (trackFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                trackFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else 48000
            var channelCount = if (trackFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                trackFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else 2
            var pcmEncoding = android.media.AudioFormat.ENCODING_PCM_16BIT

            if (cacheFile.exists()) cacheFile.delete()
            writerRaf = RandomAccessFile(cacheFile, "rw")
            writeHeader(writerRaf, sampleRate, 0L, complete = false)

            val session = KaraokeCacheSession(
                mediaId = mediaId,
                file = cacheFile,
                sampleRate = sampleRate,
                readyFrames = 0L,
                complete = false,
            )
            sessions[mediaId] = session

            codec = MediaCodec.createDecoderByType(mime).apply {
                configure(trackFormat, null, null, 0)
                start()
            }

            val chunkSize = engine.chunkSize
            val margin = BG_MARGIN_SAMPLES
            val fade = BG_FADE_SAMPLES
            val step = chunkSize - 2 * margin
            val keep = 2 * margin
            val inL = FloatArray(chunkSize)
            val inR = FloatArray(chunkSize)
            var inCount = 0
            var chunkIdx = 0
            var writtenFrames = 0L
            val tail = KaraokeOverlapTail(fade)
            val writeBuf = ByteBuffer.allocate(chunkSize * BYTES_PER_CACHED_FRAME)
                .order(ByteOrder.LITTLE_ENDIAN)

            fun flushAiChunk(validLen: Int, isEos: Boolean) {
                val ready = engine.processChunk(
                    chunkL = inL,
                    chunkR = inR,
                    validLen = validLen,
                    chunkIdx = chunkIdx++,
                    isEos = isEos,
                    margin = margin,
                    fade = fade,
                    tail = tail,
                    isCancelled = isCancelled,
                ) ?: return
                if (isCancelled() || ready.length <= 0) return

                writeBuf.clear()
                val mL = ready.mixL
                val mR = ready.mixR
                val iL = ready.instL
                val iR = ready.instR
                for (k in 0 until ready.length) {
                    writeBuf.putShort(mL[k])
                    writeBuf.putShort(mR[k])
                    writeBuf.putShort(iL[k])
                    writeBuf.putShort(iR[k])
                }
                writeBuf.flip()
                writerRaf.seek(CACHE_HEADER_BYTES + writtenFrames * BYTES_PER_CACHED_FRAME)
                writerRaf.channel.write(writeBuf)
                writtenFrames += ready.length
                session.sampleRate = sampleRate
                session.readyFrames = writtenFrames

                val estTotal = if (durationUs > 0L) (durationUs * sampleRate) / 1_000_000L else 0L
                val progress = if (estTotal > 0L) {
                    (writtenFrames.toFloat() / estTotal.toFloat()).coerceIn(0.02f, 0.99f)
                } else 0.5f
                _state.value = KaraokeCacheState.Preparing(mediaId, progress)
            }

            fun pushStereoSample(l: Float, r: Float) {
                inL[inCount] = l
                inR[inCount] = r
                inCount++
                if (inCount == chunkSize) {
                    flushAiChunk(validLen = chunkSize, isEos = false)
                    System.arraycopy(inL, step, inL, 0, keep)
                    System.arraycopy(inR, step, inR, 0, keep)
                    inCount = keep
                }
            }

            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false

            while (!outputDone && !isCancelled()) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val dst = codec.getInputBuffer(inIdx)
                        if (dst != null) {
                            val readSize = extractor.readSampleData(dst, 0)
                            if (readSize < 0) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                val pts = extractor.sampleTime.coerceAtLeast(0L)
                                codec.queueInputBuffer(inIdx, 0, readSize, pts, 0)
                                extractor.advance()
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                when {
                    outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val outFmt = codec.outputFormat
                        if (outFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = outFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                            session.sampleRate = sampleRate
                        }
                        if (outFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channelCount = outFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                        }
                        if (outFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                            pcmEncoding = outFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                        }
                    }
                    outIdx >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null && bufferInfo.size > 0) {
                            outBuf.position(bufferInfo.offset)
                            outBuf.limit(bufferInfo.offset + bufferInfo.size)
                            outBuf.order(ByteOrder.LITTLE_ENDIAN)
                            val ch = channelCount.coerceAtLeast(1)
                            when (pcmEncoding) {
                                android.media.AudioFormat.ENCODING_PCM_FLOAT -> {
                                    val frames = bufferInfo.size / (4 * ch)
                                    for (f in 0 until frames) {
                                        if (isCancelled()) break
                                        val l = outBuf.float
                                        val r = if (ch >= 2) outBuf.float else l
                                        for (c in 2 until ch) outBuf.float
                                        pushStereoSample(l, r)
                                    }
                                }
                                android.media.AudioFormat.ENCODING_PCM_32BIT -> {
                                    val frames = bufferInfo.size / (4 * ch)
                                    val inv = 1f / 2147483648f
                                    for (f in 0 until frames) {
                                        if (isCancelled()) break
                                        val l = outBuf.int * inv
                                        val r = if (ch >= 2) outBuf.int * inv else l
                                        for (c in 2 until ch) outBuf.int
                                        pushStereoSample(l, r)
                                    }
                                }
                                android.media.AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                                    val frames = bufferInfo.size / (3 * ch)
                                    val inv = 1f / 8388608f
                                    fun read24(): Float {
                                        val b0 = outBuf.get().toInt() and 0xFF
                                        val b1 = outBuf.get().toInt() and 0xFF
                                        val b2 = outBuf.get().toInt()
                                        return ((b2 shl 16) or (b1 shl 8) or b0) * inv
                                    }
                                    for (f in 0 until frames) {
                                        if (isCancelled()) break
                                        val l = read24()
                                        val r = if (ch >= 2) read24() else l
                                        for (c in 2 until ch) read24()
                                        pushStereoSample(l, r)
                                    }
                                }
                                else -> {
                                    val frames = bufferInfo.size / (2 * ch)
                                    val inv = 1f / 32768f
                                    for (f in 0 until frames) {
                                        if (isCancelled()) break
                                        val l = outBuf.short * inv
                                        val r = if (ch >= 2) outBuf.short * inv else l
                                        for (c in 2 until ch) outBuf.short
                                        pushStereoSample(l, r)
                                    }
                                }
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            if (isCancelled()) {
                sessions.remove(mediaId)
                runCatching { cacheFile.delete() }
                return
            }

            val minNeeded = if (chunkIdx > 0) margin - fade else 0
            if (inCount > minNeeded) {
                inL.fill(0f, inCount, chunkSize)
                inR.fill(0f, inCount, chunkSize)
                flushAiChunk(validLen = inCount, isEos = true)
            }

            writeHeader(writerRaf, sampleRate, writtenFrames, complete = true)
            session.sampleRate = sampleRate
            session.readyFrames = writtenFrames
            session.complete = true
            _state.value = KaraokeCacheState.Ready(mediaId)
            Timber.tag(KARAOKE_TAG).i(
                "Karaoke AI cache ready for $mediaId: $writtenFrames frames @ ${sampleRate}Hz (${cacheFile.length() / 1024} KB)"
            )
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
            runCatching { writerRaf?.close() }
            runCatching { tempSourceFile?.delete() }
        }
    }

    @UnstableApi
    private fun copyStreamToFile(
        factory: DataSource.Factory,
        uri: Uri,
        cacheKey: String,
        target: File,
        isCancelled: () -> Boolean,
    ) {
        val ds = factory.createDataSource()
        val spec = DataSpec.Builder()
            .setUri(uri)
            .setKey(cacheKey)
            .build()
        val buf = ByteArray(64 * 1024)
        var total = 0L
        try {
            ds.open(spec)
            target.outputStream().use { out ->
                while (!isCancelled()) {
                    val n = ds.read(buf, 0, buf.size)
                    if (n == C.RESULT_END_OF_INPUT) break
                    if (n > 0) {
                        out.write(buf, 0, n)
                        total += n
                        if (total > MAX_SOURCE_BYTES) break
                    }
                }
            }
        } finally {
            runCatching { ds.close() }
        }
    }

    private fun writeHeader(raf: RandomAccessFile, sampleRate: Int, totalFrames: Long, complete: Boolean) {
        val hdr = ByteBuffer.allocate(CACHE_HEADER_BYTES.toInt())
            .order(ByteOrder.LITTLE_ENDIAN)
            .putInt(CACHE_MAGIC)
            .putInt(sampleRate)
            .putLong(totalFrames)
            .putInt(if (complete) 1 else 0)
            .putInt(0)
            .array()
        raf.seek(0L)
        raf.write(hdr)
    }

    private const val BG_MARGIN_SAMPLES = 2048
    private const val BG_FADE_SAMPLES = 1024
}

// Delegates ExoPlayer's AudioSink so KaraokeAudioProcessor always knows the exact media timestamp
@UnstableApi
class KaraokeTimestampAudioSink(
    private val delegate: AudioSink,
    private val karaoke: KaraokeAudioProcessor,
) : AudioSink by delegate {
    private var streamOffsetUs: Long = 0L

    override fun setOutputStreamOffsetUs(outputStreamOffsetUs: Long) {
        if (streamOffsetUs != outputStreamOffsetUs) {
            streamOffsetUs = outputStreamOffsetUs
            karaoke.onSinkFlush()
        }
        delegate.setOutputStreamOffsetUs(outputStreamOffsetUs)
    }

    override fun handleBuffer(
        buffer: ByteBuffer,
        presentationTimeUs: Long,
        encodedAccessUnitCount: Int,
    ): Boolean {
        val mediaTimeUs = (presentationTimeUs - streamOffsetUs).coerceAtLeast(0L)
        karaoke.onAudioBufferTimeUs(mediaTimeUs)
        return delegate.handleBuffer(buffer, presentationTimeUs, encodedAccessUnitCount)
    }

    override fun flush() {
        karaoke.onSinkFlush()
        delegate.flush()
    }
}

internal object KaraokeOnnxRuntime {
    private val loadLock = Any()
    private val loading = AtomicBoolean(false)
    @Volatile private var loadFailed = false
    @Volatile var shared: SharedMdxEngine? = null
        private set

    fun ensureLoadedBlocking(context: Context): SharedMdxEngine? {
        shared?.let { return it }
        if (loadFailed || !KaraokeModelManager.isModelReady(context)) return null
        synchronized(loadLock) {
            shared?.let { return it }
            if (loadFailed) return null
            if (!loading.compareAndSet(false, true)) return shared
            return try {
                val file = KaraokeModelManager.modelFile(context.applicationContext)
                if (!file.exists() || file.length() < 1_000_000L) return null
                val env = OrtEnvironment.getEnvironment()
                val cores = Runtime.getRuntime().availableProcessors()
                // 4 threads on 8-core SoC uses the performance cluster for faster offline pre-computation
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
                    runCatching { addConfigEntry("session.intra_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.inter_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.set_denormal_as_zero", "1") }
                }
                val session = env.createSession(file.absolutePath, opts)
                val engine = SharedMdxEngine(env, session)
                shared = engine
                Timber.tag(KARAOKE_TAG).i(
                    "Karaoke ONNX ready (MLAS CPU, $threads threads): input=${engine.inputName}, " +
                        "dimF=${engine.dimF}, dimT=${engine.dimT}, nFft=${engine.nFft}, hop=${engine.hop}"
                )
                engine
            } catch (e: Throwable) {
                loadFailed = true
                Timber.tag(KARAOKE_TAG).e(e, "Failed to initialize Karaoke ONNX session")
                null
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

// Zero-stutter AudioProcessor:
// - Reads pre-computed AI instrumental from disk cache whenever available at current playback time.
// - Smoothly crossfades to low-CPU STFT Spectral Center Attenuation DSP whenever AI is still preparing.
// - Never blocks or backpressures ExoPlayer (0% stuttering, instant seeking, instant vocal slider).
@UnstableApi
class KaraokeAudioProcessor(
    private val context: Context,
) : AudioProcessor {

    private var inputFormat = AudioFormat.NOT_SET
    private var outputFormat = AudioFormat.NOT_SET
    private var buffer: ByteBuffer = AudioProcessor.EMPTY_BUFFER
    private var outputBuffer: ByteBuffer = AudioProcessor.EMPTY_BUFFER
    private var inputEnded = false

    @Volatile private var activeMediaId: String? = null
    @Volatile private var lastReportedMediaTimeUs: Long = 0L
    @Volatile private var needsAnchor: Boolean = true

    private var streamSamplePos: Long = 0L
    private var smoothedVocalGain: Float = 0.15f
    private var aiMixBlend: Float = 0f

    // Read-only cache page reader (owned exclusively by ExoPlayer playback thread)
    private var readerSession: KaraokeCacheSession? = null
    private var readerRaf: RandomAccessFile? = null
    private var pageStartFrame: Long = -1L
    private var pageFrameCount: Int = 0
    private val pageBytes = ByteArray(READ_PAGE_FRAMES * BYTES_PER_CACHED_FRAME)
    private val pageShorts = ByteBuffer.wrap(pageBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()

    // High-quality STFT Spectral Center Attenuation fallback (~1% CPU, bass & stereo sides 100% preserved)
    private val spectralDsp = SpectralCenterDsp()

    fun setMediaId(mediaId: String?) {
        if (activeMediaId != mediaId) {
            activeMediaId = mediaId
            needsAnchor = true
        }
    }

    internal fun onAudioBufferTimeUs(mediaTimeUs: Long) {
        lastReportedMediaTimeUs = mediaTimeUs
    }

    internal fun onSinkFlush() {
        needsAnchor = true
    }

    fun canBypass(): Boolean {
        if (!KaraokeState.enabled || outputFormat == AudioFormat.NOT_SET) {
            needsAnchor = true
            aiMixBlend = 0f
            return true
        }
        return false
    }

    // Kept for AudioFxChainProcessor API compatibility; playback never blocks or stalls anymore
    fun isBackpressured(): Boolean = false

    fun drainReadyOutput(): ByteBuffer = AudioProcessor.EMPTY_BUFFER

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
        spectralDsp.configure(inputAudioFormat.sampleRate.toFloat())
        closeReader()
        needsAnchor = true
        aiMixBlend = 0f
        return outputFormat
    }

    override fun isActive(): Boolean = outputFormat != AudioFormat.NOT_SET

    override fun queueInput(inputBuffer: ByteBuffer) {
        val remaining = inputBuffer.remaining()
        if (remaining == 0) return

        val isFloat = inputFormat.encoding == C.ENCODING_PCM_FLOAT
        val bytesPerFrame = if (isFloat) 8 else 4
        val frames = remaining / bytesPerFrame
        if (frames <= 0) return

        if (buffer.capacity() < remaining) {
            buffer = ByteBuffer.allocateDirect(remaining).order(ByteOrder.nativeOrder())
        } else {
            buffer.clear()
        }

        val sr = inputFormat.sampleRate.toLong()
        val reportedFrame = (lastReportedMediaTimeUs * sr) / 1_000_000L
        if (needsAnchor || abs(reportedFrame - streamSamplePos) > sr) {
            streamSamplePos = reportedFrame.coerceAtLeast(0L)
            needsAnchor = false
        }

        val session = activeMediaId?.let { KaraokeCacheManager.getSession(it) }
        val targetGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
        val inv16 = 1f / 32768f
        val invMix16 = 1f / 32767f

        var g = smoothedVocalGain
        var blend = aiMixBlend
        var pos = streamSamplePos

        for (i in 0 until frames) {
            val inL: Float
            val inR: Float
            if (isFloat) {
                inL = inputBuffer.float
                inR = inputBuffer.float
            } else {
                inL = inputBuffer.short * inv16
                inR = inputBuffer.short * inv16
            }

            g += (targetGain - g) * 0.002f

            var hasAi = false
            var aiL = 0f
            var aiR = 0f
            var fadeDownEarly = false

            if (session != null && session.sampleRate > 0) {
                val cacheSr = session.sampleRate.toLong()
                val cacheFrame = if (cacheSr == sr) pos else (pos * cacheSr) / sr
                val ready = session.readyFrames
                if (cacheFrame in 0L until ready) {
                    val idx = loadFrameIndex(session, cacheFrame)
                    if (idx >= 0) {
                        val base = idx * 4
                        val mL = pageShorts.get(base) * invMix16
                        val mR = pageShorts.get(base + 1) * invMix16
                        val iL = pageShorts.get(base + 2) * invMix16
                        val iR = pageShorts.get(base + 3) * invMix16
                        val invG = 1f - g
                        aiL = iL * invG + mL * g
                        aiR = iR * invG + mR * g
                        hasAi = true
                        if (!session.complete && cacheFrame >= ready - FADE_MARGIN_FRAMES) {
                            fadeDownEarly = true
                        }
                    }
                }
            }

            val outL: Float
            val outR: Float

            if (hasAi && !fadeDownEarly && blend >= 0.999f) {
                // Full AI cache active: zero DSP CPU cost!
                blend = 1f
                outL = aiL
                outR = aiR
            } else {
                spectralDsp.processSample(inL, inR, g)
                val dspL = spectralDsp.outL
                val dspR = spectralDsp.outR
                if (hasAi) {
                    blend = if (fadeDownEarly) {
                        (blend - BLEND_STEP).coerceAtLeast(0f)
                    } else {
                        (blend + BLEND_STEP).coerceAtMost(1f)
                    }
                    val invB = 1f - blend
                    outL = dspL * invB + aiL * blend
                    outR = dspR * invB + aiR * blend
                } else {
                    blend = 0f
                    outL = dspL
                    outR = dspR
                }
            }

            if (isFloat) {
                buffer.putFloat(outL.coerceIn(-1f, 1f))
                buffer.putFloat(outR.coerceIn(-1f, 1f))
            } else {
                buffer.putShort((outL.coerceIn(-1f, 1f) * 32767f).toInt().toShort())
                buffer.putShort((outR.coerceIn(-1f, 1f) * 32767f).toInt().toShort())
            }
            pos++
        }

        smoothedVocalGain = g
        aiMixBlend = blend
        streamSamplePos = pos

        buffer.flip()
        outputBuffer = buffer
    }

    private fun loadFrameIndex(session: KaraokeCacheSession, frame: Long): Int {
        if (readerSession !== session) {
            closeReader()
            if (!session.file.exists()) return -1
            readerRaf = runCatching { RandomAccessFile(session.file, "r") }.getOrNull() ?: return -1
            readerSession = session
        }
        val offset = frame - pageStartFrame
        if (pageStartFrame >= 0L && offset >= 0L && offset < pageFrameCount) {
            return offset.toInt()
        }
        val raf = readerRaf ?: return -1
        val avail = (session.readyFrames - frame).coerceAtMost(READ_PAGE_FRAMES.toLong()).toInt()
        if (avail <= 0) return -1
        val bytesToRead = avail * BYTES_PER_CACHED_FRAME
        return runCatching {
            raf.seek(CACHE_HEADER_BYTES + frame * BYTES_PER_CACHED_FRAME)
            var readTotal = 0
            while (readTotal < bytesToRead) {
                val n = raf.read(pageBytes, readTotal, bytesToRead - readTotal)
                if (n <= 0) break
                readTotal += n
            }
            val gotFrames = readTotal / BYTES_PER_CACHED_FRAME
            if (gotFrames <= 0) return -1
            pageStartFrame = frame
            pageFrameCount = gotFrames
            0
        }.getOrElse { -1 }
    }

    private fun closeReader() {
        runCatching { readerRaf?.close() }
        readerRaf = null
        readerSession = null
        pageStartFrame = -1L
        pageFrameCount = 0
    }

    override fun queueEndOfStream() {
        inputEnded = true
    }

    override fun getOutput(): ByteBuffer {
        val out = outputBuffer
        outputBuffer = AudioProcessor.EMPTY_BUFFER
        return out
    }

    override fun isEnded(): Boolean = inputEnded && outputBuffer === AudioProcessor.EMPTY_BUFFER

    @Deprecated("Deprecated in Java")
    override fun flush() {
        outputBuffer = AudioProcessor.EMPTY_BUFFER
        inputEnded = false
        needsAnchor = true
        aiMixBlend = 0f
        spectralDsp.reset()
        if (!KaraokeModelManager.isModelReady(context)) {
            KaraokeOnnxRuntime.unload()
        }
    }

    override fun reset() {
        flush()
        closeReader()
        buffer = AudioProcessor.EMPTY_BUFFER
        inputFormat = AudioFormat.NOT_SET
        outputFormat = AudioFormat.NOT_SET
    }

    private companion object {
        const val READ_PAGE_FRAMES = 4096
        const val FADE_MARGIN_FRAMES = 1536L
        const val BLEND_STEP = 1f / 1440f // ~30ms smooth crossfade @48kHz
    }
}

// Fast 2048-point STFT Spectral Center Attenuation DSP (4x overlap, exact Hann^2 COLA = 1.5):
// Suppresses strictly centered vocal bins in 150Hz..7.5kHz while preserving 100% of bass & stereo sides.
private class SpectralCenterDsp {
    private val n = 2048
    private val half = n / 2
    private val hop = 512
    private val invCola = 1f / 1.5f

    private val fft = FastMixedRadixFft(n)
    private val window = FloatArray(n) { i -> (0.5 * (1.0 - cos(2.0 * PI * i / n))).toFloat() }
    private val bandWeight = FloatArray(half + 1)

    private val inL = FloatArray(n)
    private val inR = FloatArray(n)
    private val olaL = FloatArray(n)
    private val olaR = FloatArray(n)
    private val readyL = FloatArray(hop)
    private val readyR = FloatArray(hop)
    private val zRe = FloatArray(n)
    private val zIm = FloatArray(n)
    private var readyPos = 0

    var outL: Float = 0f
        private set
    var outR: Float = 0f
        private set

    fun configure(sampleRate: Float) {
        val binHz = sampleRate / n.toFloat()
        for (f in 0..half) {
            val hz = f * binHz
            bandWeight[f] = when {
                hz < 150f -> 0f
                hz < 260f -> {
                    val t = (hz - 150f) / 110f
                    (0.5 * (1.0 - cos(PI * t))).toFloat()
                }
                hz <= 4200f -> 1f
                hz < 7500f -> {
                    val t = (hz - 4200f) / 3300f
                    (0.5 * (1.0 + cos(PI * t))).toFloat()
                }
                else -> 0f
            }
        }
        reset()
    }

    fun reset() {
        inL.fill(0f)
        inR.fill(0f)
        olaL.fill(0f)
        olaR.fill(0f)
        readyL.fill(0f)
        readyR.fill(0f)
        readyPos = 0
        outL = 0f
        outR = 0f
    }

    fun processSample(xL: Float, xR: Float, vocalLevel: Float) {
        outL = readyL[readyPos]
        outR = readyR[readyPos]
        inL[n - hop + readyPos] = xL
        inR[n - hop + readyPos] = xR
        readyPos++
        if (readyPos == hop) {
            processFrame(vocalLevel)
            readyPos = 0
        }
    }

    private fun processFrame(vocalLevel: Float) {
        for (i in 0 until n) {
            val w = window[i]
            zRe[i] = inL[i] * w
            zIm[i] = inR[i] * w
        }
        fft.transform(zRe, zIm, inverse = false)

        val remove = 1f - vocalLevel.coerceIn(0f, 1f)
        if (remove > 1e-4f) {
            for (f in 1 until half) {
                val bw = bandWeight[f]
                if (bw <= 0f) continue
                val nf = n - f
                val lr = 0.5f * (zRe[f] + zRe[nf])
                val li = 0.5f * (zIm[f] - zIm[nf])
                val rr = 0.5f * (zIm[f] + zIm[nf])
                val ri = 0.5f * (-zRe[f] + zRe[nf])

                val mr = 0.5f * (lr + rr)
                val mi = 0.5f * (li + ri)
                val sr = 0.5f * (lr - rr)
                val si = 0.5f * (li - ri)

                val midE = mr * mr + mi * mi
                val sideE = sr * sr + si * si
                val ratio = midE / (midE + sideE + 1e-12f)
                if (ratio > 0.52f) {
                    val norm = ((ratio - 0.52f) / 0.48f).coerceIn(0f, 1f)
                    val mask = norm * norm * bw
                    val gain = 1f - mask * remove
                    val nmr = mr * gain
                    val nmi = mi * gain
                    val olr = nmr + sr
                    val oli = nmi + si
                    val orr = nmr - sr
                    val ori = nmi - si
                    zRe[f] = olr - ori
                    zIm[f] = oli + orr
                    zRe[nf] = olr + ori
                    zIm[nf] = -oli + orr
                }
            }
        }

        fft.transform(zRe, zIm, inverse = true)
        for (i in 0 until n) {
            val w = window[i]
            olaL[i] += zRe[i] * w
            olaR[i] += zIm[i] * w
        }
        for (i in 0 until hop) {
            readyL[i] = olaL[i] * invCola
            readyR[i] = olaR[i] * invCola
        }
        System.arraycopy(olaL, hop, olaL, 0, n - hop)
        System.arraycopy(olaR, hop, olaR, 0, n - hop)
        olaL.fill(0f, n - hop, n)
        olaR.fill(0f, n - hop, n)
        System.arraycopy(inL, hop, inL, 0, n - hop)
        System.arraycopy(inR, hop, inR, 0, n - hop)
    }
}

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
            "BG ONNX chunk #$chunkIdx stft=${(tStft - t0) / 1_000_000L}ms " +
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

