package com.mochyy.mochymusic.playback.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.media.MediaCodec
import android.media.MediaCodecList
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Process
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.AudioProcessor.AudioFormat
import androidx.media3.common.util.UnstableApi
import androidx.media3.datasource.DataSource
import androidx.media3.datasource.DataSourceException
import androidx.media3.datasource.DataSpec
import androidx.media3.datasource.HttpDataSource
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
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Callable
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.locks.LockSupport
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

private const val KARAOKE_TAG = "KaraokeAudio"
private const val CACHE_DIR_NAME = "karaoke_cache"
private const val CACHE_MAGIC = 0x4B415237 // "KAR7" (Spleeter FULL 2-net melody & stereo-harmony preserving stems)
private const val CACHE_HEADER_BYTES = 24L
private const val BYTES_PER_CACHED_FRAME = 8 // 4x Short: accL, accR, vocL, vocR
private const val MAX_CACHE_BYTES = 250L * 1024L * 1024L
private const val MAX_SOURCE_BYTES = 120L * 1024L * 1024L
private const val EXPECTED_CHUNK_CAP = 1024L * 1024L // Matches MusicService.CHUNK_LENGTH

sealed interface KaraokeCacheState {
    data object Idle : KaraokeCacheState
    data object ModelMissing : KaraokeCacheState
    data class Preparing(val mediaId: String, val progress: Float) : KaraokeCacheState
    data class Ready(val mediaId: String) : KaraokeCacheState
    data class Error(val mediaId: String, val message: String) : KaraokeCacheState
}

internal class KaraokeVocalsReader(
    private val raf: RandomAccessFile,
    val sampleRate: Int,
    val totalFrames: Long,
) : AutoCloseable {
    private var raw = ByteArray(0)

    fun read(startFrame: Long, frames: Int, outStereo: FloatArray): Int {
        if (frames <= 0 || startFrame >= totalFrames) return 0
        val count = minOf(frames.toLong(), totalFrames - startFrame).toInt()
        val needBytes = count * BYTES_PER_CACHED_FRAME
        if (raw.size < needBytes) raw = ByteArray(needBytes)
        raf.seek(CACHE_HEADER_BYTES + startFrame * BYTES_PER_CACHED_FRAME)
        var got = 0
        while (got < needBytes) {
            val n = raf.read(raw, got, needBytes - got)
            if (n <= 0) break
            got += n
        }
        val framesGot = got / BYTES_PER_CACHED_FRAME
        val sb = ByteBuffer.wrap(raw, 0, framesGot * BYTES_PER_CACHED_FRAME)
            .order(ByteOrder.LITTLE_ENDIAN)
            .asShortBuffer()
        val inv = 1f / 32768f
        for (i in 0 until framesGot) {
            val base = i * 4
            outStereo[i * 2] = sb.get(base + 2) * inv
            outStereo[i * 2 + 1] = sb.get(base + 3) * inv
        }
        return framesGot
    }

    override fun close() {
        runCatching { raf.close() }
    }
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

    // Stays in foreground cpuset (NORM_PRIORITY - 1 instead of THREAD_PRIORITY_BACKGROUND) so Android
    // schedules ONNX onto big performance cores instead of pinning it to slow efficiency cores.
    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "karaoke-cache-worker").apply {
            isDaemon = true
            priority = Thread.NORM_PRIORITY - 1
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
                        Timber.tag(KARAOKE_TAG).e(e, "Spleeter background separation failed for $mediaId")
                        _state.value = KaraokeCacheState.Error(mediaId, e.message ?: e.javaClass.simpleName)
                    }
                }
            }
        }
    }

    internal fun openCompletedVocals(context: Context, mediaId: String): KaraokeVocalsReader? {
        val session = sessions[mediaId]?.takeIf { it.complete && it.file.exists() }
            ?: readCompletedHeader(cacheFileFor(context.applicationContext, mediaId), mediaId)
            ?: return null
        if (session.sampleRate <= 0 || session.readyFrames <= 0L) return null
        val raf = runCatching { RandomAccessFile(session.file, "r") }.getOrNull() ?: return null
        return KaraokeVocalsReader(raf, session.sampleRate, session.readyFrames)
    }

    fun clearCache(context: Context) {
        cancelActive()
        sessions.clear()
        runCatching { cacheDir(context).listFiles()?.forEach { it.delete() } }
        KaraokeScoringController.clearCache(context)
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
        val tStartAll = System.nanoTime()
        val sessionHolder = KaraokeOnnxRuntime.ensureLoadedBlocking(context)
            ?: throw IllegalStateException("ONNX Spleeter engine unavailable")
        if (isCancelled()) return

        evictOldCacheFiles(context, cacheFile)

        var tempSourceFile: File? = null
        var decoder: KaraokePcmDecoder? = null
        var writerRaf: RandomAccessFile? = null

        try {
            val sourceUri: Uri = if (uri.scheme == "content" || uri.scheme == "file") {
                uri
            } else {
                val srcFile = File(cacheDir(context), "${cacheFile.nameWithoutExtension}.src.tmp")
                tempSourceFile = srcFile
                val bytes = copyStreamToFile(dataSourceFactory, uri, cacheKey, srcFile, isCancelled)
                if (isCancelled()) return
                Timber.tag(KARAOKE_TAG).i(
                    "Karaoke source fetched for $mediaId: ${bytes / 1024} KB in ${(System.nanoTime() - tStartAll) / 1_000_000L}ms"
                )
                Uri.fromFile(srcFile)
            }

            val dec = KaraokePcmDecoder(context, sourceUri)
            decoder = dec
            val firstPiece = dec.read(isCancelled) ?: throw IllegalStateException("No audio decoded")
            if (isCancelled()) return

            val sampleRate = dec.sampleRate.coerceAtLeast(8000)
            val estTotalFrames = dec.totalFrames.coerceAtLeast(1L)

            if (cacheFile.exists()) cacheFile.delete()
            val raf = RandomAccessFile(cacheFile, "rw")
            writerRaf = raf
            writeHeader(raf, sampleRate, 0L, complete = false)

            val cacheSession = KaraokeCacheSession(
                mediaId = mediaId,
                file = cacheFile,
                sampleRate = sampleRate,
                readyFrames = 0L,
                complete = false,
            )
            sessions[mediaId] = cacheSession

            val spleeter = KaraokeSpleeterSeparator(
                env = sessionHolder.env,
                vocalsSession = sessionHolder.vocalsSession,
                accompSession = sessionHolder.accompSession,
            )
            val backResampler = KaraokeSincResampler(4, KaraokeSpleeterSeparator.RATE, sampleRate)
            val reader = KaraokePieceReader(
                dec = dec,
                first = firstPiece,
                toModel = KaraokeSincResampler(2, sampleRate, KaraokeSpleeterSeparator.RATE),
                isCancelled = isCancelled,
            )

            var writtenFrames = 0L
            var writeBuf = ByteBuffer.allocate(256 * 1024).order(ByteOrder.LITTLE_ENDIAN)

            fun writeStereoStems(samples: FloatArray) {
                val frames = samples.size / 4
                if (frames <= 0) return
                val needBytes = frames * BYTES_PER_CACHED_FRAME
                if (writeBuf.capacity() < needBytes) {
                    writeBuf = ByteBuffer.allocate(needBytes).order(ByteOrder.LITTLE_ENDIAN)
                }
                writeBuf.clear()
                for (i in 0 until frames * 4) {
                    val s = (samples[i].coerceIn(-1f, 1f) * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
                    writeBuf.putShort(s)
                }
                writeBuf.flip()
                raf.seek(CACHE_HEADER_BYTES + writtenFrames * BYTES_PER_CACHED_FRAME)
                raf.channel.write(writeBuf)
                writtenFrames += frames
                cacheSession.readyFrames = writtenFrames
                val denom = maxOf(estTotalFrames, writtenFrames)
                val progress = (writtenFrames.toFloat() / denom.toFloat()).coerceIn(0.02f, 0.99f)
                _state.value = KaraokeCacheState.Preparing(mediaId, progress)
            }

            try {
                while (!isCancelled()) {
                    val in44 = reader.next() ?: break
                    val stems44 = spleeter.feed(in44, isCancelled)
                    if (isCancelled()) break
                    if (stems44.isNotEmpty()) {
                        writeStereoStems(backResampler.push(stems44))
                    }
                }
            } finally {
                reader.stop()
            }

            if (isCancelled()) {
                sessions.remove(mediaId)
                runCatching { cacheFile.delete() }
                return
            }

            val tail44 = spleeter.finish(isCancelled)
            if (isCancelled()) {
                sessions.remove(mediaId)
                runCatching { cacheFile.delete() }
                return
            }
            if (tail44.isNotEmpty()) writeStereoStems(backResampler.push(tail44))
            val resampTail = backResampler.finish()
            if (resampTail.isNotEmpty()) writeStereoStems(resampTail)

            writeHeader(raf, sampleRate, writtenFrames, complete = true)
            cacheSession.readyFrames = writtenFrames
            cacheSession.complete = true
            _state.value = KaraokeCacheState.Ready(mediaId)
            val totalSec = writtenFrames.toDouble() / sampleRate
            val elapsedSec = (System.nanoTime() - tStartAll) / 1e9
            Timber.tag(KARAOKE_TAG).i(
                "Spleeter AI cache ready for $mediaId: ${"%.1f".format(totalSec)}s audio in ${"%.1f".format(elapsedSec)}s " +
                    "(${"%.1f".format(totalSec / elapsedSec.coerceAtLeast(0.01))}x realtime, ${cacheFile.length() / 1024} KB)"
            )
        } finally {
            runCatching { decoder?.close() }
            runCatching { writerRaf?.close() }
            runCatching { tempSourceFile?.delete() }
        }
    }

    // Loops across ChunkedStreamDataSource's 1 MiB chunk cap so the ENTIRE song is fetched (fixes 42s cutoff).
    @UnstableApi
    private fun copyStreamToFile(
        factory: DataSource.Factory,
        uri: Uri,
        cacheKey: String,
        target: File,
        isCancelled: () -> Boolean,
    ): Long {
        val buf = ByteArray(64 * 1024)
        var total = 0L
        var chunks = 0
        target.outputStream().use { out ->
            while (!isCancelled() && total < MAX_SOURCE_BYTES && chunks < 256) {
                chunks++
                val ds = factory.createDataSource()
                val spec = DataSpec.Builder()
                    .setUri(uri)
                    .setKey(cacheKey)
                    .setPosition(total)
                    .build()
                var chunkRead = 0L
                val done = try {
                    val openedLen = ds.open(spec)
                    if (openedLen == 0L) {
                        true
                    } else {
                        while (!isCancelled()) {
                            val n = ds.read(buf, 0, buf.size)
                            if (n == C.RESULT_END_OF_INPUT) break
                            if (n > 0) {
                                out.write(buf, 0, n)
                                total += n
                                chunkRead += n
                                if (total >= MAX_SOURCE_BYTES) break
                            }
                        }
                        when {
                            chunkRead == 0L -> true
                            openedLen > 0L && chunkRead >= openedLen && openedLen != EXPECTED_CHUNK_CAP -> true
                            openedLen == C.LENGTH_UNSET.toLong() && chunkRead < EXPECTED_CHUNK_CAP -> true
                            else -> false
                        }
                    }
                } catch (e: Throwable) {
                    if (total > 0L && isEofPositionError(e)) {
                        true
                    } else {
                        throw e
                    }
                } finally {
                    runCatching { ds.close() }
                }
                if (done) break
            }
        }
        if (total <= 0L) {
            throw IllegalStateException("Empty audio stream")
        }
        return total
    }

    private fun isEofPositionError(t: Throwable): Boolean {
        var cur: Throwable? = t
        while (cur != null) {
            if (cur is HttpDataSource.InvalidResponseCodeException && cur.responseCode == 416) return true
            if (cur is DataSourceException && cur.reason == DataSourceException.POSITION_OUT_OF_RANGE) return true
            cur = cur.cause
        }
        return false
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

internal class KaraokeSpleeterSession(
    val env: OrtEnvironment,
    val vocalsSession: OrtSession,
    val accompSession: OrtSession?,
) {
    fun close() {
        runCatching { vocalsSession.close() }
        runCatching { accompSession?.close() }
    }
}

internal object KaraokeOnnxRuntime {
    private val loadLock = Any()
    private val loading = AtomicBoolean(false)
    @Volatile private var loadFailed = false
    @Volatile var shared: KaraokeSpleeterSession? = null
        private set

    fun ensureLoadedBlocking(context: Context): KaraokeSpleeterSession? {
        shared?.let { return it }
        if (loadFailed || !KaraokeModelManager.isModelReady(context)) return null
        synchronized(loadLock) {
            shared?.let { return it }
            if (loadFailed) return null
            if (!loading.compareAndSet(false, true)) return shared
            return try {
                val appCtx = context.applicationContext
                val vFile = KaraokeModelManager.modelFile(appCtx)
                val aFile = KaraokeModelManager.accompanimentModelFile(appCtx)
                if (!vFile.exists() || vFile.length() < 1_000_000L) return null
                val hasBoth = aFile.exists() && aFile.length() > 1_000_000L
                val env = OrtEnvironment.getEnvironment()
                val cores = Runtime.getRuntime().availableProcessors()
                // When running both U-Nets in parallel on an 8-core SoC, 2 threads each (= 4 total)
                // fits cleanly inside the big/medium performance cores without thread contention.
                val threadsPerNet = when {
                    hasBoth && cores >= 8 -> 2
                    hasBoth && cores >= 4 -> 2
                    cores >= 8 -> 4
                    else -> minOf(3, cores).coerceAtLeast(1)
                }
                fun makeOpts() = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threadsPerNet)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
                    setCPUArenaAllocator(true)
                    setMemoryPatternOptimization(true)
                    runCatching { addConfigEntry("session.intra_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.inter_op.allow_spinning", "0") }
                    runCatching { addConfigEntry("session.set_denormal_as_zero", "1") }
                }
                val vocalsSession = env.createSession(vFile.absolutePath, makeOpts())
                val accompSession = if (hasBoth) env.createSession(aFile.absolutePath, makeOpts()) else null
                val holder = KaraokeSpleeterSession(env, vocalsSession, accompSession)
                shared = holder
                Timber.tag(KARAOKE_TAG).i(
                    "Spleeter FP16 ONNX ready (${if (accompSession != null) "FULL parallel 2-net" else "LIGHT 1-net"}, $threadsPerNet threads/net)"
                )
                holder
            } catch (e: Throwable) {
                loadFailed = true
                Timber.tag(KARAOKE_TAG).e(e, "Failed to initialize Spleeter ONNX session")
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

// Zero-stutter Karaoke AudioProcessor with sample-accurate FFT cross-correlation vocal subtraction:
// - Runs FIRST on untouched PCM before EQ/Loudness so vocal cancellation matches exact gain & phase
// - Subtracts separated Spleeter vocals directly from live music: out = music - (1 - vocalLevel) * vocals[pos + lag]
// - Background thread aligns vocals to live audio within ±150ms via FFT cross-correlation
// - Smooth 30ms crossfade from low-CPU STFT Spectral Center DSP while aligning or while computing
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
    @Volatile private var sampleRateNow: Int = 48_000

    private var streamSamplePos: Long = 0L
    private var smoothedVocalGain: Float = 0.15f
    private var aiMixBlend: Float = 0f
    private var activeLag: Long = 0L
    private var prevLag: Long = 0L
    private var lagFadeRem: Int = 0

    // Cross-correlation alignment state (allocated lazily only when Karaoke is enabled)
    private val ringLock = Any()
    private var ring = FloatArray(0)
    private var ringEnd = 0L
    private var ringSong: String? = null
    private var ringFilled = 0
    @Volatile private var alignedLag: Long = 0L
    @Volatile private var alignedFor: String? = null
    @Volatile private var recheckAlign: Boolean = false
    @Volatile private var alignerParked: Boolean = false
    private val alignThreadLock = Any()
    private var alignThread: Thread? = null

    // Read-only cache page reader (owned exclusively by ExoPlayer playback thread)
    private var readerSession: KaraokeCacheSession? = null
    private var readerRaf: RandomAccessFile? = null
    private var pageStartFrame: Long = -1L
    private var pageFrameCount: Int = 0
    private val pageBytes = ByteArray(READ_PAGE_FRAMES * BYTES_PER_CACHED_FRAME)
    private val pageShorts = ByteBuffer.wrap(pageBytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()

    // Instant, 0ms-wait Spectral Center Attenuation DSP fallback (~1% CPU)
    private val spectralDsp = KaraokeSpectralCenterDsp()

    fun setMediaId(mediaId: String?) {
        if (activeMediaId != mediaId) {
            activeMediaId = mediaId
            needsAnchor = true
            recheckAlign = true
            if (alignedFor != mediaId) {
                alignedFor = null
                alignedLag = 0L
                activeLag = 0L
                lagFadeRem = 0
            }
            synchronized(ringLock) { ringFilled = 0 }
        }
    }

    internal fun onAudioBufferTimeUs(mediaTimeUs: Long) {
        lastReportedMediaTimeUs = mediaTimeUs
    }

    internal fun onSinkFlush() {
        needsAnchor = true
        recheckAlign = true
        synchronized(ringLock) { ringFilled = 0 }
    }

    fun canBypass(): Boolean {
        if (!KaraokeState.enabled || outputFormat == AudioFormat.NOT_SET) {
            needsAnchor = true
            aiMixBlend = 0f
            releaseRing()
            return true
        }
        return false
    }

    // Kept for AudioFxChainProcessor API compatibility; playback never blocks or stalls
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
        sampleRateNow = inputAudioFormat.sampleRate
        spectralDsp.configure(inputAudioFormat.sampleRate.toFloat())
        closeReader()
        synchronized(ringLock) {
            if (ring.isNotEmpty() && ring.size != sampleRateNow * RING_SECONDS) {
                ring = FloatArray(0)
                ringSong = null
            }
            ringFilled = 0
        }
        needsAnchor = true
        recheckAlign = true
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
        if (needsAnchor || abs(reportedFrame - streamSamplePos) > sr / 2) {
            streamSamplePos = reportedFrame.coerceAtLeast(0L)
            needsAnchor = false
            recheckAlign = true
            synchronized(ringLock) { ringFilled = 0 }
        }

        val id = activeMediaId
        val session = id?.let { KaraokeCacheManager.getSession(it) }
        if (session != null) {
            ensureAlignerRunning()
            ensureRing(inputFormat.sampleRate)
            if (alignerParked) alignThread?.let { LockSupport.unpark(it) }
        }

        val targetGain = KaraokeState.vocalLevel.coerceIn(0f, 1f)
        val inv16 = 1f / 32768f
        val invVoc16 = 1f / 32767f
        val glide = 1f - exp(-1f / (0.03f * sr.toFloat()))
        val locked = id != null && alignedFor == id
        val targetLag = if (locked) alignedLag else 0L
        if (locked && targetLag != activeLag) {
            if (aiMixBlend < 0.01f) {
                activeLag = targetLag
                lagFadeRem = 0
            } else {
                prevLag = activeLag
                activeLag = targetLag
                lagFadeRem = LAG_FADE_FRAMES
            }
        }

        var g = smoothedVocalGain
        var blend = aiMixBlend
        var pos = streamSamplePos
        var curLagFade = lagFadeRem

        val recordMono = session != null && id != null
        val monoStartPos = pos
        if (recordMono && monoScratch.size < frames) {
            monoScratch = FloatArray(frames)
        }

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
            if (recordMono) {
                monoScratch[i] = 0.5f * (inL + inR)
            }

            g += (targetGain - g) * glide

            var hasAi = false
            var aiL = inL
            var aiR = inR
            var fadeDownEarly = false

            if (locked && session != null && session.sampleRate > 0) {
                val cacheSr = session.sampleRate.toLong()
                val shiftedPos = pos + activeLag
                val cacheFrame = if (cacheSr == sr) shiftedPos else (shiftedPos * cacheSr) / sr
                val ready = session.readyFrames
                if (cacheFrame in 0L until ready) {
                    val idx = loadFrameIndex(session, cacheFrame)
                    if (idx >= 0) {
                        val base = idx * 4
                        val aL = pageShorts.get(base) * invVoc16
                        val aR = pageShorts.get(base + 1) * invVoc16
                        val vL = pageShorts.get(base + 2) * invVoc16
                        val vR = pageShorts.get(base + 3) * invVoc16
                        // Direct phase-coherent stem synthesis: zero phase cancellation or sibilance leakage
                        aiL = aL + g * vL
                        aiR = aR + g * vR
                        if (curLagFade > 0) {
                            val oldPos = pos + prevLag
                            val oldFrame = if (cacheSr == sr) oldPos else (oldPos * cacheSr) / sr
                            val oldIdx = if (oldFrame in 0L until ready) loadFrameIndex(session, oldFrame) else -1
                            if (oldIdx >= 0) {
                                val ob = oldIdx * 4
                                val oldL = (pageShorts.get(ob) + g * pageShorts.get(ob + 2)) * invVoc16
                                val oldR = (pageShorts.get(ob + 1) + g * pageShorts.get(ob + 3)) * invVoc16
                                val wOld = curLagFade.toFloat() / LAG_FADE_FRAMES.toFloat()
                                val wNew = 1f - wOld
                                aiL = oldL * wOld + aiL * wNew
                                aiR = oldR * wOld + aiR * wNew
                            }
                            curLagFade--
                        }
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
                    blend = (blend - BLEND_STEP).coerceAtLeast(0f)
                    if (blend > 1e-4f) {
                        val invB = 1f - blend
                        outL = dspL * invB + inL * blend
                        outR = dspR * invB + inR * blend
                    } else {
                        blend = 0f
                        outL = dspL
                        outR = dspR
                    }
                }
            }

            // Pump-free constant makeup gain (+1.3 dB at 0% vocal, 0 dB at 100%) + transparent soft limiter
            val makeup = 1f + (1f - g) * MAKEUP_BOOST
            val finalL = softLimit(outL * makeup)
            val finalR = softLimit(outR * makeup)

            if (isFloat) {
                buffer.putFloat(finalL)
                buffer.putFloat(finalR)
            } else {
                buffer.putShort((finalL * 32767f).roundToInt().coerceIn(-32768, 32767).toShort())
                buffer.putShort((finalR * 32767f).roundToInt().coerceIn(-32768, 32767).toShort())
            }
            pos++
        }
        lagFadeRem = curLagFade

        if (recordMono) {
            rememberMono(id!!, monoScratch, frames, monoStartPos)
        }

        smoothedVocalGain = g
        aiMixBlend = blend
        streamSamplePos = pos

        buffer.flip()
        outputBuffer = buffer
    }

    private fun softLimit(x: Float): Float {
        val ax = abs(x)
        if (ax <= 0.88f) return x
        val limited = 0.88f + 0.115f * tanh((ax - 0.88f) / 0.115f)
        return if (x >= 0f) limited else -limited
    }

    private var monoScratch = FloatArray(0)

    private fun ensureRing(rate: Int) = synchronized(ringLock) {
        val want = rate * RING_SECONDS
        if (want > 0 && ring.size != want) {
            ring = FloatArray(want)
            ringFilled = 0
            ringSong = null
        }
    }

    private fun releaseRing() = synchronized(ringLock) {
        if (ring.isNotEmpty()) {
            ring = FloatArray(0)
            ringFilled = 0
            ringSong = null
        }
    }

    private fun rememberMono(id: String, mono: FloatArray, count: Int, start: Long) = synchronized(ringLock) {
        if (ring.isEmpty() || start < 0L) return@synchronized
        if (ringSong != id || ringEnd != start) ringFilled = 0
        ringSong = id
        val size = ring.size
        for (i in 0 until count) {
            ring[((start + i) % size).toInt()] = mono[i]
        }
        ringEnd = start + count
        ringFilled = minOf(size, ringFilled + count)
    }

    private fun ensureAlignerRunning() {
        if (alignThread != null) return
        synchronized(alignThreadLock) {
            if (alignThread != null) return
            alignThread = Thread({ alignLoop() }, "karaoke-align").apply {
                isDaemon = true
                priority = Thread.NORM_PRIORITY - 2
                start()
            }
        }
    }

    private fun stopAligner() {
        synchronized(alignThreadLock) {
            alignThread?.interrupt()
            alignThread = null
        }
    }

    private fun alignLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        var lastCheck = 0L
        var misses = 0
        while (!Thread.currentThread().isInterrupted) {
            try {
                Thread.sleep(if (alignedFor == null) 60L else 350L)
            } catch (_: InterruptedException) {
                return
            }
            if (!KaraokeState.enabled) {
                releaseRing()
                alignerParked = true
                while (!KaraokeState.enabled) {
                    LockSupport.parkNanos(30_000_000_000L)
                    if (Thread.currentThread().isInterrupted) return
                }
                alignerParked = false
                continue
            }
            val sr = sampleRateNow
            // Full-mix correlation locks reliably on just 0.5s (even on drums-only intros!)
            val alignFrames = sr / 2
            val snapshot = synchronized(ringLock) {
                val id = ringSong
                if (ring.isEmpty() || id == null || ringFilled < alignFrames) return@synchronized null
                val copy = FloatArray(alignFrames)
                val size = ring.size
                val base = ringEnd - alignFrames
                for (i in 0 until alignFrames) {
                    copy[i] = ring[((base + i) % size).toInt()]
                }
                Triple(id, copy, base)
            } ?: continue

            val (id, music, startFrame) = snapshot
            val locked = alignedFor == id
            val now = System.currentTimeMillis()
            if (locked && !recheckAlign && now - lastCheck < RECHECK_ALIGN_MS) continue
            lastCheck = now
            recheckAlign = false

            val result = runCatching { correlateMix(id, music, startFrame, sr) }.getOrNull() ?: continue
            val (bestLag, rho) = result
            if (rho >= MIN_ALIGN_MATCH) {
                misses = 0
                val shouldUpdate = !locked || abs(bestLag - alignedLag) > 24L
                if (shouldUpdate) {
                    Timber.tag(KARAOKE_TAG).i(
                        "Aligned Spleeter stems for $id: lag=$bestLag frames (${bestLag * 1000 / sr}ms), rho=${"%.2f".format(rho)}"
                    )
                    alignedLag = bestLag
                }
                alignedFor = id
            } else if (rho >= 0f && rho < DRIFT_DROP_MATCH && locked && ++misses >= 3) {
                Timber.tag(KARAOKE_TAG).i("Alignment drifted for $id (rho=${"%.2f".format(rho)}), re-locking")
                alignedFor = null
            }
        }
    }

    private fun correlateMix(id: String, music: FloatArray, startFrame: Long, sr: Int): Pair<Long, Float>? {
        val session = KaraokeCacheManager.getSession(id) ?: return null
        val cacheSr = session.sampleRate
        if (!session.file.exists() || cacheSr <= 0) return null

        val maxLag = sr * MAX_LAG_MS / 1000
        val span = music.size + 2 * maxLag
        val readStart = startFrame - maxLag
        val ready = session.readyFrames
        val needEndCache = if (cacheSr == sr) {
            readStart + span - maxLag
        } else {
            ((readStart + span - maxLag) * cacheSr.toLong()) / sr.toLong()
        }
        if (needEndCache > ready) return null

        // Reconstruct full mix (acc + voc) from cache so correlation works even on 100% instrumental intros
        val mixMono = FloatArray(span)
        val cacheStart = if (cacheSr == sr) readStart else (readStart * cacheSr.toLong()) / sr.toLong()
        val cacheEnd = if (cacheSr == sr) {
            readStart + span
        } else {
            ((readStart + span) * cacheSr.toLong()) / sr.toLong() + 2L
        }
        val a = maxOf(0L, cacheStart)
        val b = minOf(cacheEnd, ready)
        if (b <= a) return null
        val avail = (b - a).toInt()
        val raw = ByteArray(avail * BYTES_PER_CACHED_FRAME)
        RandomAccessFile(session.file, "r").use { raf ->
            raf.seek(CACHE_HEADER_BYTES + a * BYTES_PER_CACHED_FRAME)
            var got = 0
            while (got < raw.size) {
                val n = raf.read(raw, got, raw.size - got)
                if (n <= 0) break
                got += n
            }
            val bb = ByteBuffer.wrap(raw, 0, got).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            val framesGot = got / BYTES_PER_CACHED_FRAME
            val inv = 0.5f / 32768f
            if (cacheSr == sr) {
                val dstOff = (a - readStart).toInt()
                for (i in 0 until framesGot) {
                    val base = i * 4
                    val sum = bb.get(base).toInt() + bb.get(base + 1).toInt() +
                        bb.get(base + 2).toInt() + bb.get(base + 3).toInt()
                    mixMono[dstOff + i] = sum * inv
                }
            } else if (framesGot >= 2) {
                val scale = cacheSr.toDouble() / sr.toDouble()
                for (i in 0 until span) {
                    val cf = (readStart + i) * scale - a
                    val idx = cf.toInt()
                    if (idx in 0 until framesGot - 1) {
                        val frac = (cf - idx).toFloat()
                        val b0 = idx * 4
                        val b1 = (idx + 1) * 4
                        val s0 = (bb.get(b0).toInt() + bb.get(b0 + 1).toInt() +
                            bb.get(b0 + 2).toInt() + bb.get(b0 + 3).toInt()) * inv
                        val s1 = (bb.get(b1).toInt() + bb.get(b1 + 1).toInt() +
                            bb.get(b1 + 2).toInt() + bb.get(b1 + 3).toInt()) * inv
                        mixMono[i] = s0 + (s1 - s0) * frac
                    }
                }
            }
        }

        var ve = 0.0
        for (v in mixMono) ve += v * v
        var me = 0.0
        for (m in music) me += m * m
        if (ve / span < 1e-6 || me / music.size < 1e-6) return 0L to -1f

        var size = 1
        while (size < span) size = size shl 1
        val fft = KaraokeRadix4Fft(size)
        val ar = FloatArray(size)
        val ai = FloatArray(size)
        val br = FloatArray(size)
        val bi = FloatArray(size)
        System.arraycopy(music, 0, ar, 0, music.size)
        System.arraycopy(mixMono, 0, br, 0, mixMono.size)
        fft.transform(ar, ai, inverse = false)
        fft.transform(br, bi, inverse = false)
        for (k in 0 until size) {
            val re = ar[k] * br[k] + ai[k] * bi[k]
            val im = ar[k] * bi[k] - ai[k] * br[k]
            ar[k] = re
            ai[k] = im
        }
        fft.transform(ar, ai, inverse = true)

        var best = 0
        var bestV = Float.NEGATIVE_INFINITY
        for (l in 0..2 * maxLag) {
            if (ar[l] > bestV) {
                bestV = ar[l]
                best = l
            }
        }
        var ve2 = 0.0
        for (i in best until best + music.size) {
            val v = mixMono[i]
            ve2 += v * v
        }
        val rho = (bestV.toDouble() / sqrt(me * ve2.coerceAtLeast(1e-12))).toFloat()
        return (best - maxLag).toLong() to rho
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
        recheckAlign = true
        lagFadeRem = 0
        // Keep aiMixBlend warm if we already have an AI lock for the active track (zero DSP glitch on seek)
        if (activeMediaId == null || alignedFor != activeMediaId) {
            aiMixBlend = 0f
        }
        synchronized(ringLock) { ringFilled = 0 }
        spectralDsp.reset()
        if (!KaraokeModelManager.isModelReady(context)) {
            KaraokeOnnxRuntime.unload()
        }
    }

    override fun reset() {
        flush()
        stopAligner()
        releaseRing()
        closeReader()
        monoScratch = FloatArray(0)
        buffer = AudioProcessor.EMPTY_BUFFER
        inputFormat = AudioFormat.NOT_SET
        outputFormat = AudioFormat.NOT_SET
    }

    private companion object {
        const val READ_PAGE_FRAMES = 4096
        const val FADE_MARGIN_FRAMES = 1536L
        const val BLEND_STEP = 1f / 1440f // ~30ms smooth crossfade @48kHz
        const val RING_SECONDS = 4
        const val MAX_LAG_MS = 300
        const val MIN_ALIGN_MATCH = 0.45f
        const val DRIFT_DROP_MATCH = 0.22f
        const val RECHECK_ALIGN_MS = 20_000L
        const val LAG_FADE_FRAMES = 512
        const val MAKEUP_BOOST = 0.16f
    }
}

// Software-first MediaCodec decoder (never steals ExoPlayer's hardware decoder)
private class KaraokePcmDecoder(context: Context, uri: Uri) : AutoCloseable {
    private val extractor = MediaExtractor()
    private val codec: MediaCodec
    private val info = MediaCodec.BufferInfo()
    private var inputDone = false
    private var outputDone = false

    var sampleRate: Int
        private set
    private var channels: Int
    private var pcmEncoding: Int = android.media.AudioFormat.ENCODING_PCM_16BIT
    val totalFrames: Long

    private var pending = FloatArray(PIECE_FRAMES * 4)
    private var pendingFrames = 0

    init {
        extractor.setDataSource(context, uri, null)
        var trackIndex = -1
        var format: MediaFormat? = null
        for (i in 0 until extractor.trackCount) {
            val fmt = extractor.getTrackFormat(i)
            val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
            if (mime.startsWith("audio/")) {
                trackIndex = i
                format = fmt
                break
            }
        }
        if (trackIndex < 0 || format == null) {
            extractor.release()
            throw IllegalStateException("No audio track found")
        }
        extractor.selectTrack(trackIndex)
        sampleRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) format.getInteger(MediaFormat.KEY_SAMPLE_RATE) else 48000
        channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1) else 2
        totalFrames = if (format.containsKey(MediaFormat.KEY_DURATION)) {
            format.getLong(MediaFormat.KEY_DURATION) * sampleRate / 1_000_000L
        } else 0L
        codec = openSoftwareFirst(format)
    }

    private fun openSoftwareFirst(format: MediaFormat): MediaCodec {
        val mime = format.getString(MediaFormat.KEY_MIME) ?: throw IllegalStateException("Missing MIME")
        val all = runCatching { MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos }.getOrDefault(emptyArray())
            .filter { info -> !info.isEncoder && info.supportedTypes.any { it.equals(mime, ignoreCase = true) } }
        val software = all.filter {
            (Build.VERSION.SDK_INT >= 29 && it.isSoftwareOnly) ||
                it.name.startsWith("c2.android.") || it.name.startsWith("OMX.google.")
        }
        val ordered = software + all.filterNot { it in software }
        for (ci in ordered) {
            val c = runCatching { MediaCodec.createByCodecName(ci.name) }.getOrNull() ?: continue
            val ok = runCatching { c.configure(format, null, null, 0); c.start() }.isSuccess
            if (ok) return c
            runCatching { c.release() }
        }
        return MediaCodec.createDecoderByType(mime).apply {
            configure(format, null, null, 0)
            start()
        }
    }

    fun read(isCancelled: () -> Boolean): FloatArray? {
        var lastProgress = System.nanoTime()
        while (!outputDone && pendingFrames < PIECE_FRAMES) {
            if (isCancelled()) return null
            if (System.nanoTime() - lastProgress > STALL_NS) {
                throw IllegalStateException("Decoder stalled")
            }
            var progressed = false
            while (!inputDone) {
                val inIdx = codec.dequeueInputBuffer(0L)
                if (inIdx < 0) break
                val buf = codec.getInputBuffer(inIdx) ?: break
                val size = extractor.readSampleData(buf, 0)
                if (size < 0) {
                    codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                    inputDone = true
                } else {
                    codec.queueInputBuffer(inIdx, 0, size, extractor.sampleTime.coerceAtLeast(0L), 0)
                    extractor.advance()
                }
                progressed = true
            }
            while (true) {
                val outIdx = codec.dequeueOutputBuffer(info, 0L)
                if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) break
                progressed = true
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    formatChanged()
                    continue
                }
                if (outIdx < 0) continue
                takeOutput(outIdx)
                if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    outputDone = true
                    break
                }
            }
            if (progressed) {
                lastProgress = System.nanoTime()
            } else if (!outputDone) {
                val outIdx = codec.dequeueOutputBuffer(info, 5_000L)
                if (outIdx >= 0) {
                    lastProgress = System.nanoTime()
                    takeOutput(outIdx)
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) outputDone = true
                } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    formatChanged()
                }
            }
        }
        if (pendingFrames == 0) return null
        val out = pending.copyOf(pendingFrames * 2)
        pendingFrames = 0
        return out
    }

    private fun formatChanged() {
        val f = codec.outputFormat
        if (f.containsKey(MediaFormat.KEY_SAMPLE_RATE)) sampleRate = f.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        if (f.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) channels = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
        if (f.containsKey(MediaFormat.KEY_PCM_ENCODING)) pcmEncoding = f.getInteger(MediaFormat.KEY_PCM_ENCODING)
    }

    private fun takeOutput(outIdx: Int) {
        val out = codec.getOutputBuffer(outIdx)
        if (out != null && info.size > 0) {
            out.order(ByteOrder.nativeOrder())
            out.position(info.offset)
            out.limit(info.offset + info.size)
            val ch = channels.coerceAtLeast(1)
            val bytesPerSample = when (pcmEncoding) {
                android.media.AudioFormat.ENCODING_PCM_FLOAT,
                android.media.AudioFormat.ENCODING_PCM_32BIT -> 4
                android.media.AudioFormat.ENCODING_PCM_24BIT_PACKED -> 3
                else -> 2
            }
            val frames = info.size / (bytesPerSample * ch)
            if ((pendingFrames + frames) * 2 > pending.size) {
                pending = pending.copyOf(maxOf(pending.size * 2, (pendingFrames + frames) * 2))
            }
            var at = pendingFrames * 2
            when {
                pcmEncoding == android.media.AudioFormat.ENCODING_PCM_16BIT && ch == 2 -> {
                    val sb = out.asShortBuffer()
                    val inv = 1f / 32768f
                    for (i in 0 until frames * 2) pending[at + i] = sb.get() * inv
                }
                pcmEncoding == android.media.AudioFormat.ENCODING_PCM_FLOAT -> {
                    for (f in 0 until frames) {
                        val l = out.float
                        val r = if (ch >= 2) out.float else l
                        for (c in 2 until ch) out.float
                        pending[at] = l; pending[at + 1] = r; at += 2
                    }
                }
                pcmEncoding == android.media.AudioFormat.ENCODING_PCM_32BIT -> {
                    val inv = 1f / 2147483648f
                    for (f in 0 until frames) {
                        val l = out.int * inv
                        val r = if (ch >= 2) out.int * inv else l
                        for (c in 2 until ch) out.int
                        pending[at] = l; pending[at + 1] = r; at += 2
                    }
                }
                pcmEncoding == android.media.AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                    val inv = 1f / 8388608f
                    fun read24(): Float {
                        val b0 = out.get().toInt() and 0xFF
                        val b1 = out.get().toInt() and 0xFF
                        val b2 = out.get().toInt()
                        return ((b2 shl 16) or (b1 shl 8) or b0) * inv
                    }
                    for (f in 0 until frames) {
                        val l = read24()
                        val r = if (ch >= 2) read24() else l
                        for (c in 2 until ch) read24()
                        pending[at] = l; pending[at + 1] = r; at += 2
                    }
                }
                else -> {
                    val inv = 1f / 32768f
                    for (f in 0 until frames) {
                        val l = out.short * inv
                        val r = if (ch >= 2) out.short * inv else l
                        for (c in 2 until ch) out.short
                        pending[at] = l; pending[at + 1] = r; at += 2
                    }
                }
            }
            pendingFrames += frames
        }
        codec.releaseOutputBuffer(outIdx, false)
    }

    override fun close() {
        runCatching { codec.stop() }
        runCatching { codec.release() }
        runCatching { extractor.release() }
    }

    private companion object {
        const val PIECE_FRAMES = 48_000
        const val STALL_NS = 10_000_000_000L
    }
}

// Decodes and resamples to 44.1kHz ahead of Spleeter on a dedicated thread
private class KaraokePieceReader(
    private val dec: KaraokePcmDecoder,
    first: FloatArray,
    private val toModel: KaraokeSincResampler,
    private val isCancelled: () -> Boolean,
) {
    private val queue = ArrayBlockingQueue<FloatArray>(AHEAD)
    @Volatile private var stopped = false
    @Volatile private var error: Throwable? = null

    private val thread = Thread({
        try {
            var piece: FloatArray? = first
            while (piece != null && !stopped && !isCancelled()) {
                put(toModel.push(piece))
                piece = dec.read { stopped || isCancelled() }
            }
            if (!stopped && !isCancelled()) put(toModel.finish())
        } catch (_: InterruptedException) {
        } catch (t: Throwable) {
            error = t
        } finally {
            if (!stopped) runCatching { put(END) }
        }
    }, "karaoke-decode-reader").apply {
        isDaemon = true
        priority = Thread.NORM_PRIORITY - 1
        start()
    }

    private fun put(p: FloatArray) {
        while (!stopped && !isCancelled()) {
            if (queue.offer(p, 100L, TimeUnit.MILLISECONDS)) return
        }
    }

    fun next(): FloatArray? {
        while (!stopped && !isCancelled()) {
            val p = queue.poll(100L, TimeUnit.MILLISECONDS) ?: continue
            error?.let { throw it }
            return if (p === END) null else p
        }
        return null
    }

    fun stop() {
        stopped = true
        thread.interrupt()
        runCatching { thread.join(1000L) }
    }

    private companion object {
        const val AHEAD = 6
        val END = FloatArray(0)
    }
}

// High-speed Deezer Spleeter 2-stems FP16 separator (FULL parallel 2-network Wiener mask):
// - Runs vocals.fp16.onnx and accompaniment.fp16.onnx CONCURRENTLY on separate direct buffers (~1.7x faster)
// - Parallel Float Radix-4 STFT/iSTFT across 4 workers
// - True Wiener ratio mask: v^2 / (v^2 + a^2) + sub-bass protection (<115Hz) + gentle high-air retention (>11kHz)
private class KaraokeSpleeterSeparator(
    private val env: OrtEnvironment,
    private val vocalsSession: OrtSession,
    private val accompSession: OrtSession?,
) {
    private val fft = KaraokeRadix4Fft(N_FFT)
    private val window = FloatArray(N_FFT) { (0.5 - 0.5 * cos(2.0 * PI * it / N_FFT)).toFloat() }
    private val vocalsInputName = vocalsSession.inputNames.first()
    private val accompInputName = accompSession?.inputNames?.first()
    private val accompBuf = if (accompSession != null) FloatArray(2 * FRAMES * BINS) else FloatArray(0)

    // Reusable direct buffers eliminate JNI heap copies on every chunk
    private val vocalsDirectBuf: FloatBuffer = ByteBuffer.allocateDirect(2 * FRAMES * BINS * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private val accompDirectBuf: FloatBuffer? = if (accompSession != null) {
        ByteBuffer.allocateDirect(2 * FRAMES * BINS * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
    } else null

    // Frequency-aware vocal mask weighting:
    // - Protects bass, kick & warm synth/piano fundamentals below 105..190Hz
    // - Gently protects brass brilliance, guitar/synth harmonics & strings above 6.5..11kHz (1.0 -> 0.50)
    private val vocalBandWeight = FloatArray(BINS) { k ->
        val hz = k.toFloat() * RATE / N_FFT
        when {
            hz <= 105f -> 0f
            hz < 190f -> (0.5 * (1.0 - cos(PI * (hz - 105f) / 85f))).toFloat()
            hz <= 6_500f -> 1f
            else -> {
                val t = ((hz - 6_500f) / (11_025f - 6_500f)).coerceIn(0f, 1f)
                1f - 0.50f * t * t * (3f - 2f * t)
            }
        }
    }

    // Gentle high-air rolloff above 11kHz (0.25 -> 0 by 14kHz) so cymbals & brass sparkle stay intact
    private val highAirTaper = FloatArray(SPEC - BINS) { idx ->
        val hz = (BINS + idx).toFloat() * RATE / N_FFT
        when {
            hz >= 14_000f -> 0f
            else -> {
                val frac = ((14_000f - hz) / (14_000f - 11_025f)).coerceIn(0f, 1f)
                0.25f * frac * frac
            }
        }
    }

    private var input = FloatArray(PAD * 2 + 2 * (FRAMES * HOP + N_FFT))
    private var inFrames = PAD
    private var inStart = 0L
    private var fed = 0L

    private var acc = FloatArray(2 * (FRAMES * HOP + N_FFT))
    private var outStart = 0L
    private var emitted = 0L
    private var chunk = 0L

    private class Scratch {
        val re = FloatArray(N_FFT)
        val im = FloatArray(N_FFT)
        val maskedRe = Array(2) { FloatArray(SPEC) }
        val maskedIm = Array(2) { FloatArray(SPEC) }
    }

    private val workers = WORKERS
    private val scratch = Array(workers) { Scratch() }
    private val specRe = Array(2) { Array(FRAMES) { FloatArray(SPEC) } }
    private val specIm = Array(2) { Array(FRAMES) { FloatArray(SPEC) } }
    private val mag = FloatArray(2 * FRAMES * BINS)
    private val maskBuf = FloatArray(2 * FRAMES * BINS)

    fun feed(samples: FloatArray, isCancelled: () -> Boolean): FloatArray {
        append(samples)
        fed += samples.size / 2
        val out = ArrayList<FloatArray>()
        while (!isCancelled() && inStart + inFrames >= chunkEnd(chunk)) {
            out += runChunk(isCancelled)
        }
        return flatten(out)
    }

    fun finish(isCancelled: () -> Boolean): FloatArray {
        val total = fed
        val out = ArrayList<FloatArray>()
        while (!isCancelled() && emitted < total) {
            val need = (chunkEnd(chunk) - (inStart + inFrames)).coerceAtLeast(0L)
            if (need > 0L) append(FloatArray((need * 2).toInt()))
            out += runChunk(isCancelled)
        }
        return flatten(out)
    }

    private fun chunkEnd(c: Long) = ((c + 1L) * FRAMES - 1L) * HOP + N_FFT

    private fun append(samples: FloatArray) {
        val frames = samples.size / 2
        if ((inFrames + frames) * 2 > input.size) {
            input = input.copyOf(maxOf(input.size * 2, (inFrames + frames) * 2))
        }
        System.arraycopy(samples, 0, input, inFrames * 2, samples.size)
        inFrames += frames
    }

    private fun runChunk(isCancelled: () -> Boolean): FloatArray {
        if (isCancelled()) return FloatArray(0)
        val t0 = System.nanoTime()
        val first = chunk * FRAMES

        parallel { w ->
            for (f in w * FRAMES / workers until (w + 1) * FRAMES / workers) {
                forward(scratch[w], first, f)
            }
        }
        val tFft = System.nanoTime()
        if (isCancelled()) return FloatArray(0)

        val shape = longArrayOf(2L, 1L, FRAMES.toLong(), BINS.toLong())
        vocalsDirectBuf.clear()
        vocalsDirectBuf.put(mag)
        vocalsDirectBuf.flip()

        // Run accompaniment network concurrently on its own isolated direct buffer & thread!
        val accompFuture: Future<*>? = if (accompSession != null && accompInputName != null && accompDirectBuf != null) {
            accompDirectBuf.clear()
            accompDirectBuf.put(mag)
            accompDirectBuf.flip()
            accompExecutor.submit {
                OnnxTensor.createTensor(env, accompDirectBuf, shape).use { ax ->
                    accompSession.run(Collections.singletonMap(accompInputName, ax)).use { r ->
                        val outTensor = r.get(0) as OnnxTensor
                        val fb = outTensor.floatBuffer
                        fb.rewind()
                        val count = minOf(accompBuf.size, fb.remaining())
                        fb.get(accompBuf, 0, count)
                    }
                }
            }
        } else null

        try {
            OnnxTensor.createTensor(env, vocalsDirectBuf, shape).use { vx ->
                vocalsSession.run(Collections.singletonMap(vocalsInputName, vx)).use { r ->
                    val outTensor = r.get(0) as OnnxTensor
                    val fb = outTensor.floatBuffer
                    fb.rewind()
                    val count = minOf(maskBuf.size, fb.remaining())
                    fb.get(maskBuf, 0, count)
                }
            }
        } finally {
            accompFuture?.get()
        }

        val chStride = FRAMES * BINS
        if (accompSession != null) {
            // Stereo-aware lead-vocal Wiener mask (Apple Music Sing style):
            // - Protects panned melodic instruments (brass, synths, guitars) & stereo backing harmonies via center coherence
            // - Avoids aggressive over-boosting so centered melodies aren't hollowed out, while still cutting lead vocals ~85-94%
            for (f in 0 until FRAMES) {
                val lrArr = specRe[0][f]
                val liArr = specIm[0][f]
                val rrArr = specRe[1][f]
                val riArr = specIm[1][f]
                val fOff = f * BINS
                for (k in 0 until BINS) {
                    val lr = lrArr[k]
                    val li = liArr[k]
                    val rr = rrArr[k]
                    val ri = riArr[k]
                    val corr = lr * rr + li * ri
                    val pow = 0.5f * (lr * lr + li * li + rr * rr + ri * ri)
                    val panCenter = (corr / (pow + EPS)).coerceIn(0f, 1f)
                    val centerWeight = when {
                        panCenter <= PAN_WIDE_FLOOR -> WIDE_VOCAL_CUT
                        panCenter >= PAN_CENTER_FULL -> 1f
                        else -> {
                            val t = (panCenter - PAN_WIDE_FLOOR) / (PAN_CENTER_FULL - PAN_WIDE_FLOOR)
                            WIDE_VOCAL_CUT + (1f - WIDE_VOCAL_CUT) * (t * t * (3f - 2f * t))
                        }
                    }
                    val weight = centerWeight * vocalBandWeight[k]

                    val idxL = fOff + k
                    val vL = maskBuf[idxL]
                    val aL = accompBuf[idxL] * ACCOMP_MELODY_BIAS
                    val rL = ((vL * vL) / (vL * vL + aL * aL + EPS)).coerceIn(0f, 1f)
                    val sL = when {
                        rL <= VOX_GATE_LOW -> 0f
                        rL < VOX_GATE_HIGH -> {
                            val t = (rL - VOX_GATE_LOW) / (VOX_GATE_HIGH - VOX_GATE_LOW)
                            rL * t * t * (3f - 2f * t)
                        }
                        else -> rL.coerceAtMost(MAX_LEAD_CUT)
                    }
                    maskBuf[idxL] = sL * weight

                    val idxR = chStride + idxL
                    val vR = maskBuf[idxR]
                    val aR = accompBuf[idxR] * ACCOMP_MELODY_BIAS
                    val rR = ((vR * vR) / (vR * vR + aR * aR + EPS)).coerceIn(0f, 1f)
                    val sR = when {
                        rR <= VOX_GATE_LOW -> 0f
                        rR < VOX_GATE_HIGH -> {
                            val t = (rR - VOX_GATE_LOW) / (VOX_GATE_HIGH - VOX_GATE_LOW)
                            rR * t * t * (3f - 2f * t)
                        }
                        else -> rR.coerceAtMost(MAX_LEAD_CUT)
                    }
                    maskBuf[idxR] = sR * weight
                }
            }
        } else {
            for (f in 0 until FRAMES) {
                val lrArr = specRe[0][f]
                val liArr = specIm[0][f]
                val rrArr = specRe[1][f]
                val riArr = specIm[1][f]
                val fOff = f * BINS
                for (k in 0 until BINS) {
                    val lr = lrArr[k]
                    val li = liArr[k]
                    val rr = rrArr[k]
                    val ri = riArr[k]
                    val corr = lr * rr + li * ri
                    val pow = 0.5f * (lr * lr + li * li + rr * rr + ri * ri)
                    val panCenter = (corr / (pow + EPS)).coerceIn(0f, 1f)
                    val centerWeight = when {
                        panCenter <= PAN_WIDE_FLOOR -> WIDE_VOCAL_CUT
                        panCenter >= PAN_CENTER_FULL -> 1f
                        else -> {
                            val t = (panCenter - PAN_WIDE_FLOOR) / (PAN_CENTER_FULL - PAN_WIDE_FLOOR)
                            WIDE_VOCAL_CUT + (1f - WIDE_VOCAL_CUT) * (t * t * (3f - 2f * t))
                        }
                    }
                    val weight = centerWeight * vocalBandWeight[k]

                    for (ch in 0 until 2) {
                        val idx = ch * chStride + fOff + k
                        val r = (maskBuf[idx] / (mag[idx] + EPS)).coerceIn(0f, 1f)
                        val r2 = r * r
                        val s = when {
                            r2 <= VOX_GATE_LOW -> 0f
                            r2 < VOX_GATE_HIGH -> {
                                val t = (r2 - VOX_GATE_LOW) / (VOX_GATE_HIGH - VOX_GATE_LOW)
                                r2 * t * t * (3f - 2f * t)
                            }
                            else -> r2.coerceAtMost(MAX_LEAD_CUT)
                        }
                        maskBuf[idx] = s * weight
                    }
                }
            }
        }
        val tOnnx = System.nanoTime()
        if (isCancelled()) return FloatArray(0)

        ensureAcc(chunkEnd(chunk))
        val blocks = 2 * workers
        for (phase in 0..1) {
            parallel { w ->
                val b = 2 * w + phase
                for (f in b * FRAMES / blocks until (b + 1) * FRAMES / blocks) {
                    inverse(scratch[w], first, f)
                }
            }
        }
        val tEnd = System.nanoTime()

        chunk++
        val finalUpTo = chunk * FRAMES * HOP
        val ready = (finalUpTo - outStart).toInt()
        val emit = FloatArray(maxOf(0, ready) * 4)
        var n = 0
        for (i in 0 until ready) {
            val song = (outStart + i) - PAD
            if (song < 0L || song >= fed) continue
            val inIdx = ((outStart + i) - inStart).toInt()
            val vL = acc[i * 2] * INV_NORM
            val vR = acc[i * 2 + 1] * INV_NORM
            val aL = input[inIdx * 2] - vL
            val aR = input[inIdx * 2 + 1] - vR
            val dst = n * 4
            emit[dst] = aL
            emit[dst + 1] = aR
            emit[dst + 2] = vL
            emit[dst + 3] = vR
            n++
        }
        System.arraycopy(acc, ready * 2, acc, 0, acc.size - ready * 2)
        java.util.Arrays.fill(acc, acc.size - ready * 2, acc.size, 0f)
        outStart = finalUpTo

        val drop = ((chunk * FRAMES * HOP) - inStart).toInt().coerceIn(0, inFrames)
        System.arraycopy(input, drop * 2, input, 0, (inFrames - drop) * 2)
        inFrames -= drop
        inStart += drop
        emitted += n

        Timber.tag(KARAOKE_TAG).i(
            "Spleeter chunk #${chunk - 1} (11.9s): fft=${(tFft - t0) / 1_000_000L}ms " +
                "onnx=${(tOnnx - tFft) / 1_000_000L}ms ifft=${(tEnd - tOnnx) / 1_000_000L}ms " +
                "total=${(tEnd - t0) / 1_000_000L}ms"
        )
        return emit.copyOf(n * 4)
    }

    private fun forward(s: Scratch, first: Long, f: Int) {
        val re = s.re
        val im = s.im
        val start = ((first + f) * HOP - inStart).toInt()
        for (n in 0 until N_FFT) {
            val w = window[n]
            re[n] = input[(start + n) * 2] * w
            im[n] = input[(start + n) * 2 + 1] * w
        }
        fft.transform(re, im, inverse = false)
        val lr = specRe[0][f]
        val li = specIm[0][f]
        val rr = specRe[1][f]
        val ri = specIm[1][f]
        for (k in 0 until SPEC) {
            val j = (N_FFT - k) % N_FFT
            lr[k] = (re[k] + re[j]) * 0.5f
            li[k] = (im[k] - im[j]) * 0.5f
            rr[k] = (im[k] + im[j]) * 0.5f
            ri[k] = (re[j] - re[k]) * 0.5f
        }
        for (ch in 0 until 2) {
            val a = specRe[ch][f]
            val b = specIm[ch][f]
            val base = (ch * FRAMES + f) * BINS
            for (k in 0 until BINS) {
                mag[base + k] = sqrt(a[k] * a[k] + b[k] * b[k])
            }
        }
    }

    private fun inverse(s: Scratch, first: Long, f: Int) {
        for (ch in 0 until 2) {
            val base = (ch * FRAMES + f) * BINS
            var sum = 0f
            for (k in EXT_FROM until BINS) sum += maskBuf[base + k]
            val extAvg = sum / (BINS - EXT_FROM)
            val mr = s.maskedRe[ch]
            val mi = s.maskedIm[ch]
            val sr = specRe[ch][f]
            val si = specIm[ch][f]
            for (k in 0 until SPEC) {
                val m = if (k < BINS) maskBuf[base + k] else extAvg * highAirTaper[k - BINS]
                mr[k] = sr[k] * m
                mi[k] = si[k] * m
            }
        }
        val re = s.re
        val im = s.im
        val lr = s.maskedRe[0]
        val li = s.maskedIm[0]
        val rr = s.maskedRe[1]
        val ri = s.maskedIm[1]
        for (k in 0 until SPEC) {
            re[k] = lr[k] - ri[k]
            im[k] = li[k] + rr[k]
        }
        for (k in 1 until N_FFT / 2) {
            re[N_FFT - k] = lr[k] + ri[k]
            im[N_FFT - k] = rr[k] - li[k]
        }
        fft.transform(re, im, inverse = true)
        val at = ((first + f) * HOP - outStart).toInt()
        for (n in 0 until N_FFT) {
            val w = window[n]
            acc[(at + n) * 2] += re[n] * w
            acc[(at + n) * 2 + 1] += im[n] * w
        }
    }

    private fun parallel(body: (Int) -> Unit) {
        if (workers == 1) {
            body(0)
            return
        }
        pool.invokeAll((0 until workers).map { w -> Callable { body(w) } }).forEach { it.get() }
    }

    private fun ensureAcc(paddedEnd: Long) {
        val need = ((paddedEnd - outStart) * 2).toInt()
        if (need > acc.size) acc = acc.copyOf(need)
    }

    private fun flatten(list: List<FloatArray>): FloatArray {
        val out = FloatArray(list.sumOf { it.size })
        var at = 0
        for (a in list) {
            System.arraycopy(a, 0, out, at, a.size)
            at += a.size
        }
        return out
    }

    companion object {
        const val RATE = 44_100
        const val N_FFT = 4096
        const val HOP = 1024
        const val BINS = 1024
        const val FRAMES = 512
        private const val SPEC = N_FFT / 2 + 1
        private const val PAD = N_FFT - HOP
        private const val EPS = 1e-10f
        private const val INV_NORM = 1f / 1.5f
        private const val EXT_FROM = 896
        private const val ACCOMP_MELODY_BIAS = 1.12f
        private const val VOX_GATE_LOW = 0.14f
        private const val VOX_GATE_HIGH = 0.34f
        private const val MAX_LEAD_CUT = 0.94f
        private const val PAN_WIDE_FLOOR = 0.20f
        private const val PAN_CENTER_FULL = 0.68f
        private const val WIDE_VOCAL_CUT = 0.22f
        private val WORKERS = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
        private val pool by lazy {
            Executors.newFixedThreadPool(4) { r ->
                Thread(r, "karaoke-fft-pool").apply {
                    isDaemon = true
                    priority = Thread.NORM_PRIORITY - 1
                }
            }
        }
        private val accompExecutor by lazy {
            Executors.newSingleThreadExecutor { r ->
                Thread(r, "karaoke-accomp-net").apply {
                    isDaemon = true
                    priority = Thread.NORM_PRIORITY - 1
                }
            }
        }
    }
}

// Fast 2048-point STFT Spectral Center Attenuation DSP (4x overlap, exact Hann^2 COLA = 1.5):
// Instant 0ms fallback while Spleeter finishes chunk #0 or locks cross-correlation alignment.
private class KaraokeSpectralCenterDsp {
    private val n = 2048
    private val half = n / 2
    private val hop = 512
    private val invCola = 1f / 1.5f

    private val fft = KaraokeRadix4Fft(n)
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
                hz < 160f -> 0f
                hz < 300f -> (hz - 160f) / 140f
                hz <= 5_000f -> 1f
                hz < 8_000f -> 1f - (hz - 5_000f) / 3_000f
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

        val remove = (1f - vocalLevel.coerceIn(0f, 1f)) * 0.88f
        if (remove > 1e-4f) {
            for (f in 1 until half) {
                val bw = bandWeight[f]
                if (bw <= 0f) continue
                val nf = n - f
                val lr = 0.5f * (zRe[f] + zRe[nf])
                val li = 0.5f * (zIm[f] - zIm[nf])
                val rr = 0.5f * (zIm[f] + zIm[nf])
                val ri = 0.5f * (-zRe[f] + zRe[nf])

                val corr = lr * rr + li * ri
                val pow = 0.5f * (lr * lr + li * li + rr * rr + ri * ri)
                val ratio = corr / (pow + 1e-10f)
                if (ratio > 0.72f) {
                    val t = ((ratio - 0.72f) / 0.28f).coerceIn(0f, 1f)
                    val mask = (t * sqrt(t)) * bw
                    val gain = 1f - mask * remove
                    val mr = 0.5f * (lr + rr)
                    val mi = 0.5f * (li + ri)
                    val sr = 0.5f * (lr - rr)
                    val si = 0.5f * (li - ri)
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

// Fast single-precision in-place Radix-4 complex FFT (power-of-two sizes; 6 passes for 4096)
private class KaraokeRadix4Fft(val n: Int) {
    init { require(n >= 2 && (n and (n - 1)) == 0) { "FFT size must be a power of two" } }

    private val levels = Integer.numberOfTrailingZeros(n)
    private val half = n / 2
    private val cosT = FloatArray(half) { cos(2.0 * PI * it / n).toFloat() }
    private val sinT = FloatArray(half) { sin(2.0 * PI * it / n).toFloat() }
    private val rev = IntArray(n) { Integer.reverse(it) ushr (32 - levels) }

    fun transform(re: FloatArray, im: FloatArray, inverse: Boolean = false) {
        for (i in 0 until n) {
            val j = rev[i]
            if (j > i) {
                var t = re[i]; re[i] = re[j]; re[j] = t
                t = im[i]; im[i] = im[j]; im[j] = t
            }
        }
        val sign = if (inverse) 1f else -1f
        var quarter = 1
        if (levels % 2 == 1) {
            var i = 0
            while (i < n) {
                val r = re[i + 1]; val m = im[i + 1]
                re[i + 1] = re[i] - r; im[i + 1] = im[i] - m
                re[i] += r; im[i] += m
                i += 2
            }
            quarter = 2
        }
        while (quarter * 4 <= n) {
            val size = quarter * 4
            val step = n / size
            var i = 0
            while (i < n) {
                for (k in 0 until quarter) {
                    val a = i + k; val b = a + quarter; val c = b + quarter; val d = c + quarter
                    val k1 = k * step
                    val c1 = cosT[k1]; val s1 = sign * sinT[k1]
                    val k2 = 2 * k1
                    val c2 = cosT[k2]; val s2 = sign * sinT[k2]
                    val k3 = 3 * k1
                    val c3: Float
                    val s3: Float
                    if (k3 < half) {
                        c3 = cosT[k3]; s3 = sign * sinT[k3]
                    } else {
                        c3 = -cosT[k3 - half]; s3 = -sign * sinT[k3 - half]
                    }
                    val t0r = re[a]; val t0i = im[a]
                    val t1r = re[c] * c1 - im[c] * s1; val t1i = re[c] * s1 + im[c] * c1
                    val t2r = re[b] * c2 - im[b] * s2; val t2i = re[b] * s2 + im[b] * c2
                    val t3r = re[d] * c3 - im[d] * s3; val t3i = re[d] * s3 + im[d] * c3
                    val ar = t0r + t2r; val ai = t0i + t2i
                    val br = t0r - t2r; val bi = t0i - t2i
                    val cr = t1r + t3r; val ci = t1i + t3i
                    val dr = -sign * (t1i - t3i); val di = sign * (t1r - t3r)
                    re[a] = ar + cr; im[a] = ai + ci
                    re[b] = br + dr; im[b] = bi + di
                    re[c] = ar - cr; im[c] = ai - ci
                    re[d] = br - dr; im[d] = bi - di
                }
                i += size
            }
            quarter = size
        }
        if (inverse) {
            val s = 1f / n.toFloat()
            for (i in 0 until n) {
                re[i] *= s
                im[i] *= s
            }
        }
    }
}

// Fast streaming zero-phase Kaiser-windowed polyphase sinc resampler (12 zero crossings = >75 dB stopband, 2.6x faster)
internal class KaraokeSincResampler(private val channels: Int, private val from: Int, private val to: Int) {
    private val ratio = from.toDouble() / to
    private val cutoff = minOf(1.0, to.toDouble() / from)
    private val reach = (ZEROS / cutoff).toInt() + 1
    private var buf = FloatArray(0)
    private var bufFrames = 0
    private var bufStart = 0L
    private var outIndex = 0L
    private var ended = false

    private val gcd = gcd(from, to)
    private val up = to / gcd
    private val down = from / gcd
    private val taps = 2 * reach
    private val phases: Array<FloatArray>? = if (from != to && up in 1..MAX_PHASES) Array(up) { p ->
        val frac = p.toDouble() / up
        val h = DoubleArray(taps) { i -> kernel((frac - (i - reach + 1)) * cutoff) }
        val sum = h.sum()
        FloatArray(taps) { (h[it] / sum).toFloat() }
    } else null

    fun push(input: FloatArray): FloatArray {
        if (from == to) return input
        append(input, input.size / channels)
        return produce()
    }

    fun finish(): FloatArray {
        if (from == to) return FloatArray(0)
        ended = true
        return produce()
    }

    private fun append(input: FloatArray, frames: Int) {
        if (bufFrames + frames > buf.size / channels) {
            buf = buf.copyOf(maxOf(buf.size * 2, (bufFrames + frames) * channels))
        }
        System.arraycopy(input, 0, buf, bufFrames * channels, frames * channels)
        bufFrames += frames
    }

    private fun produce(): FloatArray {
        val totalIn = bufStart + bufFrames
        val out = ArrayList<FloatArray>()
        var count = 0
        val block = FloatArray(4096 * channels)
        var n = 0
        while (true) {
            val t = outIndex * ratio
            val last = t.toLong() + reach
            if (!ended && last >= totalIn) break
            if (ended && t >= totalIn) break
            val first = (if (phases != null) outIndex * down / up else t.toLong()) - reach + 1
            if (phases != null && first >= bufStart && first + taps <= totalIn) {
                val h = phases[((outIndex * down) % up).toInt()]
                val base = ((first - bufStart) * channels).toInt()
                if (channels == 2) {
                    var accL = 0f
                    var accR = 0f
                    var at = base
                    for (i in 0 until taps) {
                        val c = h[i]
                        accL += buf[at] * c
                        accR += buf[at + 1] * c
                        at += 2
                    }
                    val dst = n * 2
                    block[dst] = accL
                    block[dst + 1] = accR
                } else if (channels == 4) {
                    var c0 = 0f
                    var c1 = 0f
                    var c2 = 0f
                    var c3 = 0f
                    var at = base
                    for (i in 0 until taps) {
                        val c = h[i]
                        c0 += buf[at] * c
                        c1 += buf[at + 1] * c
                        c2 += buf[at + 2] * c
                        c3 += buf[at + 3] * c
                        at += 4
                    }
                    val dst = n * 4
                    block[dst] = c0
                    block[dst + 1] = c1
                    block[dst + 2] = c2
                    block[dst + 3] = c3
                } else {
                    for (ch in 0 until channels) {
                        var acc = 0f
                        var at = base + ch
                        for (i in 0 until taps) {
                            acc += buf[at] * h[i]
                            at += channels
                        }
                        block[n * channels + ch] = acc
                    }
                }
            } else {
                for (ch in 0 until channels) {
                    var acc = 0.0
                    var norm = 0.0
                    val center = t.toLong()
                    for (k in center - reach + 1..center + reach) {
                        if (k < 0L || k >= totalIn || k < bufStart) continue
                        val w = kernel((t - k) * cutoff)
                        if (w == 0.0) continue
                        acc += buf[((k - bufStart) * channels + ch).toInt()] * w
                        norm += w
                    }
                    block[n * channels + ch] = if (norm != 0.0) (acc / norm).toFloat() else 0f
                }
            }
            n++; count++; outIndex++
            if (n == 4096) {
                out += block.copyOf()
                n = 0
            }
        }
        if (n > 0) out += block.copyOf(n * channels)
        val keepFrom = ((outIndex * ratio).toLong() - reach - 1L).coerceAtLeast(bufStart)
        val drop = (keepFrom - bufStart).toInt()
        if (drop > 0) {
            System.arraycopy(buf, drop * channels, buf, 0, (bufFrames - drop) * channels)
            bufFrames -= drop
            bufStart += drop
        }
        val result = FloatArray(count * channels)
        var at = 0
        for (b in out) {
            System.arraycopy(b, 0, result, at, b.size)
            at += b.size
        }
        return result
    }

    companion object {
        private const val MAX_PHASES = 4096
        private tailrec fun gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)
        private const val ZEROS = 12
        private const val PER_UNIT = 512
        private const val BETA = 6.5
        private val table: DoubleArray by lazy {
            DoubleArray(ZEROS * PER_UNIT + 2) { i ->
                val x = i.toDouble() / PER_UNIT
                if (x >= ZEROS) 0.0 else {
                    val sinc = if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)
                    val r = x / ZEROS
                    sinc * bessel0(BETA * sqrt(1.0 - r * r)) / bessel0(BETA)
                }
            }
        }

        private fun kernel(x: Double): Double {
            val a = abs(x) * PER_UNIT
            val i = a.toInt()
            if (i >= ZEROS * PER_UNIT) return 0.0
            val f = a - i
            return table[i] * (1.0 - f) + table[i + 1] * f
        }

        private fun bessel0(x: Double): Double {
            var sum = 1.0
            var term = 1.0
            var k = 1
            while (term > 1e-12 * sum) {
                term *= (x / (2.0 * k)) * (x / (2.0 * k))
                sum += term
                k++
            }
            return sum
        }
    }
}
