package com.mochyy.mochymusic.playback.audio

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.Process
import androidx.core.content.ContextCompat
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ProcessLifecycleOwner
import androidx.media3.common.Player
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import timber.log.Timber
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.zip.GZIPInputStream
import java.util.zip.GZIPOutputStream
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.log2
import kotlin.math.round

private const val SCORE_TAG = "KaraokeScoring"

val KaraokeScoreEnabledKey = booleanPreferencesKey("karaoke_score_enabled")

/**
 * YIN pitch detector (de Cheveigné & Kawahara, 2002) at 16 kHz mono.
 * One pitch estimate every 20 ms (HOP = 320), window 512 + 229 samples (~46 ms), 70..1000 Hz,
 * parabolic interpolation, zero allocations per frame.
 */
class KaraokePitch(
    private val threshold: Float = SINGER_THRESHOLD,
    private val gateDb: Float = SINGER_GATE_DB,
) {
    companion object {
        const val RATE = 16_000
        const val HOP = 320
        const val WIN = 512
        const val FMIN = 70.0
        const val FMAX = 1000.0
        val TAU_MAX = ceil(RATE / FMIN).toInt()
        val TAU_MIN = floor(RATE / FMAX).toInt()
        val LEN = WIN + TAU_MAX
        const val FRAME_MS = HOP * 1000 / RATE

        const val SINGER_THRESHOLD = 0.15f
        const val SINGER_GATE_DB = -50f
        const val REFERENCE_THRESHOLD = 0.20f

        fun midi(hz: Float): Float =
            if (hz <= 0f) Float.NaN else (69.0 + 12.0 * ln(hz / 440.0) / ln(2.0)).toFloat()
    }

    private val buf = FloatArray(LEN + 8 * HOP)
    private var end = 0
    private var start = 0
    private val frame = DoubleArray(LEN)
    private val d = DoubleArray(TAU_MAX + 1)
    private val cum = DoubleArray(LEN + 1)

    var lastDb = -120f
        private set

    inline fun feed(samples: FloatArray, n: Int = samples.size, out: (Float) -> Unit) {
        for (i in 0 until n) if (push(samples[i])) out(analyse())
    }

    fun push(s: Float): Boolean {
        if (end == buf.size) {
            System.arraycopy(buf, start, buf, 0, end - start)
            end -= start
            start = 0
        }
        buf[end++] = s
        return end - start == LEN
    }

    fun reset() {
        end = 0
        start = 0
    }

    fun analyse(): Float {
        val ring = buf
        val o = start
        start += HOP
        var mean = 0.0
        for (i in 0 until LEN) mean += ring[o + i]
        mean /= LEN
        for (i in 0 until LEN) frame[i] = ring[o + i] - mean
        cum[0] = 0.0
        for (i in 0 until LEN) cum[i + 1] = cum[i] + frame[i] * frame[i]
        val e0 = cum[WIN]
        lastDb = (10.0 * log10(e0 / WIN + 1e-12)).toFloat()

        for (tau in 1..TAU_MAX) {
            var cross = 0.0
            for (j in 0 until WIN) cross += frame[j] * frame[j + tau]
            d[tau] = e0 + (cum[tau + WIN] - cum[tau]) - 2.0 * cross
        }

        d[0] = 1.0
        var running = 0.0
        for (tau in 1..TAU_MAX) {
            running += d[tau]
            d[tau] = if (running > 1e-12) d[tau] * tau / running else 1.0
        }

        var tau = -1
        var t = TAU_MIN
        while (t < TAU_MAX) {
            if (d[t] < threshold) {
                while (t + 1 < TAU_MAX && d[t + 1] < d[t]) t++
                tau = t
                break
            }
            t++
        }
        if (tau < 0) return 0f

        val s0 = d[tau - 1]
        val s1 = d[tau]
        val s2 = d[tau + 1]
        val den = s0 + s2 - 2.0 * s1
        val shift = if (abs(den) > 1e-12) 0.5 * (s0 - s2) / den else 0.0
        return if (lastDb >= gateDb) (RATE / (tau + shift)).toFloat() else 0f
    }
}

/**
 * Extracts, cleans, segments, and caches the song's reference vocal melody (MIDI per 20 ms frame)
 * from Spleeter's separated vocals cache.
 */
object KaraokeReference {
    const val VERSION = 1
    const val MIN_STEPS_PER_MINUTE = 20.0

    data class Note(val start: Int, val length: Int, val midi: Float)

    fun clean(midi: FloatArray, minRun: Int = 5, k: Int = 5): FloatArray {
        val h = k / 2
        val out = FloatArray(midi.size) { Float.NaN }
        val w = FloatArray(k)
        for (i in midi.indices) {
            if (midi[i].isNaN()) continue
            var n = 0
            for (j in maxOf(0, i - h)..minOf(midi.size - 1, i + h)) {
                if (!midi[j].isNaN()) w[n++] = midi[j]
            }
            if (n > h) {
                java.util.Arrays.sort(w, 0, n)
                out[i] = if (n % 2 == 1) w[n / 2] else (w[n / 2 - 1] + w[n / 2]) / 2f
            }
        }
        var i = 0
        while (i < out.size) {
            if (out[i].isNaN()) {
                i++
                continue
            }
            var j = i
            while (j < out.size && !out[j].isNaN()) j++
            if (j - i < minRun) {
                for (q in i until j) out[q] = Float.NaN
            }
            i = j
        }
        return out
    }

    fun gateRelative(hz: FloatArray, db: FloatArray, relDb: Float = 30f, floorDb: Float = -60f) {
        if (db.isEmpty()) return
        val sorted = db.copyOf().also { it.sort() }
        val pos = 0.95 * (sorted.size - 1)
        val lo = pos.toInt()
        val hi = minOf(lo + 1, sorted.size - 1)
        val p95 = sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo).toFloat()
        val gate = maxOf(floorDb, p95 - relDb)
        for (i in hz.indices) if (db[i] < gate) hz[i] = 0f
    }

    fun fromVocals(rate: Int, read: (FloatArray) -> Int, stop: () -> Boolean = { false }): FloatArray? {
        val block = 4096
        val stereo = FloatArray(block * 2)
        val mono = FloatArray(block)
        val down = KaraokeSincResampler(1, rate, KaraokePitch.RATE)
        val pitch = KaraokePitch(KaraokePitch.REFERENCE_THRESHOLD, gateDb = -200f)
        var hz = FloatArray(16_384)
        var db = FloatArray(16_384)
        var n = 0

        fun take(x: FloatArray) = pitch.feed(x) { f ->
            if (n == hz.size) {
                hz = hz.copyOf(n * 2)
                db = db.copyOf(n * 2)
            }
            hz[n] = f
            db[n] = pitch.lastDb
            n++
        }

        while (true) {
            if (stop()) return null
            val got = read(stereo)
            if (got <= 0) break
            for (k in 0 until got) mono[k] = (stereo[2 * k] + stereo[2 * k + 1]) * 0.5f
            take(down.push(if (got == block) mono else mono.copyOf(got)))
        }
        take(down.finish())
        val f = hz.copyOf(n)
        val d = db.copyOf(n)
        gateRelative(f, d)
        return clean(FloatArray(n) { KaraokePitch.midi(f[it]) })
    }

    fun encode(ref: FloatArray): ByteArray {
        val bytes = ByteArrayOutputStream()
        DataOutputStream(GZIPOutputStream(bytes)).use { out ->
            out.writeInt(VERSION)
            out.writeInt(ref.size)
            for (v in ref) {
                out.writeShort(
                    if (v.isNaN()) 0 else Math.round(v * 64f).coerceIn(1, Short.MAX_VALUE.toInt())
                )
            }
        }
        return bytes.toByteArray()
    }

    fun decode(bytes: ByteArray): FloatArray? = runCatching {
        DataInputStream(GZIPInputStream(ByteArrayInputStream(bytes))).use { input ->
            if (input.readInt() != VERSION) return null
            val n = input.readInt()
            if (n < 0 || n > 2_000_000) return null
            FloatArray(n) {
                val v = input.readShort().toInt()
                if (v == 0) Float.NaN else v / 64f
            }
        }
    }.getOrNull()

    fun notes(ref: FloatArray, maxDev: Float = 0.6f, minLen: Int = 5): List<Note> {
        val out = ArrayList<Note>()
        val vals = FloatArray(ref.size.coerceAtLeast(1))
        var i = 0
        while (i < ref.size) {
            if (ref[i].isNaN()) {
                i++
                continue
            }
            var j = i
            var n = 0
            var med = 0f
            while (j < ref.size && !ref[j].isNaN() && (n == 0 || abs(ref[j] - med) <= maxDev)) {
                vals[n++] = ref[j]
                med = median(vals, n)
                j++
            }
            if (j - i >= minLen) out += Note(i, j - i, med)
            i = j
        }
        return out
    }

    fun steps(notes: List<Note>, maxGap: Int = 25): List<Pair<Note, Note>> =
        notes.zipWithNext().filter { (a, b) ->
            abs(b.midi - a.midi) >= 1f && b.start - (a.start + a.length) <= maxGap
        }

    fun stepsPerMinute(ref: FloatArray, steps: List<Pair<Note, Note>> = steps(notes(ref))): Double {
        val minutes = ref.size * KaraokePitch.FRAME_MS / 60_000.0
        return if (minutes <= 0.0) 0.0 else steps.size / minutes
    }

    internal fun median(v: FloatArray, n: Int): Float {
        val w = v.copyOf(n).also { it.sort() }
        return if (n % 2 == 1) w[n / 2] else (w[n / 2 - 1] + w[n / 2]) / 2f
    }
}

/**
 * Live singing scorer (Prism Formula E):
 * - P: octave-agnostic pitch accuracy within ±140 ms tolerance (0.5 st full credit, 1.0 st zero)
 * - I: melodic interval accuracy across adjacent notes
 * - Score = 100 * P * (0.5 + 0.5 * I) once at least 5 melodic steps are heard
 */
class KaraokeScore(
    val ref: FloatArray,
    private val tolerance: Int = 7,
    private val full: Float = 0.5f,
    private val zero: Float = 1.0f,
    private val steps: List<Pair<KaraokeReference.Note, KaraokeReference.Note>> =
        KaraokeReference.steps(KaraokeReference.notes(ref)),
) {
    @Volatile var key: Float = 0f

    val sung = FloatArray(ref.size) { Float.NaN }
    private val heard = BooleanArray(ref.size)
    val credit = FloatArray(ref.size) { Float.NaN }
    private val pending = IntArray(ref.size)
    private var head = 0
    private var tail = 0
    private var last = -1
    private var sum = 0.0
    private var counted = 0

    val lastIndex: Int get() = last
    val countedFrames: Int get() = counted

    fun add(index: Int, midi: Float) {
        if (index < 0 || index >= ref.size) return
        val jump = last >= 0 && (index < last || index - last > 3)
        if (jump) settleAll()
        if (!jump && last >= 0) {
            for (g in last + 1 until index) hear(g)
        }
        hear(index)
        sung[index] = midi
        last = index
        while (head < tail && pending[head] + tolerance <= index) {
            settle(pending[head++])
        }
    }

    private fun hear(i: Int) {
        if (heard[i]) return
        heard[i] = true
        if (!ref[i].isNaN() && tail < pending.size) {
            pending[tail++] = i
        }
    }

    private fun settleAll() {
        while (head < tail) settle(pending[head++])
    }

    private fun settle(i: Int) {
        val r = ref[i] + key
        var best = 6f
        for (j in maxOf(0, i - tolerance)..minOf(ref.size - 1, i + tolerance)) {
            val s = sung[j]
            if (s.isNaN()) continue
            val dd = chroma(s - r)
            if (dd < best) best = dd
        }
        val c = if (best >= 6f) 0f else (1f - (best - full) / (zero - full)).coerceIn(0f, 1f)
        credit[i] = c
        sum += c
        counted++
    }

    fun finish(): Double {
        settleAll()
        return score()
    }

    fun pitch(): Double = if (counted == 0) Double.NaN else sum / counted

    fun shape(): Pair<Double, Int> {
        var hits = 0
        var total = 0
        for ((a, b) in steps) {
            if (!whole(a) || !whole(b)) continue
            total++
            val sa = sungOver(a) ?: continue
            val sb = sungOver(b) ?: continue
            if (chroma(sb - sa - (b.midi - a.midi)) <= 1f) hits++
        }
        return (if (total == 0) Double.NaN else hits.toDouble() / total) to total
    }

    fun score(): Double {
        val p = pitch()
        if (p.isNaN()) return p
        val (i, n) = shape()
        return if (n < MIN_STEPS || i.isNaN()) 100.0 * p else 100.0 * p * (0.5 + 0.5 * i)
    }

    private fun whole(n: KaraokeReference.Note): Boolean =
        !credit[n.start].isNaN() && !credit[n.start + n.length - 1].isNaN()

    private fun sungOver(n: KaraokeReference.Note): Float? {
        val end = minOf(ref.size, n.start + n.length + tolerance)
        val w = FloatArray(end - n.start)
        var k = 0
        for (j in n.start until end) if (!sung[j].isNaN()) w[k++] = sung[j]
        return if (k >= 2) KaraokeReference.median(w, k) else null
    }

    companion object {
        const val MIN_STEPS = 5

        fun chroma(d: Float): Float {
            var x = d % 12f
            if (x < 0f) x += 12f
            return if (x > 6f) 12f - x else x
        }

        fun grade(score: Double): Grade = when {
            score >= 80.0 -> Grade.SUPERSTAR
            score >= 60.0 -> Grade.GREAT
            score >= 40.0 -> Grade.GOOD
            else -> Grade.KEEP_GOING
        }
    }

    enum class Grade { SUPERSTAR, GREAT, GOOD, KEEP_GOING }
}

private data class KaraokePlayClock(
    val songId: String?,
    val positionMs: Long,
    val atNanos: Long,
    val playing: Boolean,
    val speed: Float = 1f,
) {
    fun at(nanos: Long): Double =
        if (playing) positionMs + speed * ((nanos - atNanos) / 1e6) else positionMs.toDouble()
}

private class AndroidKaraokeMic private constructor(
    private val rec: AudioRecord,
    private val rate: Int,
    private val aec: AcousticEchoCanceler?,
) : AutoCloseable {
    private val shorts = ShortArray(rate / 50)
    private val floats = FloatArray(rate / 50)
    private val down = if (rate == KaraokePitch.RATE) null else KaraokeSincResampler(1, rate, KaraokePitch.RATE)
    private var pending = FloatArray(0)
    private var pendingAt = 0
    private var captured = 0L
    private var pendingNanos = 0L
    private val stamp = AudioTimestamp()

    var nanosAt = 0L
        private set

    fun read(out: FloatArray): Int {
        if (pendingAt < pending.size) return drain(out)
        val n = rec.read(shorts, 0, shorts.size)
        if (n <= 0) return n
        val now = System.nanoTime()
        val first = captured
        captured += n
        pendingNanos = if (Build.VERSION.SDK_INT >= 24 &&
            rec.getTimestamp(stamp, AudioTimestamp.TIMEBASE_MONOTONIC) == AudioRecord.SUCCESS
        ) {
            stamp.nanoTime + (first - stamp.framePosition) * 1_000_000_000L / rate
        } else {
            now - n * 1_000_000_000L / rate
        }
        for (i in 0 until n) floats[i] = shorts[i] / 32768f
        val slice = if (n == floats.size) floats.copyOf() else floats.copyOf(n)
        pending = down?.push(slice) ?: slice
        pendingAt = 0
        return drain(out)
    }

    private fun drain(out: FloatArray): Int {
        nanosAt = pendingNanos + pendingAt * 1_000_000_000L / KaraokePitch.RATE
        val m = minOf(out.size, pending.size - pendingAt)
        System.arraycopy(pending, pendingAt, out, 0, m)
        pendingAt += m
        return m
    }

    override fun close() {
        runCatching { rec.stop() }
        runCatching { aec?.release() }
        runCatching { rec.release() }
    }

    companion object {
        @SuppressLint("MissingPermission")
        fun open(): AndroidKaraokeMic? {
            val voice = runCatching { AcousticEchoCanceler.isAvailable() }.getOrDefault(false)
            val source = if (voice) MediaRecorder.AudioSource.VOICE_COMMUNICATION else MediaRecorder.AudioSource.VOICE_RECOGNITION
            for (rate in intArrayOf(16_000, 48_000, 44_100)) {
                val min = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
                if (min <= 0) continue
                val rec = runCatching {
                    AudioRecord(source, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(min, rate / 5))
                }.getOrNull() ?: continue
                if (rec.state != AudioRecord.STATE_INITIALIZED) {
                    rec.release()
                    continue
                }
                val aec = if (voice) {
                    runCatching { AcousticEchoCanceler.create(rec.audioSessionId)?.apply { enabled = true } }.getOrNull()
                } else null
                try {
                    rec.startRecording()
                } catch (_: Throwable) {
                    runCatching { aec?.release() }
                    rec.release()
                    continue
                }
                if (rec.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
                    runCatching { aec?.release() }
                    rec.release()
                    continue
                }
                Timber.tag(SCORE_TAG).i(
                    "Karaoke mic opened at ${rate}Hz (${if (aec != null) "AEC on" else "no AEC"})"
                )
                return AndroidKaraokeMic(rec, rate, aec)
            }
            return null
        }
    }
}

private class KaraokeScoringSession(
    val songId: String,
    private val score: KaraokeScore,
    private val clock: () -> KaraokePlayClock,
    private val wanted: () -> Boolean,
    private val onUpdate: (score: Double, index: Int, sung: Float) -> Unit,
    private val onMicFailed: () -> Unit,
) {
    @Volatile private var stopped = false
    @Volatile var running = false
        private set
    private var thread: Thread? = null

    fun start() {
        if (thread != null) return
        running = true
        thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            run()
        }, "karaoke-score-mic").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        stopped = true
        val t = thread ?: return
        if (t !== Thread.currentThread()) runCatching { t.join(1_000L) }
    }

    private fun run() {
        val mic = runCatching { AndroidKaraokeMic.open() }.getOrNull()
        if (mic == null) {
            running = false
            onMicFailed()
            return
        }
        try {
            mic.use { listen(it) }
        } finally {
            running = false
        }
    }

    private fun listen(mic: AndroidKaraokeMic) {
        val pitch = KaraokePitch()
        val piece = FloatArray(KaraokePitch.HOP)
        var sample = 0L
        var offsetMs = Double.NaN
        var speed = 1f
        var frames = 0
        var lastIndex = -1
        var lastSung = Float.NaN

        while (!stopped && wanted()) {
            val n = mic.read(piece)
            if (n < 0) {
                onMicFailed()
                return
            }
            if (n == 0) continue
            val base = sample
            val baseNanos = mic.nanosAt
            for (k in 0 until n) {
                if (!pitch.push(piece[k])) continue
                val hz = pitch.analyse()
                val centre = base + k - (KaraokePitch.LEN - 1) + KaraokePitch.LEN / 2
                val c = clock()
                if (c.songId != songId || !c.playing) continue
                if (c.speed != speed) {
                    speed = c.speed
                    offsetMs = Double.NaN
                }
                val micMs = centre / 16.0 * speed
                val raw = c.at(baseNanos + ((centre - base) * 1_000_000_000L) / KaraokePitch.RATE)
                if (offsetMs.isNaN() || abs(raw - (micMs + offsetMs)) > SEEK_MS) {
                    offsetMs = raw - micMs
                } else {
                    offsetMs += 0.05 * (raw - (micMs + offsetMs))
                }
                val songMs = micMs + offsetMs
                val index = round((songMs * 16.0 - KaraokePitch.LEN / 2.0) / KaraokePitch.HOP).toInt()
                if (index == lastIndex) continue
                lastSung = KaraokePitch.midi(hz)
                score.add(index, lastSung)
                lastIndex = index
                if (++frames % 4 == 0) {
                    onUpdate(score.score(), index, lastSung)
                }
            }
            sample += n
        }
    }

    private companion object {
        const val SEEK_MS = 300.0
    }
}

sealed interface KaraokeScoringState {
    data object Off : KaraokeScoringState
    data object WaitingForAi : KaraokeScoringState
    data object PreparingReference : KaraokeScoringState
    data object NotScored : KaraokeScoringState
    data object VoiceOn : KaraokeScoringState
    data class NoMic(val needsPermission: Boolean) : KaraokeScoringState
    data class Scoring(
        val score: Double,
        val listening: Boolean,
        val frameIndex: Int,
        val sungMidi: Float,
    ) : KaraokeScoringState
}

data class KaraokeFinalScore(
    val songId: String,
    val title: String,
    val score: Double,
) {
    val grade: KaraokeScore.Grade get() = KaraokeScore.grade(score)
}

/**
 * Lifecycle-safe singing scorer controller for Mochy Music.
 * Immediately stops and releases the microphone whenever Karaoke is off, scoring is off,
 * vocals are turned up, playback pauses, the lyrics screen closes, or the app moves to background.
 */
object KaraokeScoringController {
    const val VOICE_OFF = 0.02f
    private const val TICK_MS = 100L
    private const val FINAL_MIN_FRAMES = 250 // 5 seconds of voiced singing
    private const val EDGE_MS = 3_000L
    private const val KEEP_REFS = 500
    private const val REF_DIR_NAME = "karaoke_refs"

    private val _state = MutableStateFlow<KaraokeScoringState>(KaraokeScoringState.Off)
    val state: StateFlow<KaraokeScoringState> = _state.asStateFlow()

    private val _finalScore = MutableStateFlow<KaraokeFinalScore?>(null)
    val finalScore: StateFlow<KaraokeFinalScore?> = _finalScore.asStateFlow()

    @Volatile var activeScore: KaraokeScore? = null
        private set

    private class Reference(val pitch: FloatArray) {
        val steps = KaraokeReference.steps(KaraokeReference.notes(pitch))
    }

    private val mainScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val refWorker = Executors.newSingleThreadExecutor { r ->
        Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            r.run()
        }, "karaoke-ref-worker").apply { isDaemon = true }
    }.asCoroutineDispatcher()

    private var loopJob: Job? = null
    private var attached = 0
    private var appContext: Context? = null
    private var playerProvider: (() -> Player?)? = null
    private var songIdProvider: (() -> String?)? = null
    private var songTitleProvider: (() -> String)? = null

    @Volatile private var scoreEnabled = false
    @Volatile private var micFailed = false
    @Volatile private var buildingId: String? = null
    @Volatile private var currentClock = KaraokePlayClock(null, 0L, 0L, false)
    @Volatile private var gateOpen = false
    @Volatile private var gateSongId: String? = null

    private var session: KaraokeScoringSession? = null
    private var scoringId: String? = null
    private var scoringTitle: String = ""
    private var scoringAtMs: Long = 0L

    private val refs = HashMap<String, Reference>()
    private val making = HashSet<String>()
    private val notScored = HashSet<String>()
    private var lookedFor: String? = null
    private var lookedAt: Long = 0L

    /** Smoothly interpolated audio position (ms) synced to the vocal reference, for 60/120fps pitch ribbon rendering. */
    fun liveSongPositionMs(): Double = currentClock.at(System.nanoTime()).coerceAtLeast(0.0)

    fun setEnabled(enabled: Boolean) {
        scoreEnabled = enabled
        if (!enabled) {
            gateOpen = false
            stopMic()
            dropScoring()
            _finalScore.value = null
            _state.value = KaraokeScoringState.Off
        } else {
            micFailed = false
        }
    }

    fun dismissFinal() {
        _finalScore.value = null
    }

    fun attach(
        context: Context,
        player: () -> Player?,
        songId: () -> String?,
        songTitle: () -> String,
    ) {
        appContext = context.applicationContext
        playerProvider = player
        songIdProvider = songId
        songTitleProvider = songTitle
        attached++
        micFailed = false
        if (loopJob?.isActive == true) return
        loopJob = mainScope.launch {
            while (isActive) {
                tick()
                delay(TICK_MS)
            }
        }
    }

    fun detach() {
        attached = (attached - 1).coerceAtLeast(0)
        if (attached > 0) return
        loopJob?.cancel()
        loopJob = null
        gateOpen = false
        stopMic()
        val cur = _state.value
        if (cur is KaraokeScoringState.Scoring) {
            _state.value = cur.copy(listening = false)
        }
    }

    fun clearCache(context: Context) {
        runCatching { refDir(context).listFiles()?.forEach { it.delete() } }
        refs.clear()
        notScored.clear()
    }

    private fun refDir(context: Context): File =
        File(context.filesDir, REF_DIR_NAME).apply { mkdirs() }

    private fun refFileFor(context: Context, songId: String): File {
        val digest = MessageDigest.getInstance("SHA-1").digest(songId.toByteArray())
        val hex = digest.joinToString("") { "%02x".format(it) }
        return File(refDir(context), "$hex.kref")
    }

    private fun isAppForeground(): Boolean =
        ProcessLifecycleOwner.get().lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)

    private fun isMicGranted(ctx: Context): Boolean =
        ContextCompat.checkSelfPermission(ctx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun tick() {
        val ctx = appContext ?: return
        val player = playerProvider?.invoke()
        val songId = songIdProvider?.invoke() ?: player?.currentMediaItem?.mediaId
        val songTitle = songTitleProvider?.invoke().orEmpty()
        val playing = player?.isPlaying == true
        val ended = player?.playbackState == Player.STATE_ENDED
        val position = player?.currentPosition ?: 0L
        val duration = player?.duration ?: 0L
        val foreground = attached > 0 && isAppForeground()

        if (scoringId != null && (songId != scoringId || ended || startedOver(scoringAtMs, position, duration))) {
            finishCurrentSong()
        }
        scoringAtMs = position

        if (!scoreEnabled || !KaraokeState.enabled || songId == null) {
            gateOpen = false
            stopMic()
            if (!scoreEnabled || !KaraokeState.enabled) dropScoring()
            _state.value = KaraokeScoringState.Off
            return
        }

        if (ended) {
            gateOpen = false
            stopMic()
            _state.value = KaraokeScoringState.Off
            return
        }

        val ref = getOrBuildReference(ctx, songId)
        val scored = ref != null && songId !in notScored
        val granted = isMicGranted(ctx)
        val voice = KaraokeState.vocalLevel
        val params = player?.playbackParameters
        currentClock = KaraokePlayClock(
            songId = songId,
            positionMs = position,
            atNanos = System.nanoTime(),
            playing = playing,
            speed = params?.speed ?: 1f,
        )

        if (!scored) {
            gateOpen = false
            stopMic()
            _state.value = when {
                songId in notScored -> KaraokeScoringState.NotScored
                buildingId == songId -> KaraokeScoringState.PreparingReference
                else -> KaraokeScoringState.WaitingForAi
            }
            return
        }

        if (scoringId != songId) {
            activeScore = KaraokeScore(ref!!.pitch, steps = ref.steps)
            scoringId = songId
            scoringTitle = songTitle
            micFailed = false
        }
        val score = activeScore!!
        score.key = params?.pitch?.takeIf { it > 0f }?.let { 12f * log2(it) } ?: 0f

        when {
            voice > VOICE_OFF -> {
                gateOpen = false
                stopMic()
                _state.value = KaraokeScoringState.VoiceOn
            }
            !granted -> {
                gateOpen = false
                stopMic()
                _state.value = KaraokeScoringState.NoMic(needsPermission = true)
            }
            micFailed -> {
                gateOpen = false
                stopMic()
                _state.value = KaraokeScoringState.NoMic(needsPermission = false)
            }
            playing && foreground -> {
                gateSongId = songId
                gateOpen = true
                startMic(songId, score)
                if (_state.value !is KaraokeScoringState.Scoring) {
                    _state.value = KaraokeScoringState.Scoring(score.score(), true, score.lastIndex, Float.NaN)
                }
            }
            else -> {
                gateOpen = false
                stopMic()
                _state.value = KaraokeScoringState.Scoring(score.score(), false, score.lastIndex, Float.NaN)
            }
        }
    }

    private fun startMic(songId: String, score: KaraokeScore) {
        if (session?.running == true && session?.songId == songId) return
        stopMic()
        session = KaraokeScoringSession(
            songId = songId,
            score = score,
            clock = { currentClock },
            wanted = {
                gateOpen &&
                    gateSongId == songId &&
                    scoreEnabled &&
                    KaraokeState.enabled &&
                    KaraokeState.vocalLevel <= VOICE_OFF &&
                    isAppForeground()
            },
            onUpdate = { s, idx, sung ->
                _state.value = KaraokeScoringState.Scoring(s, true, idx, sung)
            },
            onMicFailed = {
                micFailed = true
            },
        ).also { it.start() }
    }

    private fun stopMic() {
        val s = session ?: return
        session = null
        s.stop()
    }

    private fun dropScoring() {
        activeScore = null
        scoringId = null
    }

    private fun finishCurrentSong() {
        gateOpen = false
        stopMic()
        val s = activeScore
        val id = scoringId
        val title = scoringTitle
        dropScoring()
        if (s == null || id == null) return
        val total = s.finish()
        if (s.countedFrames >= FINAL_MIN_FRAMES && !total.isNaN()) {
            _finalScore.value = KaraokeFinalScore(id, title, total)
        }
    }

    private fun getOrBuildReference(ctx: Context, songId: String): Reference? {
        refs[songId]?.let { return it }
        if (songId in making || songId in notScored) return null
        val now = System.nanoTime()
        if (lookedFor == songId && now - lookedAt < 800_000_000L) return null
        lookedFor = songId
        lookedAt = now
        making += songId

        mainScope.launch {
            val built = withContext(refWorker) {
                runCatching {
                    val file = refFileFor(ctx, songId)
                    val pitch = file.takeIf { it.isFile }?.readBytes()?.let(KaraokeReference::decode)
                        ?: run {
                            file.delete()
                            val reader = KaraokeCacheManager.openCompletedVocals(ctx, songId) ?: return@run null
                            buildingId = songId
                            try {
                                val t0 = System.nanoTime()
                                reader.use { r ->
                                    var at = 0L
                                    val total = r.totalFrames
                                    KaraokeReference.fromVocals(
                                        rate = r.sampleRate,
                                        read = { out ->
                                            val n = minOf((out.size / 2).toLong(), total - at).toInt()
                                            if (n <= 0) 0 else {
                                                val got = r.read(at, n, out)
                                                at += got
                                                got
                                            }
                                        },
                                        stop = { !scoreEnabled || !KaraokeState.enabled },
                                    )
                                }?.also { extracted ->
                                    file.writeBytes(KaraokeReference.encode(extracted))
                                    trimRefs(ctx)
                                    Timber.tag(SCORE_TAG).i(
                                        "Vocal pitch reference built for $songId in ${(System.nanoTime() - t0) / 1_000_000L}ms (${extracted.size} frames)"
                                    )
                                }
                            } finally {
                                if (buildingId == songId) buildingId = null
                            }
                        }
                    pitch?.let(::Reference)
                }.onFailure { e ->
                    Timber.tag(SCORE_TAG).w(e, "Failed to build vocal pitch reference for $songId")
                }.getOrNull()
            }

            making -= songId
            if (built != null) {
                if (KaraokeReference.stepsPerMinute(built.pitch, built.steps) < KaraokeReference.MIN_STEPS_PER_MINUTE) {
                    notScored += songId
                }
                if (refs.size > 4) refs.clear()
                refs[songId] = built
            }
        }
        return null
    }

    private fun trimRefs(ctx: Context) {
        val files = refDir(ctx).listFiles { f -> f.name.endsWith(".kref") }
            ?.sortedByDescending { it.lastModified() } ?: return
        files.drop(KEEP_REFS).forEach { it.delete() }
    }

    private fun startedOver(beforeMs: Long, nowMs: Long, lengthMs: Long): Boolean =
        lengthMs > 2L * EDGE_MS && beforeMs >= lengthMs - EDGE_MS && nowMs <= EDGE_MS
}
