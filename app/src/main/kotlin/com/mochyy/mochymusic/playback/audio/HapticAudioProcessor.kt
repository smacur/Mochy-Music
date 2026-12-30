package com.mochyy.mochymusic.playback.audio

import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.util.UnstableApi
import com.mochyy.mochymusic.constants.HapticFocus
import com.mochyy.mochymusic.constants.HapticSensitivity
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.pow
import kotlin.math.sqrt

@UnstableApi
@Suppress("DEPRECATION")
class HapticAudioProcessor(
    private val onHapticUpdate: (Int, Boolean) -> Unit
) : AudioProcessor {

    private var sampleRate = 0
    private var channelCount = 0
    private var encoding = C.ENCODING_INVALID
    // what configure asked for, taken up at the next flush: until then the audio still arriving is in the last song's format
    private var pendingFormat = AudioProcessor.AudioFormat.NOT_SET

    private var outputBuffer: ByteBuffer = EMPTY_BUFFER
    // kept and reused: getOutput hands outputBuffer back as empty, so sizing against it made a new direct buffer for every block of audio
    private var buffer: ByteBuffer = EMPTY_BUFFER
    private var pcm = ShortArray(0)
    private var inputEnded = false

    @Volatile
    var enabled: Boolean = false

    @Volatile
    var sensitivity: HapticSensitivity = HapticSensitivity.MEDIUM

    @Volatile
    var focus: HapticFocus = HapticFocus.VIBE

    private var smoothedAmplitude: Float = 0f

    private var lastVibrateTimeMs: Long = 0
    private val hapticUpdateIntervalMs: Long = 35

    private var longTermRms: Double = 0.0
    private var shortTermRms: Double = 0.0
    private var lastKickTimeMs: Long = 0

    private var filterState1: Double = 0.0
    private var filterState2: Double = 0.0
    private var filterState3: Double = 0.0

    override fun configure(inputAudioFormat: AudioProcessor.AudioFormat): AudioProcessor.AudioFormat {
        if (inputAudioFormat.encoding != C.ENCODING_PCM_16BIT) {
            throw AudioProcessor.UnhandledAudioFormatException(inputAudioFormat)
        }
        pendingFormat = inputAudioFormat
        return inputAudioFormat
    }

    override fun isActive(): Boolean = true

    fun canBypass(): Boolean = !enabled || sampleRate <= 0 || channelCount <= 0

    // inspects audio in place without allocating or copying the direct buffer
    fun inspect(inputBuffer: ByteBuffer) {
        if (enabled && sampleRate > 0 && channelCount > 0 && inputBuffer.hasRemaining()) {
            processHaptics(inputBuffer)
        }
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        if (!inputBuffer.hasRemaining()) {
            outputBuffer = EMPTY_BUFFER
            return
        }

        if (enabled && sampleRate > 0 && channelCount > 0) {
            processHaptics(inputBuffer)
        }

        val out = replaceOutputBuffer(inputBuffer.remaining())
        out.put(inputBuffer)
        out.flip()
    }

    private fun processHaptics(inputBuffer: ByteBuffer) {
        val sampleCount = inputBuffer.remaining() / 2
        val ch = channelCount.coerceAtLeast(1)
        val frames = sampleCount / ch
        val totalSamples = frames * ch
        if (frames <= 0) return
        if (pcm.size < totalSamples) pcm = ShortArray(totalSamples)
        inputBuffer.order(ByteOrder.nativeOrder())
        inputBuffer.asShortBuffer().get(pcm, 0, totalSamples)

        var sumSquares = 0.0
        val currentFocus = focus
        val invCh = 1.0 / ch
        var idx = 0
        for (f in 0 until frames) {
            var mono = 0.0
            for (c in 0 until ch) {
                mono += pcm[idx++].toDouble()
            }
            mono *= invCh

            val filteredValue = when (currentFocus) {
                HapticFocus.BALANCE -> mono
                HapticFocus.BASS -> {
                    filterState1 += 0.045 * (mono - filterState1)
                    filterState1
                }
                HapticFocus.VOCAL -> {
                    val hp = 0.959 * (filterState1 + mono - filterState2)
                    filterState2 = mono
                    filterState1 = hp
                    val lp = filterState3 + 0.298 * (hp - filterState3)
                    filterState3 = lp
                    lp
                }
                HapticFocus.VIBE -> {
                    filterState1 += 0.14 * (mono - filterState1)
                    filterState1
                }
            }
            sumSquares += filteredValue * filteredValue
        }

        val rms = sqrt(sumSquares / frames)

        val currentSens = sensitivity
        val maxRms = when (currentSens) {
            HapticSensitivity.HIGH -> 3200.0
            HapticSensitivity.MEDIUM -> 6000.0
            HapticSensitivity.LOW -> 11000.0
        }
        val gamma = when (currentSens) {
            HapticSensitivity.HIGH -> 0.72
            HapticSensitivity.MEDIUM -> 0.90
            HapticSensitivity.LOW -> 1.15
        }
        val bodyScale = when (currentSens) {
            HapticSensitivity.HIGH -> 0.95f
            HapticSensitivity.MEDIUM -> 0.72f
            HapticSensitivity.LOW -> 0.48f
        }
        val kickFloor = when (currentSens) {
            HapticSensitivity.HIGH -> 235
            HapticSensitivity.MEDIUM -> 190
            HapticSensitivity.LOW -> 135
        }
        val kickRatio = when (currentSens) {
            HapticSensitivity.HIGH -> 1.22
            HapticSensitivity.MEDIUM -> 1.32
            HapticSensitivity.LOW -> 1.45
        }

        var intensity = (rms / maxRms).coerceIn(0.0, 1.0).pow(gamma).toFloat()
        if (intensity < 0.04f) {
            intensity = 0f
        }

        val targetAmplitude = intensity * 255f

        // Fast attack so kicks hit immediately, moderate decay for rich rumble
        val attackSmoothing = 0.15f
        val decaySmoothing = 0.50f

        smoothedAmplitude = if (targetAmplitude > smoothedAmplitude) {
            (smoothedAmplitude * attackSmoothing) + (targetAmplitude * (1f - attackSmoothing))
        } else {
            (smoothedAmplitude * decaySmoothing) + (targetAmplitude * (1f - decaySmoothing))
        }

        val finalAmplitude = smoothedAmplitude.toInt().coerceIn(0, 255)

        shortTermRms = (shortTermRms * 0.55) + (rms * 0.45)
        longTermRms = (longTermRms * 0.97) + (rms * 0.03)
        val currentTime = System.currentTimeMillis()

        var isHighlight = false
        if (shortTermRms > (longTermRms * kickRatio) && shortTermRms > 900.0) {
            if (currentTime - lastKickTimeMs > 120) {
                isHighlight = true
                lastKickTimeMs = currentTime
            }
        }

        if (currentTime - lastVibrateTimeMs >= hapticUpdateIntervalMs) {
            lastVibrateTimeMs = currentTime

            if (isHighlight) {
                onHapticUpdate(finalAmplitude.coerceAtLeast(kickFloor).coerceAtMost(255), true)
            } else if (finalAmplitude > 24) {
                val bodyAmp = (finalAmplitude * bodyScale).toInt().coerceIn(30, 240)
                onHapticUpdate(bodyAmp, false)
            }
        }
    }

    override fun queueEndOfStream() {
        inputEnded = true
    }

    override fun getOutput(): ByteBuffer {
        val output = outputBuffer
        outputBuffer = EMPTY_BUFFER
        return output
    }

    override fun isEnded(): Boolean = inputEnded && outputBuffer === EMPTY_BUFFER

    @Deprecated("Deprecated in AudioProcessor")
    override fun flush() {
        outputBuffer = EMPTY_BUFFER
        inputEnded = false
        smoothedAmplitude = 0f
        shortTermRms = 0.0
        longTermRms = 0.0
        filterState1 = 0.0
        filterState2 = 0.0
        filterState3 = 0.0
        if (pendingFormat != AudioProcessor.AudioFormat.NOT_SET) {
            sampleRate = pendingFormat.sampleRate
            channelCount = pendingFormat.channelCount
            encoding = pendingFormat.encoding
        }
    }

    @Deprecated("Deprecated in AudioProcessor")
    override fun reset() {
        pendingFormat = AudioProcessor.AudioFormat.NOT_SET
        flush()
        sampleRate = 0
        channelCount = 0
        encoding = C.ENCODING_INVALID
    }

    private fun replaceOutputBuffer(size: Int): ByteBuffer {
        if (buffer.capacity() < size) {
            buffer = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())
        } else {
            buffer.clear()
        }
        outputBuffer = buffer
        return buffer
    }

    companion object {
        private val EMPTY_BUFFER: ByteBuffer = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder())
    }
}
