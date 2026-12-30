package com.mochyy.mochymusic.playback.audio

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import timber.log.Timber
import java.io.File
import java.util.concurrent.TimeUnit

object KaraokeState {
    @Volatile
    var enabled: Boolean = false

    @Volatile
    var vocalLevel: Float = 0.15f

    private val _enabledFlow = MutableStateFlow(false)
    val enabledFlow: StateFlow<Boolean> = _enabledFlow.asStateFlow()

    private val _vocalLevelFlow = MutableStateFlow(0.15f)
    val vocalLevelFlow: StateFlow<Float> = _vocalLevelFlow.asStateFlow()

    fun update(isEnabled: Boolean, level: Float) {
        val clamped = level.coerceIn(0f, 1f)
        enabled = isEnabled
        vocalLevel = clamped
        _enabledFlow.value = isEnabled
        _vocalLevelFlow.value = clamped
    }
}

object KaraokeModelManager {
    private const val TAG = "KaraokeModel"
    private const val DIR_NAME = "karaoke"
    private const val MODEL_FILE_NAME = "spleeter_vocals.fp16.onnx"
    private const val LEGACY_MODEL_FILE_NAME = "vocal_separator.onnx"
    const val MODEL_URL =
        "https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main/vocals.fp16.onnx"

    sealed interface Status {
        data object NotDownloaded : Status
        data class Downloading(val progress: Float, val downloadedMb: Float, val totalMb: Float) : Status
        data class Ready(val sizeMb: Float) : Status
        data class Error(val message: String) : Status
    }

    private val downloadScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val _status = MutableStateFlow<Status>(Status.NotDownloaded)
    val status: StateFlow<Status> = _status.asStateFlow()

    fun startDownload(context: Context) {
        if (_status.value is Status.Downloading) return
        val appContext = context.applicationContext
        downloadScope.launch { downloadModel(appContext) }
    }

    private val client by lazy {
        OkHttpClient.Builder()
            .connectTimeout(20, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .build()
    }

    fun modelFile(context: Context): File =
        File(File(context.filesDir, DIR_NAME), MODEL_FILE_NAME)

    fun isModelReady(context: Context): Boolean {
        val file = modelFile(context)
        return file.exists() && file.length() > 1_000_000L
    }

    fun refreshStatus(context: Context) {
        // Remove legacy heavy UVR MDX-Net model if present so it doesn't waste ~67 MB
        runCatching { File(File(context.filesDir, DIR_NAME), LEGACY_MODEL_FILE_NAME).delete() }
        if (_status.value is Status.Downloading) return
        val file = modelFile(context)
        _status.value = if (file.exists() && file.length() > 1_000_000L) {
            Status.Ready(file.length() / (1024f * 1024f))
        } else {
            Status.NotDownloaded
        }
    }

    suspend fun downloadModel(context: Context) {
        if (_status.value is Status.Downloading) return
        _status.value = Status.Downloading(0f, 0f, 0f)
        withContext(Dispatchers.IO) {
            val target = modelFile(context)
            target.parentFile?.mkdirs()
            runCatching { File(target.parentFile, LEGACY_MODEL_FILE_NAME).delete() }
            val tmp = File(target.parentFile, "$MODEL_FILE_NAME.tmp")
            try {
                val request = Request.Builder()
                    .url(MODEL_URL)
                    .header("User-Agent", "MochyMusic-Karaoke/2.0")
                    .build()
                client.newCall(request).execute().use { response ->
                    if (!response.isSuccessful) {
                        throw IllegalStateException("HTTP ${response.code}")
                    }
                    val body = response.body ?: throw IllegalStateException("Pusta odpowiedź serwera")
                    val totalBytes = body.contentLength()
                    val totalMb = if (totalBytes > 0L) totalBytes / (1024f * 1024f) else 0f
                    var downloaded = 0L
                    var lastEmit = 0L
                    val buf = ByteArray(32 * 1024)
                    body.byteStream().use { input ->
                        tmp.outputStream().use { output ->
                            while (true) {
                                val read = input.read(buf)
                                if (read == -1) break
                                output.write(buf, 0, read)
                                downloaded += read
                                val now = System.currentTimeMillis()
                                if (now - lastEmit >= 120L) {
                                    lastEmit = now
                                    val progress = if (totalBytes > 0L) {
                                        (downloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
                                    } else {
                                        0f
                                    }
                                    _status.value = Status.Downloading(
                                        progress = progress,
                                        downloadedMb = downloaded / (1024f * 1024f),
                                        totalMb = totalMb,
                                    )
                                }
                            }
                        }
                    }
                }
                if (target.exists()) target.delete()
                if (!tmp.renameTo(target)) {
                    tmp.copyTo(target, overwrite = true)
                    tmp.delete()
                }
                KaraokeOnnxRuntime.unload()
                _status.value = Status.Ready(target.length() / (1024f * 1024f))
            } catch (e: CancellationException) {
                runCatching { tmp.delete() }
                refreshStatus(context)
                throw e
            } catch (e: Throwable) {
                runCatching { tmp.delete() }
                Timber.tag(TAG).e(e, "Failed to download karaoke model")
                _status.value = Status.Error(e.message ?: e.javaClass.simpleName)
            }
        }
    }

    fun deleteModel(context: Context) {
        KaraokeOnnxRuntime.unload()
        KaraokeCacheManager.clearCache(context)
        runCatching { modelFile(context).delete() }
        runCatching { File(modelFile(context).parentFile, LEGACY_MODEL_FILE_NAME).delete() }
        runCatching { File(modelFile(context).parentFile, "$MODEL_FILE_NAME.tmp").delete() }
        _status.value = Status.NotDownloaded
    }
}
