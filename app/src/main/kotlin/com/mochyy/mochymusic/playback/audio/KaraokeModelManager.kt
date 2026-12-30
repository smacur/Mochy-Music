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
    private const val VOCALS_FILE_NAME = "spleeter_vocals.fp16.onnx"
    private const val ACCOMP_FILE_NAME = "spleeter_accompaniment.fp16.onnx"
    private const val LEGACY_MODEL_FILE_NAME = "vocal_separator.onnx"

    const val MODEL_URL =
        "https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main/vocals.fp16.onnx"
    const val ACCOMPANIMENT_MODEL_URL =
        "https://huggingface.co/csukuangfj/sherpa-onnx-spleeter-2stems-fp16/resolve/main/accompaniment.fp16.onnx"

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
        File(File(context.filesDir, DIR_NAME), VOCALS_FILE_NAME)

    fun accompanimentModelFile(context: Context): File =
        File(File(context.filesDir, DIR_NAME), ACCOMP_FILE_NAME)

    fun isModelReady(context: Context): Boolean {
        val v = modelFile(context)
        val a = accompanimentModelFile(context)
        return v.exists() && v.length() > 1_000_000L && a.exists() && a.length() > 1_000_000L
    }

    fun refreshStatus(context: Context) {
        runCatching { File(File(context.filesDir, DIR_NAME), LEGACY_MODEL_FILE_NAME).delete() }
        if (_status.value is Status.Downloading) return
        val v = modelFile(context)
        val a = accompanimentModelFile(context)
        _status.value = if (v.exists() && v.length() > 1_000_000L && a.exists() && a.length() > 1_000_000L) {
            Status.Ready((v.length() + a.length()) / (1024f * 1024f))
        } else {
            Status.NotDownloaded
        }
    }

    suspend fun downloadModel(context: Context) {
        if (_status.value is Status.Downloading) return
        _status.value = Status.Downloading(0f, 0f, 0f)
        withContext(Dispatchers.IO) {
            val dir = File(context.filesDir, DIR_NAME).apply { mkdirs() }
            runCatching { File(dir, LEGACY_MODEL_FILE_NAME).delete() }

            val tasks = buildList {
                val vFile = modelFile(context)
                if (!vFile.exists() || vFile.length() <= 1_000_000L) {
                    add(MODEL_URL to vFile)
                }
                val aFile = accompanimentModelFile(context)
                if (!aFile.exists() || aFile.length() <= 1_000_000L) {
                    add(ACCOMPANIMENT_MODEL_URL to aFile)
                }
            }

            if (tasks.isEmpty()) {
                refreshStatus(context)
                return@withContext
            }

            val totalCount = tasks.size.toFloat()
            val estPerFileBytes = 19_700_000L
            val estTotalBytes = estPerFileBytes * tasks.size
            var completedBytes = 0L

            try {
                tasks.forEachIndexed { index, (url, target) ->
                    val tmp = File(target.parentFile, "${target.name}.tmp")
                    try {
                        val request = Request.Builder()
                            .url(url)
                            .header("User-Agent", "MochyMusic-Karaoke/2.1")
                            .build()
                        client.newCall(request).execute().use { response ->
                            if (!response.isSuccessful) {
                                throw IllegalStateException("HTTP ${response.code}")
                            }
                            val body = response.body ?: throw IllegalStateException("Pusta odpowiedź serwera")
                            val fileTotal = body.contentLength().takeIf { it > 0L } ?: estPerFileBytes
                            var fileDownloaded = 0L
                            var lastEmit = 0L
                            val buf = ByteArray(32 * 1024)
                            body.byteStream().use { input ->
                                tmp.outputStream().use { output ->
                                    while (true) {
                                        val read = input.read(buf)
                                        if (read == -1) break
                                        output.write(buf, 0, read)
                                        fileDownloaded += read
                                        val now = System.currentTimeMillis()
                                        if (now - lastEmit >= 120L) {
                                            lastEmit = now
                                            val fileFrac = (fileDownloaded.toFloat() / fileTotal.toFloat()).coerceIn(0f, 1f)
                                            val overall = ((index + fileFrac) / totalCount).coerceIn(0f, 1f)
                                            val totalNow = completedBytes + fileDownloaded
                                            val totalEst = maxOf(estTotalBytes, completedBytes + fileTotal)
                                            _status.value = Status.Downloading(
                                                progress = overall,
                                                downloadedMb = totalNow / (1024f * 1024f),
                                                totalMb = totalEst / (1024f * 1024f),
                                            )
                                        }
                                    }
                                }
                            }
                            completedBytes += fileDownloaded
                        }
                        if (target.exists()) target.delete()
                        if (!tmp.renameTo(target)) {
                            tmp.copyTo(target, overwrite = true)
                            tmp.delete()
                        }
                    } catch (t: Throwable) {
                        runCatching { tmp.delete() }
                        throw t
                    }
                }
                KaraokeOnnxRuntime.unload()
                val v = modelFile(context)
                val a = accompanimentModelFile(context)
                _status.value = Status.Ready((v.length() + a.length()) / (1024f * 1024f))
            } catch (e: CancellationException) {
                refreshStatus(context)
                throw e
            } catch (e: Throwable) {
                Timber.tag(TAG).e(e, "Failed to download karaoke models")
                _status.value = Status.Error(e.message ?: e.javaClass.simpleName)
            }
        }
    }

    fun deleteModel(context: Context) {
        KaraokeOnnxRuntime.unload()
        KaraokeCacheManager.clearCache(context)
        runCatching { modelFile(context).delete() }
        runCatching { accompanimentModelFile(context).delete() }
        runCatching { File(modelFile(context).parentFile, LEGACY_MODEL_FILE_NAME).delete() }
        runCatching { File(modelFile(context).parentFile, "$VOCALS_FILE_NAME.tmp").delete() }
        runCatching { File(modelFile(context).parentFile, "$ACCOMP_FILE_NAME.tmp").delete() }
        _status.value = Status.NotDownloaded
    }
}
