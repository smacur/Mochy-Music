package com.mochyy.mochymusic.playback

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import timber.log.Timber
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

class SponsorBlockManager(
    private val clientProvider: () -> OkHttpClient,
) {
    data class Segment(
        val key: String,
        val category: String,
        val startMs: Long,
        val endMs: Long,
    ) {
        val label: String
            get() = when (category) {
                "music_offtopic" -> "fragment pozamuzyczny"
                "sponsor" -> "sponsora"
                "selfpromo" -> "autopromocję"
                "interaction" -> "prośbę o subskrypcję"
                "intro" -> "intro"
                "outro" -> "outro"
                "preview" -> "zapowiedź"
                "filler" -> "wypełniacz"
                else -> category
            }
    }

    private val httpClient by lazy {
        clientProvider().newBuilder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .build()
    }

    private val cache = object : LinkedHashMap<String, List<Segment>>(100, 0.75f, true) {
        override fun removeEldestEntry(
            eldest: MutableMap.MutableEntry<String, List<Segment>>?,
        ): Boolean = size > 100
    }

    suspend fun getSegments(videoId: String): List<Segment> {
        synchronized(cache) {
            cache[videoId]?.let { return it }
        }
        return withContext(Dispatchers.IO) {
            try {
                val categoriesJson = JSONArray(ALL_CATEGORIES).toString()
                val url = "https://sponsor.ajay.app/api/skipSegments" +
                    "?videoID=${URLEncoder.encode(videoId, "UTF-8")}" +
                    "&categories=${URLEncoder.encode(categoriesJson, "UTF-8")}"
                val request = Request.Builder()
                    .url(url)
                    .header("Accept", "application/json")
                    .header("User-Agent", "MochyMusic-SponsorBlock/1.0")
                    .build()

                httpClient.newCall(request).execute().use { response ->
                    val parsed = when (response.code) {
                        404 -> emptyList()
                        in 200..299 -> parseSegments(response.body?.string().orEmpty())
                        else -> return@withContext emptyList()
                    }
                    synchronized(cache) {
                        cache[videoId] = parsed
                    }
                    parsed
                }
            } catch (e: Exception) {
                Timber.tag(TAG).d(e, "SponsorBlock lookup failed for $videoId")
                emptyList()
            }
        }
    }

    private fun parseSegments(body: String): List<Segment> {
        if (body.isBlank()) return emptyList()
        val array = JSONArray(body)
        val result = ArrayList<Segment>(array.length())
        for (i in 0 until array.length()) {
            val obj = array.optJSONObject(i) ?: continue
            if (obj.optString("actionType", "skip") != "skip") continue
            val seg = obj.optJSONArray("segment") ?: continue
            if (seg.length() < 2) continue
            val startSec = seg.optDouble(0, -1.0)
            val endSec = seg.optDouble(1, -1.0)
            if (startSec < 0.0 || endSec <= startSec) continue
            val startMs = (startSec * 1000.0).toLong()
            val endMs = (endSec * 1000.0).toLong()
            if (endMs - startMs < 500L) continue
            val category = obj.optString("category", "")
            val key = obj.optString("UUID", "").ifBlank { "$category:$startMs:$endMs" }
            result.add(Segment(key = key, category = category, startMs = startMs, endMs = endMs))
        }
        result.sortBy { it.startMs }
        return result
    }

    companion object {
        private const val TAG = "SponsorBlock"
        val ALL_CATEGORIES = listOf(
            "music_offtopic",
            "sponsor",
            "selfpromo",
            "interaction",
            "intro",
            "outro",
            "preview",
            "filler",
        )
    }
}
