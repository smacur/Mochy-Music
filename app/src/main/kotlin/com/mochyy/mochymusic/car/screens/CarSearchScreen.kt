// CarSearchScreen.kt

package com.mochyy.mochymusic.car.screens

import androidx.car.app.Screen
import androidx.car.app.model.Action
import androidx.car.app.model.CarIcon
import androidx.car.app.model.ItemList
import androidx.car.app.model.Row
import androidx.car.app.model.SearchTemplate
import androidx.car.app.model.Template
import androidx.lifecycle.lifecycleScope
import androidx.media3.common.MediaItem
import androidx.media3.common.util.UnstableApi
import com.mochyy.mochymusic.backend.CatalogBackend
import com.mochyy.mochymusic.car.CarApp
import com.mochyy.mochymusic.constants.HideExplicitKey
import com.mochyy.mochymusic.constants.HideVideoSongsKey
import com.mochyy.mochymusic.extensions.toMediaItem
import com.mochyy.mochymusic.module.catalog.SearchFilter
import com.mochyy.mochymusic.module.catalog.SongItem
import com.mochyy.mochymusic.module.catalog.filterExplicit
import com.mochyy.mochymusic.module.catalog.filterVideoSongs
import com.mochyy.mochymusic.playback.queues.ListQueue
import com.mochyy.mochymusic.utils.OfflineMode
import com.mochyy.mochymusic.utils.dataStore
import com.mochyy.mochymusic.utils.get
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

// keyboard search screen for Android Auto (searches library + YouTube Music)
@UnstableApi
class CarSearchScreen(private val app: CarApp) : Screen(app.carContext) {
    private class SearchHit(
        val id: String,
        val title: String,
        val subtitle: String,
        val thumbnail: String,
        val mediaItem: MediaItem,
    )

    private class Loaded(
        val query: String,
        val hits: List<SearchHit>,
        val covers: List<CarIcon>,
        val failed: Boolean,
    )

    private var loaded: Loaded? = null
    private var loading = false
    private var showKeyboard = true
    private var searchJob: Job? = null

    private val callback = object : SearchTemplate.SearchCallback {
        override fun onSearchTextChanged(searchText: String) {
            scheduleSearch(searchText, debounceMs = 500L, hideKeyboardAfter = false)
        }

        override fun onSearchSubmitted(searchTerm: String) {
            scheduleSearch(searchTerm, debounceMs = 0L, hideKeyboardAfter = true)
        }
    }

    private fun scheduleSearch(rawQuery: String, debounceMs: Long, hideKeyboardAfter: Boolean) {
        val query = rawQuery.trim()
        searchJob?.cancel()
        if (query.isEmpty()) {
            loading = false
            loaded = null
            showKeyboard = true
            invalidate()
            return
        }
        if (debounceMs > 0L && query.length < 2) return
        if (hideKeyboardAfter) showKeyboard = false

        searchJob = lifecycleScope.launch {
            if (debounceMs > 0L) delay(debounceMs)
            loading = true
            invalidate()
            loaded = try {
                val hits = performSearch(query).take(app.listLimit)
                val covers = app.images.covers(hits.map { it.thumbnail })
                Loaded(query = query, hits = hits, covers = covers, failed = false)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Loaded(query = query, hits = emptyList(), covers = emptyList(), failed = true)
            } finally {
                loading = false
            }
            invalidate()
        }
    }

    private suspend fun performSearch(query: String): List<SearchHit> = withContext(Dispatchers.IO) {
        val localHits = mutableListOf<SearchHit>()
        val db = app.playback.service.value?.database
        if (db != null) {
            runCatching {
                db.allSongs().first()
                    .filter { song ->
                        song.song.title.contains(query, ignoreCase = true) ||
                            song.artists.any { it.name.contains(query, ignoreCase = true) } ||
                            song.album?.title?.contains(query, ignoreCase = true) == true
                    }
                    .distinctBy { it.id }
                    .forEach { song ->
                        localHits.add(
                            SearchHit(
                                id = song.id,
                                title = song.song.title,
                                subtitle = song.artists.joinToString(", ") { it.name },
                                thumbnail = song.song.thumbnailUrl.orEmpty(),
                                mediaItem = song.toMediaItem(),
                            ),
                        )
                    }
            }
        }

        val onlineHits = mutableListOf<SearchHit>()
        if (!OfflineMode.isOn) {
            val hideExplicit = app.carContext.dataStore.get(HideExplicitKey, false)
            val hideVideo = app.carContext.dataStore.get(HideVideoSongsKey, false)
            val items = runCatching {
                CatalogBackend.search(query, SearchFilter.FILTER_SONG)
                    .getOrNull()
                    ?.items
                    ?.filterIsInstance<SongItem>()
                    ?.filterExplicit(hideExplicit)
                    ?.filterVideoSongs(hideVideo)
                    .orEmpty()
            }.getOrDefault(emptyList())

            items.forEach { item ->
                onlineHits.add(
                    SearchHit(
                        id = item.id,
                        title = item.title,
                        subtitle = item.artists.joinToString(", ") { it.name },
                        thumbnail = item.thumbnail,
                        mediaItem = item.toMediaItem(),
                    ),
                )
            }
        }

        val limit = app.listLimit
        val seen = HashSet<String>()
        val merged = ArrayList<SearchHit>(limit)

        val localCap = if (onlineHits.isNotEmpty()) minOf(4, (limit / 2).coerceAtLeast(1)) else limit
        for (hit in localHits) {
            if (merged.size >= localCap) break
            if (seen.add(hit.id)) merged.add(hit)
        }
        for (hit in onlineHits) {
            if (merged.size >= limit) break
            if (seen.add(hit.id)) merged.add(hit)
        }
        for (hit in localHits) {
            if (merged.size >= limit) break
            if (seen.add(hit.id)) merged.add(hit)
        }
        merged
    }

    override fun onGetTemplate(): Template {
        val builder = SearchTemplate.Builder(callback)
            .setHeaderAction(Action.BACK)
            .setSearchHint("Szukaj piosenki lub wykonawcy")
            .setShowKeyboardByDefault(showKeyboard)

        if (loading) {
            return builder.setLoading(true).build()
        }

        val data = loaded
        val listBuilder = ItemList.Builder()
            .setNoItemsMessage(
                when {
                    data == null -> "Wpisz tytuł piosenki lub wykonawcę"
                    data.failed -> "Nie udało się wyszukać. Spróbuj ponownie."
                    else -> "Brak wyników dla „${data.query}”"
                },
            )

        if (data != null) {
            val queueItems = data.hits.map { it.mediaItem }
            data.hits.forEachIndexed { index, hit ->
                val row = Row.Builder()
                    .setTitle(hit.title.ifBlank { "–" })
                    .apply { if (hit.subtitle.isNotBlank()) addText(hit.subtitle) }
                    .setImage(data.covers[index], Row.IMAGE_TYPE_LARGE)
                    .setOnClickListener {
                        app.play(
                            ListQueue(
                                title = data.query.ifBlank { hit.title },
                                items = queueItems,
                                startIndex = index,
                            ),
                        )
                    }
                    .build()
                listBuilder.addItem(row)
            }
        }

        return builder.setItemList(listBuilder.build()).build()
    }
}
