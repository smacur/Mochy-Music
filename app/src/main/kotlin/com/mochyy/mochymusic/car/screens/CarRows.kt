package com.mochyy.mochymusic.car.screens

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.car.app.model.Action
import androidx.car.app.model.CarColor
import androidx.car.app.model.CarIcon
import androidx.core.graphics.drawable.IconCompat
import androidx.car.app.model.GridItem
import androidx.car.app.model.GridSection
import androidx.car.app.model.Row
import androidx.media3.common.util.UnstableApi
import com.mochyy.mochymusic.car.CarApp
import com.mochyy.mochymusic.car.CarCollection
import com.mochyy.mochymusic.car.CarSong

// the rows and tiles every car list is made of, so a song looks the same wherever it shows up

// the car refuses a row without a title, and a song saved without one still deserves a row
private fun String.orDash(): String = ifBlank { "–" }

internal fun songRow(song: CarSong, cover: CarIcon, onClick: () -> Unit): Row =
    Row.Builder()
        .setTitle(song.title.orDash())
        .apply { if (song.subtitle.isNotBlank()) addText(song.subtitle) }
        .setImage(cover, Row.IMAGE_TYPE_LARGE)
        .setOnClickListener(onClick)
        .build()

internal fun collectionRow(collection: CarCollection, cover: CarIcon, onClick: () -> Unit): Row =
    Row.Builder()
        .setTitle(collection.title.orDash())
        .apply { collection.subtitle?.takeIf { it.isNotBlank() }?.let { addText(it) } }
        .setImage(cover, Row.IMAGE_TYPE_LARGE)
        .setBrowsable(true)
        .setOnClickListener(onClick)
        .build()

internal fun songTile(song: CarSong, cover: CarIcon, onClick: () -> Unit): GridItem =
    GridItem.Builder()
        .setTitle(song.title.orDash())
        .apply { if (song.subtitle.isNotBlank()) setText(song.subtitle) }
        .setImage(cover, GridItem.IMAGE_TYPE_LARGE)
        .setOnClickListener(onClick)
        .build()

internal fun collectionTile(title: String, subtitle: String?, cover: CarIcon, onClick: () -> Unit): GridItem =
    GridItem.Builder()
        .setTitle(title.orDash())
        .apply { subtitle?.takeIf { it.isNotBlank() }?.let { setText(it) } }
        .setImage(cover, GridItem.IMAGE_TYPE_LARGE)
        .setOnClickListener(onClick)
        .build()

// every cover grid in big tiles, the car's default small ones left covers the size of a thumbnail
internal fun coverGrid(): GridSection.Builder = GridSection.Builder().setItemSize(GridSection.ITEM_SIZE_LARGE)

// the round button every browse screen keeps, so the player is always one tap away
@UnstableApi
internal fun CarApp.playerButton(): Action =
    Action.Builder(Action.MEDIA_PLAYBACK).setOnClickListener { showNowPlaying() }.build()

// magnifying glass button next to the player button on browse tabs, opening keyboard search
@UnstableApi
internal fun CarApp.searchButton(): Action =
    Action.Builder()
        .setIcon(searchIcon())
        .setBackgroundColor(CarColor.PRIMARY)
        .setOnClickListener { push(CarSearchScreen(this)) }
        .build()

@UnstableApi
private fun CarApp.searchIcon(): CarIcon {
    val resId = carContext.resources.getIdentifier("search", "drawable", carContext.packageName)
    if (resId != 0) return images.icon(resId)
    return fallbackSearchIcon
}

private val fallbackSearchIcon: CarIcon by lazy {
    val size = 96
    val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bmp)
    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 9f
        strokeCap = Paint.Cap.ROUND
    }
    canvas.drawCircle(41f, 41f, 23f, paint)
    canvas.drawLine(58f, 58f, 78f, 78f, paint)
    CarIcon.Builder(IconCompat.createWithBitmap(bmp)).setTint(CarColor.DEFAULT).build()
}
