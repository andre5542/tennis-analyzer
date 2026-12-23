package tennis.app

import android.graphics.Bitmap
import android.graphics.Matrix
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever

/**
 * Decoded frames of one video file, in display orientation, by frame index.
 *
 * What PoseSpikeTest decodes with, kept for its test only; the app reads
 * video through `video/Clip.kt`. MediaMetadataRetriever in batches,
 * not a MediaCodec pipeline. It is enough to put real frames in front of the
 * pose model; the throughput number it gives is decode plus pose, so the
 * spike reports the two separately.
 *
 * The rotation trap in CLAUDE.md applies here too: a phone held upright stores
 * a landscape frame plus a quarter-turn flag. Whether the retriever has
 * already applied the turn differs by device, so it is checked against the
 * bitmap's own shape instead of assumed.
 */
class FrameSource(path: String) : AutoCloseable {
    private val mmr = MediaMetadataRetriever().apply { setDataSource(path) }

    val rotation: Int = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toInt() ?: 0
    private val storedW = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)!!.toInt()
    private val storedH = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)!!.toInt()
    private val quarter = rotation == 90 || rotation == 270

    /** Displayed size: what the desktop's `videoio.probe` reports. */
    val width: Int = if (quarter) storedH else storedW
    val height: Int = if (quarter) storedW else storedH
    val frameCount: Int = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)!!.toInt()
    val fps: Double = containerFps(path)
        ?: (frameCount * 1000.0 / meta(MediaMetadataRetriever.METADATA_KEY_DURATION)!!.toDouble())

    private fun meta(key: Int): String? = mmr.extractMetadata(key)

    /** Frames `start until start + count`, upright, ARGB_8888. */
    fun batch(start: Int, count: Int): List<Bitmap> {
        val params = MediaMetadataRetriever.BitmapParams().apply {
            preferredConfig = Bitmap.Config.ARGB_8888
        }
        val n = minOf(count, frameCount - start)
        if (n <= 0) return emptyList()
        return mmr.getFramesAtIndex(start, n, params).map(::upright)
    }

    private fun upright(b: Bitmap): Bitmap {
        if (rotation == 0 || (b.width == width && b.height == height)) return b
        val m = Matrix().apply { postRotate(rotation.toFloat()) }
        return Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true).also { b.recycle() }
    }

    override fun close() = mmr.release()

    private companion object {
        fun containerFps(path: String): Double? {
            val ex = MediaExtractor()
            return try {
                ex.setDataSource(path)
                (0 until ex.trackCount).map(ex::getTrackFormat)
                    .firstOrNull { it.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true }
                    ?.takeIf { it.containsKey(MediaFormat.KEY_FRAME_RATE) }
                    ?.let { f ->
                        runCatching { f.getInteger(MediaFormat.KEY_FRAME_RATE).toDouble() }
                            .getOrElse { f.getFloat(MediaFormat.KEY_FRAME_RATE).toDouble() }
                    }
            } finally {
                ex.release()
            }
        }
    }
}
