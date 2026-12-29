package tennis.app.video

import android.content.Context
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import tennis.engine.video.FrameIndex
import tennis.engine.video.YuvFrame
import java.io.IOException
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.Locale

/**
 * One video file: what it is, and its frames by number.
 *
 * MediaExtractor and MediaCodec, not MediaMetadataRetriever. A window
 * is decoded once from the sync frame before it, the picture stays in YUV until someone asks for
 * part of it, and the frame number comes from the presentation time.
 */
class Clip(private val context: Context, private val uri: Uri) {
    val width: Int
    val height: Int
    val rotation: Int
    val index: FrameIndex
    val hasAudio: Boolean
    /** Says which video this is, whatever it is called: when each picture is shown and how many bytes it takes. */
    val fingerprint: String
    val fps: Double get() = index.fps
    val frameCount: Int get() = index.count
    val durationS: Double get() = if (fps > 0) frameCount / fps else 0.0

    private val format: MediaFormat
    private val videoTrack: Int

    init {
        val ex = open()
        try {
            val formats = (0 until ex.trackCount).map(ex::getTrackFormat)
            videoTrack = formats.indexOfFirst { it.mime.startsWith("video/") }
            if (videoTrack < 0) throw IOException("There is no video in this file.")
            hasAudio = formats.any { it.mime.startsWith("audio/") }
            format = formats[videoTrack]
            rotation = if (format.containsKey(MediaFormat.KEY_ROTATION))
                Math.floorMod(format.getInteger(MediaFormat.KEY_ROTATION), 360) else 0
            val w = format.getInteger(MediaFormat.KEY_WIDTH)
            val h = format.getInteger(MediaFormat.KEY_HEIGHT)
            width = if (rotation % 180 == 90) h else w
            height = if (rotation % 180 == 90) w else h

            // Reads the container's sample table, not the pictures: a second or so for 10 minutes.
            ex.selectTrack(videoTrack)
            val pts = ArrayList<Long>()
            val sha = MessageDigest.getInstance("SHA-256")
            val picture = ByteBuffer.allocate(2 * Long.SIZE_BYTES)
            while (ex.sampleTime >= 0) {
                pts.add(ex.sampleTime)
                picture.clear()
                sha.update(picture.putLong(ex.sampleTime).putLong(ex.sampleSize).array())
                if (!ex.advance()) break
            }
            index = FrameIndex(pts.toLongArray())
            fingerprint = "${width}x$height " + sha.digest().joinToString("") { "%02x".format(Locale.ROOT, it) }
            if (index.count < 2) throw IOException("This video has no frames that can be read.")
        } finally {
            ex.release()
        }
    }

    fun open(): MediaExtractor = MediaExtractor().apply { setDataSource(context, uri, null) }

    /**
     * Decodes frames `start until start + count` in order. The [YuvFrame] is only valid inside
     * [onFrame]. Frames past the end of the file are simply not delivered.
     */
    fun decode(start: Int, count: Int, onFrame: (Int, YuvFrame) -> Unit) {
        val first = start.coerceAtLeast(0)
        val end = minOf(start + count, frameCount)
        if (first >= end) return
        val ex = open()
        val codec = MediaCodec.createDecoderByType(format.mime)
        try {
            ex.selectTrack(videoTrack)
            ex.seekTo(index.ptsOf(first), MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
            val f = MediaFormat(format).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            }
            codec.configure(f, null, null, 0)
            codec.start()
            val info = MediaCodec.BufferInfo()
            var fed = false
            while (true) {
                if (!fed) {
                    val i = codec.dequeueInputBuffer(TIMEOUT_US)
                    if (i >= 0) {
                        val n = ex.readSampleData(codec.getInputBuffer(i)!!, 0)
                        if (n < 0) {
                            codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            fed = true
                        } else {
                            codec.queueInputBuffer(i, 0, n, ex.sampleTime, 0)
                            ex.advance()
                        }
                    }
                }
                val o = codec.dequeueOutputBuffer(info, TIMEOUT_US)
                if (o < 0) continue
                val n = if (info.size > 0) index.frameAt(info.presentationTimeUs) else -1
                if (n in first until end) {
                    codec.getOutputImage(o)?.let { onFrame(n, wrap(it, codec.outputFormat)) }
                }
                codec.releaseOutputBuffer(o, false)
                if (n >= end - 1 || info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
            }
            codec.stop()
        } finally {
            codec.release()
            ex.release()
        }
    }

    private fun wrap(image: Image, out: MediaFormat): YuvFrame {
        val c = image.cropRect
        val standard = out.intOr(MediaFormat.KEY_COLOR_STANDARD, 0)
        return YuvFrame(
            c.width(), c.height(),
            plane(image, 0), plane(image, 1), plane(image, 2), rotation,
            bt709 = if (standard == 0) c.height() >= 720 || c.width() >= 1280
            else standard == MediaFormat.COLOR_STANDARD_BT709,
            fullRange = out.intOr(MediaFormat.KEY_COLOR_RANGE, 0) == MediaFormat.COLOR_RANGE_FULL,
            left = c.left, top = c.top,
        )
    }

    private fun plane(image: Image, i: Int) =
        image.planes[i].let { YuvFrame.Plane(it.buffer, it.rowStride, it.pixelStride) }

    companion object {
        private const val TIMEOUT_US = 10_000L
        internal val MediaFormat.mime: String get() = getString(MediaFormat.KEY_MIME) ?: ""
        internal fun MediaFormat.intOr(key: String, other: Int) = if (containsKey(key)) getInteger(key) else other
    }
}
