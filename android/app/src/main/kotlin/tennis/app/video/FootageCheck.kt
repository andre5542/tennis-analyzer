package tennis.app.video

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import tennis.engine.pose.MotionRoi
import tennis.engine.video.Footage
import tennis.engine.video.Gray
import tennis.engine.video.Repeats
import kotlin.math.max
import kotlin.math.roundToInt

/** Looks at a video a few times along its length, a second each, before anything is measured from it. */
object FootageCheck {
    private const val LOOKS = 6
    /** The desktop reads 48 frames (`checkfootage.py`); a second of a 60 fps video is a little more. */
    private const val FRAMES = 48

    fun check(context: Context, uri: Uri, clip: Clip, stop: () -> Unit = {}): Footage {
        val captureFps = runCatching {
            MediaMetadataRetriever().use { it.setDataSource(context, uri); it.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE) }
                ?.toDouble()
        }.getOrNull() ?: 0.0
        val gh = MotionRoi.heightFor(clip.width, clip.height)
        val span = max(FRAMES, clip.fps.roundToInt())
        val n = (clip.durationS / 3).toInt().coerceIn(1, LOOKS)
        val looks = ArrayList<Pair<Double, List<Gray>>>()
        val runs = ArrayList<List<Gray>>()
        for (k in 0 until n) {
            // Never the very start or end: that is a hand on the phone.
            val start = max(0, ((k + 0.5) / n * clip.frameCount).toInt() - span / 2)
            val wide = ArrayList<Gray>()
            val small = ArrayList<Gray>()
            clip.decode(start, span) { frame, f ->
                stop()
                val i = frame - start
                if (i % (span / 4) == 0) wide.add(Gray(Footage.WIDTH, gh, f.gray(Footage.WIDTH, gh)))
                if (i < FRAMES) small.add(Gray(Repeats.SIDE, Repeats.SIDE, f.gray(Repeats.SIDE, Repeats.SIDE)))
            }
            if (wide.isEmpty()) continue
            looks.add(start / clip.fps to wide)
            runs.add(small)
        }
        return Footage.of(clip.fps, clip.index.variableRate, captureFps, Repeats.factor(runs), looks)
    }
}
