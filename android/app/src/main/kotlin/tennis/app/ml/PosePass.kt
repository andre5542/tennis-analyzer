package tennis.app.ml

import android.graphics.Bitmap
import tennis.app.video.Clip
import tennis.engine.crop.CropBox
import tennis.engine.pose.Landmark
import tennis.engine.pose.MotionRoi
import tennis.engine.pose.PoseTrack

/**
 * Port of `pose.analyse_windows` and `analyse_clip`: find where the player is from what moved in
 * a small picture, then run pose at full resolution inside that box.
 */
class PosePass(private val clip: Clip, private val runner: PoseRunner) {
    private var windows = 0
    private var box = CropBox(0, 0, 0, 0)

    // Where the time goes, for the log: ANDROID.md still wants it from a phone.
    private var frames = 0
    private var grayNs = 0L
    private var argbNs = 0L
    private var poseNs = 0L
    private var totalNs = 0L

    /** Milliseconds a frame, each stage: small picture, cut-out, pose, and everything decoding costs besides. */
    fun timing(): String {
        val n = maxOf(1, frames) * 1e6
        return "%d frames posed, ms each: gray %.1f, cut %.1f, pose %.1f, decode and wait %.1f"
            .format(frames, grayNs / n, argbNs / n, poseNs / n, (totalNs - grayNs - argbNs - poseNs) / n)
    }

    /**
     * Pose over one window; null when nothing could be decoded there. [again] is for another reading
     * of the serve just read: the player is where they were, so the last box does, and the small
     * pictures are not made twice.
     */
    fun window(serveIndex: Int, start: Int, count: Int, again: Boolean = false, tick: () -> Unit = {}): PoseTrack? {
        val first = start.coerceAtLeast(0)
        val n = minOf(count, clip.frameCount - first)
        if (n <= 0) return null

        val began = System.nanoTime()
        if (!again) {
            val gh = MotionRoi.heightFor(clip.width, clip.height)
            val roi = MotionRoi(MotionRoi.WIDTH, gh)
            clip.decode(first, n) { _, f ->
                val t0 = System.nanoTime()
                roi.add(f.gray(MotionRoi.WIDTH, gh))
                grayNs += System.nanoTime() - t0
                tick()
            }
            box = MotionRoi.toFrame(roi.box(), clip.width, clip.height)
        }
        val box = box

        val xy = Array(n) { Array(Landmark.COUNT) { doubleArrayOf(Double.NaN, Double.NaN) } }
        val vis = Array(n) { DoubleArray(Landmark.COUNT) }
        val pixels = IntArray(box.width * box.height)
        val bitmap = Bitmap.createBitmap(box.width, box.height, Bitmap.Config.ARGB_8888)
        // Timestamps have to rise over the runner's whole life, and windows can overlap.
        val base = windows++ * 1_000_000L
        clip.decode(first, n) { frame, f ->
            val t0 = System.nanoTime()
            f.argb(box.x0, box.y0, box.width, box.height, pixels)
            bitmap.setPixels(pixels, 0, box.width, 0, 0, box.width, box.height)
            val t1 = System.nanoTime()
            val found = runner.detect(bitmap, base + (frame / clip.fps * 1000).toLong())
            argbNs += t1 - t0
            poseNs += System.nanoTime() - t1
            frames++
            found?.let { lm ->
                val t = frame - first
                for (j in 0 until Landmark.COUNT) {
                    xy[t][j][0] = box.x0 + lm[3 * j].toDouble()
                    xy[t][j][1] = box.y0 + lm[3 * j + 1].toDouble()
                    vis[t][j] = lm[3 * j + 2].toDouble()
                }
            }
            tick()
        }
        bitmap.recycle()
        totalNs += System.nanoTime() - began
        return PoseTrack(serveIndex, first, clip.fps, xy, vis)
    }

    /** One track over the whole clip, a box per chunk, for footage with no sound to find serves by. */
    fun wholeClip(chunk: Int = 90, tick: () -> Unit = {}): PoseTrack {
        val parts = (0 until clip.frameCount step chunk).mapNotNull { window(0, it, chunk, tick = tick) }
        return PoseTrack(0, 0, clip.fps, parts.flatMap { it.xy.asList() }.toTypedArray(),
            parts.flatMap { it.visibility.asList() }.toTypedArray())
    }
}
