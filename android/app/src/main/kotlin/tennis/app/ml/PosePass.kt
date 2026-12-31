package tennis.app.ml

import android.graphics.Bitmap
import tennis.app.video.Clip
import tennis.engine.crop.CropBox
import tennis.engine.pose.Landmark
import tennis.engine.pose.MotionRoi
import tennis.engine.pose.PoseTrack
import tennis.engine.session.SavedWork
import java.util.Locale

/**
 * Port of `pose.analyse_windows` and `analyse_clip`: find where the player is from what moved in
 * a small picture, then run pose at full resolution inside that box.
 *
 * The work is done in pieces, each kept in [work] when it is complete, so that an analysis the
 * phone stops can go on from the last one.
 */
class PosePass(private val clip: Clip, private val work: SavedWork?, private val open: () -> PoseRunner) : AutoCloseable {
    private var runner: PoseRunner? = null
    private var windows = 0
    /** The windows of a piece read before, while it is being given back. */
    private var before: Iterator<PoseTrack>? = null
    private val read = ArrayList<PoseTrack>()
    /** Where the player was in each serve's first window. */
    private val boxes = HashMap<Int, CropBox>()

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
     * One piece of the clip's pose, a serve for example: [body] asks for its windows, and gets them
     * from [work] if a stopped analysis had finished this piece.
     *
     * The tracker starts afresh for each. What it saw last goes with it from one window into the
     * next, so a serve read right after a stop would come out a little different from the same serve
     * read after the one before it.
     */
    fun <T> piece(name: String, body: () -> T): T {
        work?.tracks(name)?.let { had ->
            before = had.iterator()
            return try { body() } finally { before = null }
        }
        runner?.close()
        runner = null
        windows = 0
        read.clear()
        return body().also { work?.save(name, read) }
    }

    override fun close() { runner?.close(); runner = null }

    /**
     * Pose over one window; null when nothing could be decoded there. [again] is this serve as it was
     * first read, for another reading of it: the player is where they were, so that box does.
     */
    fun window(serveIndex: Int, start: Int, count: Int, again: PoseTrack? = null, tick: () -> Unit = {}): PoseTrack? {
        val first = start.coerceAtLeast(0)
        val n = minOf(count, clip.frameCount - first)
        if (n <= 0) return null
        before?.let { had ->
            val t = had.next()
            check(t.startFrame == first && t.nFrames == n) { "saved frames ${t.startFrame}+${t.nFrames}, wanted $first+$n" }
            repeat(if (again != null) n else 2 * n) { tick() }
            return t
        }

        val began = System.nanoTime()
        val box = if (again == null) around(first, n, tick).also { boxes[serveIndex] = it }
            // Not there when that first reading came from a stopped analysis.
            else boxes.getOrPut(serveIndex) { around(again.startFrame, again.nFrames) {} }

        val xy = Array(n) { Array(Landmark.COUNT) { doubleArrayOf(Double.NaN, Double.NaN) } }
        val vis = Array(n) { DoubleArray(Landmark.COUNT) }
        val pixels = IntArray(box.width * box.height)
        val bitmap = Bitmap.createBitmap(box.width, box.height, Bitmap.Config.ARGB_8888)
        // Timestamps have to rise over the runner's whole life, and windows can overlap.
        val base = windows++ * 1_000_000L
        val runner = this.runner ?: open().also { this.runner = it }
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
        return PoseTrack(serveIndex, first, clip.fps, xy, vis).also(read::add)
    }

    /** The part of the picture where something moved: where the player is. */
    private fun around(first: Int, n: Int, tick: () -> Unit): CropBox {
        val gh = MotionRoi.heightFor(clip.width, clip.height)
        val roi = MotionRoi(MotionRoi.WIDTH, gh)
        clip.decode(first, n) { _, f ->
            val t0 = System.nanoTime()
            roi.add(f.gray(MotionRoi.WIDTH, gh))
            grayNs += System.nanoTime() - t0
            tick()
        }
        return MotionRoi.toFrame(roi.box(), clip.width, clip.height)
    }

    /** One track over the whole clip, a box per chunk, for footage with no sound to find serves by. */
    fun wholeClip(chunk: Int = 90, tick: () -> Unit = {}): PoseTrack {
        val parts = (0 until clip.frameCount step chunk).chunked(CHUNKS).flatMapIndexed { i, starts ->
            piece("clip-%04d".format(Locale.ROOT, i)) { starts.mapNotNull { window(0, it, chunk, tick = tick) } }
        }
        return PoseTrack(0, 0, clip.fps, parts.flatMap { it.xy.asList() }.toTypedArray(),
            parts.flatMap { it.visibility.asList() }.toTypedArray())
    }

    private companion object {
        /** Chunks of a silent clip in one piece: a minute or so of a phone's work to lose at most. */
        const val CHUNKS = 10
    }
}
