package tennis.engine.pose

import tennis.engine.crop.CropBox
import tennis.engine.metrics.Stats
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Port of `pose._motion_roi`: where the player is in a window, from what moved in it.
 *
 * Fed one small grey frame at a time (the desktop uses 320 px wide), it keeps only the largest
 * change seen at each pixel, so a window of any length costs one frame of memory. Pose then runs
 * at full resolution inside the box: over the whole frame a player filling a third of it gives
 * mush, and the detector can settle on someone beyond the fence.
 */
class MotionRoi(private val w: Int, private val h: Int) {
    private val diff = DoubleArray(w * h)
    private var last: DoubleArray? = null

    fun add(gray: DoubleArray) {
        require(gray.size == w * h) { "expected ${w}x$h, got ${gray.size} pixels" }
        last?.let { p -> for (i in diff.indices) diff[i] = max(diff[i], abs(gray[i] - p[i])) }
        last = gray
    }

    /** The box in the small frame's pixels, grown by [pad] (`pose.ROI_PAD` says why so far); the whole frame when nothing moved. */
    fun box(pad: Double = PAD): CropBox {
        val thresh = max(12.0, Stats.percentile(diff, 99.0))
        var x0 = w; var x1 = -1; var y0 = h; var y1 = -1; var n = 0
        for (y in 0 until h) for (x in 0 until w) {
            if (diff[y * w + x] > thresh) {
                n++
                if (x < x0) x0 = x
                if (x > x1) x1 = x
                if (y < y0) y0 = y
                if (y > y1) y1 = y
            }
        }
        if (n < 20) return CropBox(0, 0, w, h)

        val cx = (x0 + x1) / 2.0
        val cy = (y0 + y1) / 2.0
        // A serve is tall and narrow: a portrait minimum keeps the racket arm at full reach inside.
        val bh = max((y1 - y0) * pad, 120.0)
        val bw = max((x1 - x0) * pad, bh * 0.55)
        return CropBox(
            max(0, (cx - bw / 2).toInt()), max(0, (cy - bh / 2).toInt()),
            min(w, (cx + bw / 2).toInt()), min(h, (cy + bh / 2).toInt()),
        )
    }

    companion object {
        const val WIDTH = 320
        const val PAD = 1.8

        /** Height of the small frame, even as the desktop's decode makes it. */
        fun heightFor(frameW: Int, frameH: Int): Int =
            Math.rint(frameH.toDouble() * WIDTH / frameW).toInt().let { it - it % 2 }

        /** The box scaled back to full-frame pixels, as `pose.analyse_windows` does. */
        fun toFrame(box: CropBox, frameW: Int, frameH: Int): CropBox {
            val s = frameW / WIDTH.toDouble()
            return CropBox(
                (box.x0 * s).toInt(), (box.y0 * s).toInt(),
                min(frameW, (box.x1 * s).toInt()), min(frameH, (box.y1 * s).toInt()),
            )
        }
    }
}
