package tennis.engine.video

import tennis.engine.metrics.Stats
import kotlin.math.abs

/**
 * Which frame number a decoded picture is.
 *
 * Everything downstream speaks in frame numbers, as the desktop does, and ffmpeg counts pictures
 * in the order they are shown. A container lists them in the order they are stored, which differs
 * as soon as there are B-frames, so the number is looked up from the presentation times.
 */
class FrameIndex(ptsUs: LongArray) {
    private val pts = ptsUs.sortedArray()
    val count: Int get() = pts.size
    val firstUs: Long get() = pts.firstOrNull() ?: 0L

    /** Average rate over the clip, the desktop's `avg_frame_rate`. 0 when there is no telling. */
    val fps: Double =
        if (pts.size < 2 || pts.last() == pts.first()) 0.0
        else (pts.size - 1) * 1e6 / (pts.last() - pts.first())

    /**
     * True when frames are not evenly spaced. Phones do this in low light, and every speed here
     * assumes a rate, so the caller has to be able to say so.
     */
    val variableRate: Boolean = run {
        if (pts.size < 10) return@run false
        val d = DoubleArray(pts.size - 1) { (pts[it + 1] - pts[it]).toDouble() }
        val med = Stats.median(d)
        med > 0 && Stats.percentile(DoubleArray(d.size) { abs(d[it] - med) / med }, 95.0) > 0.20
    }

    fun ptsOf(frame: Int): Long = pts[frame.coerceIn(0, pts.size - 1)]

    /** [seconds] after the first picture, in pictures and parts of one, also where they are uneven. */
    fun placeAt(seconds: Double): Double {
        val us = firstUs + seconds * 1e6
        if (us <= pts.first() || count < 2) return (us - pts.first()) * fps / 1e6
        if (us >= pts.last()) return count - 1 + (us - pts.last()) * fps / 1e6
        val i = pts.binarySearch(us.toLong()).let { if (it >= 0) it else -it - 2 }.coerceIn(0, count - 2)
        return i + (us - pts[i]) / (pts[i + 1] - pts[i]).coerceAtLeast(1)
    }

    /** The frame shown at [us], or the nearest one: decoders may round a timestamp. */
    fun frameAt(us: Long): Int {
        val i = pts.binarySearch(us)
        if (i >= 0) return i
        val hi = (-i - 1).coerceAtMost(pts.size - 1)
        val lo = (hi - 1).coerceAtLeast(0)
        return if (us - pts[lo] <= pts[hi] - us) lo else hi
    }
}
