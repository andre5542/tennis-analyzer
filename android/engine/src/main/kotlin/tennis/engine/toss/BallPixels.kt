package tennis.engine.toss

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Where the ball may be in one picture, by the two ways of `tennis/ball.py`: hue, and movement
 * against the pictures before and after. They fail on different footage, which is why there are two; its module
 * docstring has the measurements. Pictures are packed ARGB, only the rows above the shoulders.
 *
 * The arithmetic is OpenCV's 8-bit arithmetic, step for step (`toss/pixels.json`). One known
 * difference: a blob inside a hole of another blob is looked at here, and skipped there.
 */
object BallPixels {
    private const val MIN_AREA = 8
    private const val MAX_AREA = 400
    private const val MIN_CIRCULARITY = 0.50
    private const val DIFF_THRESHOLD = 18
    private const val HUE_LO = 22; private const val HUE_HI = 48
    private const val MIN_SATURATION = 70
    private const val MIN_VALUE = 90

    class Blob(val frame: Int, val x: Double, val y: Double, val score: Double)

    private val SDIV = IntArray(256) { if (it == 0) 0 else Math.rint(255.0 * 4096 / it).toInt() }
    private val HDIV = IntArray(256) { if (it == 0) 0 else Math.rint(180.0 * 4096 / (6.0 * it)).toInt() }

    /** `cvtColor(BGR2HSV)` then `inRange`. */
    internal fun isBallColour(argb: Int): Boolean {
        val r = argb shr 16 and 0xff; val g = argb shr 8 and 0xff; val b = argb and 0xff
        // Hues 22 to 48 (yellow to green) all have blue as the least of the three. Sky does not.
        if (b >= r || b >= g) return false
        val v = max(r, g)
        if (v < MIN_VALUE) return false
        val diff = v - b
        if ((diff * SDIV[v] + 2048) shr 12 < MIN_SATURATION) return false
        val raw = if (v == r) g - b else b - r + 2 * diff
        return (raw * HDIV[diff] + 2048) shr 12 in HUE_LO..HUE_HI
    }

    /** Every yellow-green blob of ball size, round and big ones scoring highest. */
    fun coloured(frame: Int, px: IntArray, w: Int, h: Int): List<Blob> {
        val mask = BooleanArray(w * h) { isBallColour(px[it]) }
        return blobs(open(mask, w, h, 1, 1), w).filter { it.size in MIN_AREA + 1 until MAX_AREA }.map { b ->
            val bw = b.xs.max() - b.xs.min() + 1; val bh = b.ys.max() - b.ys.min() + 1
            Blob(frame, b.xs.average(), b.ys.average(), b.size * min(bw, bh).toDouble() / max(bw, bh))
        }
    }

    /** `cvtColor(BGR2GRAY)`. */
    fun gray(px: IntArray, out: IntArray = IntArray(px.size)): IntArray {
        for (i in px.indices) {
            val p = px[i]
            out[i] = ((p shr 16 and 0xff) * 9798 + (p shr 8 and 0xff) * 19235 + (p and 0xff) * 3735 + 16384) shr 15
        }
        return out
    }

    /**
     * The roundest thing in [now], picture [frame], that is in neither [before] nor [after]; or
     * null. `ball.detect` says why both: against one of them, a ball shows where it was as well.
     */
    fun moved(frame: Int, before: IntArray, now: IntArray, after: IntArray, w: Int, h: Int): Blob? =
        movers(frame, before, now, after, w, h).maxByOrNull { it.score }

    /** Everything ball-sized and round that did so. */
    fun movers(frame: Int, before: IntArray, now: IntArray, after: IntArray, w: Int, h: Int): List<Blob> {
        val mask = BooleanArray(w * h) { abs(now[it] - before[it]) > DIFF_THRESHOLD && abs(after[it] - now[it]) > DIFF_THRESHOLD }
        val out = ArrayList<Blob>()
        // `findContours` hands its shapes back last found first, which settles who wins a tie.
        for (b in blobs(open(mask, w, h, 1, 0), w).asReversed()) {
            val area = outlineArea(b)
            if (area <= MIN_AREA || area >= MAX_AREA) continue
            val (cx, cy, r) = enclosingCircle(b)
            val round = area / (Math.PI * r * r)
            if (r < 2 || round < MIN_CIRCULARITY) continue
            out += Blob(frame, cx, cy, round)
        }
        return out
    }

    /** Erode then dilate with a square reaching [back] pixels up-left and [ahead] down-right. */
    private fun open(m: BooleanArray, w: Int, h: Int, back: Int, ahead: Int): BooleanArray {
        val gone = BooleanArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            if (!m[y * w + x]) continue
            var all = true
            // Outside the picture counts as set, as OpenCV's default border does for an erosion.
            for (yy in max(0, y - back)..min(h - 1, y + ahead)) for (xx in max(0, x - back)..min(w - 1, x + ahead)) if (!m[yy * w + xx]) all = false
            gone[y * w + x] = all
        }
        val out = BooleanArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            if (!gone[y * w + x]) continue
            // Every pixel whose own square holds this one.
            for (yy in max(0, y - ahead)..min(h - 1, y + back)) for (xx in max(0, x - ahead)..min(w - 1, x + back)) out[yy * w + xx] = true
        }
        return out
    }

    private class Shape(val xs: IntArray, val ys: IntArray) { val size get() = xs.size }

    /** Connected pixels, corners counting as touching. */
    private fun blobs(m: BooleanArray, w: Int): List<Shape> {
        val seen = BooleanArray(m.size)
        val out = ArrayList<Shape>()
        var queue = IntArray(256)
        for (s in m.indices) {
            if (!m[s] || seen[s]) continue
            seen[s] = true
            queue[0] = s
            var n = 1; var i = 0
            while (i < n) {
                val x = queue[i] % w; val y = queue[i] / w; i++
                for (yy in max(0, y - 1)..min(m.size / w - 1, y + 1)) for (xx in max(0, x - 1)..min(w - 1, x + 1)) {
                    val k = yy * w + xx
                    if (!m[k] || seen[k]) continue
                    seen[k] = true
                    if (n == queue.size) queue = queue.copyOf(n * 2)
                    queue[n++] = k
                }
            }
            out.add(Shape(IntArray(n) { queue[it] % w }, IntArray(n) { queue[it] / w }))
        }
        return out
    }

    /**
     * `contourArea` of the outer outline, which runs through pixel centres: a square of four set
     * pixels is worth 1, three of them half. Holes count as filled.
     */
    private fun outlineArea(s: Shape): Double {
        val x0 = s.xs.min() - 1; val y0 = s.ys.min() - 1
        val w = s.xs.max() - x0 + 2; val h = s.ys.max() - y0 + 2
        // Anything over twice the limit across cannot be a ball, and would cost a big fill.
        if (w.toLong() * h > 1_000_000) return Double.MAX_VALUE
        val set = BooleanArray(w * h)
        for (i in 0 until s.size) set[(s.ys[i] - y0) * w + s.xs[i] - x0] = true
        val outside = BooleanArray(w * h)
        val stack = IntArray(w * h)
        var n = 1
        outside[0] = true
        while (n > 0) {
            val k = stack[--n]
            val x = k % w; val y = k / w
            if (x > 0) k.minus(1).let { if (!set[it] && !outside[it]) { outside[it] = true; stack[n++] = it } }
            if (x < w - 1) k.plus(1).let { if (!set[it] && !outside[it]) { outside[it] = true; stack[n++] = it } }
            if (y > 0) k.minus(w).let { if (!set[it] && !outside[it]) { outside[it] = true; stack[n++] = it } }
            if (y < h - 1) k.plus(w).let { if (!set[it] && !outside[it]) { outside[it] = true; stack[n++] = it } }
        }
        var twice = 0
        for (y in 0 until h - 1) for (x in 0 until w - 1) {
            val k = y * w + x
            var c = 0
            if (!outside[k]) c++
            if (!outside[k + 1]) c++
            if (!outside[k + w]) c++
            if (!outside[k + w + 1]) c++
            if (c >= 3) twice += c - 2
        }
        return twice / 2.0
    }

    /** `minEnclosingCircle`: centre and radius. */
    private fun enclosingCircle(s: Shape): Triple<Double, Double, Double> {
        // The ends of each row are enough, and leave few points.
        val rows = HashMap<Int, IntArray>()
        for (i in 0 until s.size) rows.getOrPut(s.ys[i]) { intArrayOf(s.xs[i], s.xs[i]) }.let { it[0] = min(it[0], s.xs[i]); it[1] = max(it[1], s.xs[i]) }
        val p = rows.flatMap { (y, e) -> e.distinct().map { it.toDouble() to y.toDouble() } }
        var cx = p[0].first; var cy = p[0].second; var r = 0.0
        fun holds(q: Pair<Double, Double>) = hypot(q.first - cx, q.second - cy) <= r + 1e-7
        fun two(a: Pair<Double, Double>, b: Pair<Double, Double>) {
            cx = (a.first + b.first) / 2; cy = (a.second + b.second) / 2; r = hypot(a.first - cx, a.second - cy)
        }
        for (i in p.indices) {
            if (holds(p[i])) continue
            cx = p[i].first; cy = p[i].second; r = 0.0
            for (j in 0 until i) {
                if (holds(p[j])) continue
                two(p[i], p[j])
                for (k in 0 until j) {
                    if (holds(p[k])) continue
                    val bx = p[j].first - p[i].first; val by = p[j].second - p[i].second
                    val dx = p[k].first - p[i].first; val dy = p[k].second - p[i].second
                    val d = 2 * (bx * dy - by * dx)
                    if (abs(d) < 1e-9) continue
                    val ux = (dy * (bx * bx + by * by) - by * (dx * dx + dy * dy)) / d
                    val uy = (bx * (dx * dx + dy * dy) - dx * (bx * bx + by * by)) / d
                    cx = p[i].first + ux; cy = p[i].second + uy; r = sqrt(ux * ux + uy * uy)
                }
            }
        }
        return Triple(cx, cy, r)
    }
}
