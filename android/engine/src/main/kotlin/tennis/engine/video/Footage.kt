package tennis.engine.video

import tennis.engine.metrics.Stats
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** One small grey picture, [w] x [h]. */
class Gray(val w: Int, val h: Int, val px: DoubleArray)

/** Slow motion made by showing each picture several times: `videoio.duplicate_factor`. */
object Repeats {
    /** `videoio.DUP_MAX_DIFF`, measured there: a repeated picture stays under 3, a new one is over 42. */
    const val MAX_DIFF = 12.0

    /** The desktop looks at a still 160 square; the size matters, because a share of the pixels is counted. */
    const val SIDE = 160

    /**
     * How many times each picture is shown; 1 for ordinary video. [windows] are runs of consecutive
     * frames. Unlike the desktop's, which is pointed at a moving player by hand, these can hold an
     * empty court, where every picture is like the last one: so the repeats must also be regular.
     */
    fun factor(windows: List<List<Gray>>): Int {
        val runs = ArrayList<Int>()
        for (frames in windows) {
            var run = 1
            val here = ArrayList<Int>()
            for (i in 1 until frames.size) {
                val d = DoubleArray(frames[i].px.size) { abs(frames[i].px[it] - frames[i - 1].px[it]) }
                if (Stats.percentile(d, 99.9) < MAX_DIFF) run++ else { here.add(run); run = 1 }
            }
            // The first and last runs are cut by the window's own edges.
            runs.addAll(here.drop(1))
        }
        if (runs.size < 6) return 1
        val usual = Stats.median(DoubleArray(runs.size) { runs[it].toDouble() }).roundToInt()
        return if (usual >= 2 && runs.count { it == usual } >= 0.6 * runs.size) usual else 1
    }
}

/** Whether the camera itself moved, told from the background: most of a serve's picture is court, fence and sky. */
object CameraMotion {
    /** [dx], [dy] in pixels of the small picture; [matched] is the share of the background found again at all. */
    class Shift(val dx: Int, val dy: Int, val matched: Double) {
        val size get() = sqrt((dx * dx + dy * dy).toDouble())
    }

    private const val TILES_X = 8
    private const val TILES_Y = 8
    private const val REACH = 8
    /** Grey levels of variation a tile needs before a shift can be read off it. Sky has 1 or 2. */
    private const val TEXTURE = 6.0
    /** Below this correlation the tile is showing something else now. */
    private const val SAME = 0.6

    /** From [a] to [b], or null when there is nothing in the picture to go by. */
    fun between(a: Gray, b: Gray): Shift? {
        val tw = (a.w - 2 * REACH) / TILES_X
        val th = (a.h - 2 * REACH) / TILES_Y
        val xs = ArrayList<Double>(); val ys = ArrayList<Double>()
        var looked = 0
        for (ty in 0 until TILES_Y) for (tx in 0 until TILES_X) {
            val x0 = REACH + tx * tw; val y0 = REACH + ty * th
            if (spread(a, x0, y0, tw, th) < TEXTURE) continue
            looked++
            var best = -1.0; var bx = 0; var by = 0
            // Nearest shifts first, so a tile that looks the same everywhere counts as not having moved.
            for ((dx, dy) in ORDER) {
                val c = alike(a, b, x0, y0, tw, th, dx, dy)
                if (c > best + 0.005) { best = c; bx = dx; by = dy }
            }
            if (best >= SAME) { xs.add(bx.toDouble()); ys.add(by.toDouble()) }
        }
        if (looked < 6) return null
        if (xs.isEmpty()) return Shift(0, 0, 0.0)
        // The middle tile: the player and whoever walks past cover a few, never half.
        return Shift(Stats.median(xs.toDoubleArray()).roundToInt(), Stats.median(ys.toDoubleArray()).roundToInt(), xs.size.toDouble() / looked)
    }

    private val ORDER = (-REACH..REACH).flatMap { x -> (-REACH..REACH).map { x to it } }.sortedBy { it.first * it.first + it.second * it.second }

    private fun spread(g: Gray, x0: Int, y0: Int, w: Int, h: Int): Double {
        var s = 0.0; var s2 = 0.0
        for (y in y0 until y0 + h) for (x in x0 until x0 + w) { val v = g.px[y * g.w + x]; s += v; s2 += v * v }
        val n = (w * h).toDouble()
        return sqrt(max(0.0, s2 / n - (s / n) * (s / n)))
    }

    /** Correlation, so a cloud over the sun is not a movement. Every second pixel each way is enough. */
    private fun alike(a: Gray, b: Gray, x0: Int, y0: Int, w: Int, h: Int, dx: Int, dy: Int): Double {
        var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0; var n = 0
        for (y in y0 until y0 + h step 2) for (x in x0 until x0 + w step 2) {
            val p = a.px[y * a.w + x]; val q = b.px[(y + dy) * b.w + x + dx]
            sa += p; sb += q; saa += p * p; sbb += q * q; sab += p * q; n++
        }
        val va = saa - sa * sa / n; val vb = sbb - sb * sb / n
        return if (va <= 0 || vb <= 0) 0.0 else (sab - sa * sb / n) / sqrt(va * vb)
    }
}

/** What is wrong with a video as a measuring instrument. Numbers only; the app puts it in words. */
class Footage(
    val fps: Double,
    val unevenRate: Boolean,
    /** How many times slower than life it plays; 1 for real time. */
    val slowed: Double,
    /** The camera is held in a hand, or the tripod shakes. */
    val unsteady: Boolean,
    /** Seconds at which the camera stands somewhere else than before. */
    val movedAt: List<Double>,
) {
    companion object {
        /**
         * Pixels in a picture [WIDTH] wide. One is rounding, and wind in a fence; two is 12 pixels
         * of full HD, a tenth of a torso.
         */
        const val MOVED_PX = 2.0
        const val WIDTH = 320
        /** Under this share found again, the camera is looking at something else altogether. */
        const val MATCHED = 0.4

        fun moved(s: CameraMotion.Shift?) = s != null && (s.size >= MOVED_PX || s.matched < MATCHED)

        /**
         * [captureFps] is what the phone wrote about its own slow motion: pictures taken a second,
         * against pictures shown. It is the only sign of the kind that repeats nothing.
         */
        fun slowed(fps: Double, captureFps: Double, repeats: Int): Double {
            val byRate = if (captureFps > 0 && fps > 0) captureFps / fps else 1.0
            return max(if (byRate >= 1.5) byRate else 1.0, repeats.toDouble())
        }

        /**
         * [looks] are moments spread over the clip: their time, and a few pictures from about a
         * second there, first to last.
         */
        fun of(fps: Double, unevenRate: Boolean, captureFps: Double, repeats: Int, looks: List<Pair<Double, List<Gray>>>): Footage {
            val shaky = looks.count { (_, g) -> g.drop(1).any { moved(CameraMotion.between(g.first(), it)) } }
            val unsteady = looks.isNotEmpty() && shaky * 2 >= looks.size
            // A hand-held camera is somewhere else at every look; saying where each time helps nobody.
            val at = if (unsteady) emptyList() else looks.zipWithNext().filter { (a, b) ->
                moved(CameraMotion.between(a.second.last(), b.second.first()))
            }.map { it.second.first }
            return Footage(fps, unevenRate, slowed(fps, captureFps, repeats), unsteady, at)
        }
    }
}
