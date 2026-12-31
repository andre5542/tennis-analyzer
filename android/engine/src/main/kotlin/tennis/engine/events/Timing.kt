package tennis.engine.events

import tennis.engine.dsp.PolyFit
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Port of `tennis/timing.py`: how long after the strike its sound sits in this video, read off the
 * tossed ball. In the air the ball can only follow one curve, and the racket ends that curve, so
 * contact lies between the last picture with the ball on it and the next. A video's serves share one
 * delay, and vote on it. The Python module carries the reasons behind every number here.
 */
object Timing {
    private const val GRAVITY = 9.81

    /** What the sound is late by when the ball cannot say: the time it takes to cross 3 to 5 m. */
    const val DEFAULT_S = 0.010

    /** How far from the sound contact is looked for: before it, and after. */
    const val EARLIEST_S = 0.40
    const val LATEST_S = 0.12
    const val BEFORE_S = 1.1

    /** A torso in metres, in this port's true torso: see [Events.DESKTOP_TORSO]. */
    private const val TORSO_M = 0.40 / Events.DESKTOP_TORSO
    private val SCALE_RANGE = 0.6 to 1.7
    private const val CURVES = 6
    private const val TOL_M = 0.06
    private const val MIN_TOL_PX = 3.0
    private const val SEED_S = 0.08
    private const val MIN_ON_S = 0.16
    const val MIN_ON = 5
    private const val MAX_GAP_S = 0.05
    private const val MAX_DRIFT = 3.0
    private const val MAX_FALL = 7.0
    private const val RISING = 1.5
    private const val STILL_M = 0.03
    private const val STILL_FRAC = 0.4
    private const val MIN_MOVE_M = 0.25
    private const val REACH_M = 1.15

    /** Serves looked at for it: a dozen settle it to a few milliseconds. */
    const val MAX_SERVES = 12

    /** Where one toss stopped: on its curve at [frame], gone from it at the next. */
    data class End(val frame: Int, val n: Int, val x: Double, val y: Double)

    private class Curve(val x: DoubleArray, val y: DoubleArray) {
        fun x(t: Int) = PolyFit.evalPoly(x, t.toDouble())
        fun y(t: Int) = PolyFit.evalPoly(y, t.toDouble())

        /** Index of the sighting nearest the curve in each frame, or -1. */
        fun nearest(sightings: List<List<DoubleArray>>, tol: Double) = IntArray(sightings.size) { t ->
            val i = sightings[t].indices.minByOrNull { off(sightings[t][it], t) } ?: -1
            if (i >= 0 && off(sightings[t][i], t) <= tol) i else -1
        }

        private fun off(p: DoubleArray, t: Int) = hypot(p[0] - x(t), p[1] - y(t))
    }

    /** [sightings] without what stays in one place, like a ball stuck in the fence. */
    private fun moving(sightings: List<List<DoubleArray>>, px: Double): List<List<DoubleArray>> {
        val need = STILL_FRAC * sightings.size
        return sightings.map { here ->
            here.filter { p ->
                sightings.count { all -> all.any { hypot(it[0] - p[0], it[1] - p[1]) <= px } } < need
            }
        }
    }

    /** Where to look for one serve's ball: frames [first] until [last], rows above [rows]. */
    class Window(val first: Int, val last: Int, val rows: Int, val hand: List<DoubleArray>, val torso: Double)

    /** [heard] is when this serve's sound came, in pictures and parts of one; null when it cannot be told. */
    fun window(track: PoseTrack, heard: Double, rightHanded: Boolean): Window? {
        val fps = track.fps
        val first = max(max(0, track.startFrame), (heard - (EARLIEST_S + BEFORE_S) * fps).toInt())
        val last = min(track.startFrame + track.nFrames, (heard + LATEST_S * fps).toInt() + 5)
        if (last - first <= MIN_ON) return null
        val at = (first until last).map { it - track.startFrame }
        // Under the shoulders are the court, the basket and every loose ball.
        val rows = Events.nanMedian(at.flatMap { listOf(track.y(it, Landmark.L_SHOULDER), track.y(it, Landmark.R_SHOULDER)) }.toDoubleArray())
        if (!rows.isFinite() || rows < 8) return null
        val wrist = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        return Window(first, last, rows.toInt(), at.map { doubleArrayOf(track.x(it, wrist), track.y(it, wrist)) },
            Events.nanMedian(track.torsoLength()))
    }

    /** Things a picture may offer as the ball, by each way of looking. */
    const val MAX_SIGHTINGS = 12

    /**
     * The last picture with the tossed ball on its curve, or null. `sightings[k]` are the (x, y) of
     * everything that may be the ball in frame `first + k`; [hand] is the hitting wrist in the same
     * frames, NaN where it was not seen.
     */
    fun tossEnd(
        sightings: List<List<DoubleArray>>,
        first: Int,
        fps: Double,
        hand: List<DoubleArray>,
        torso: Double,
        height: Int,
    ): End? {
        val n = sightings.size
        val ppm = torso / TORSO_M
        if (n < MIN_ON || !ppm.isFinite() || ppm <= 0) return null
        val tol = max(MIN_TOL_PX, TOL_M * ppm)
        val pts = moving(sightings, max(MIN_TOL_PX, STILL_M * ppm))
        if (pts.sumOf { it.size } < MIN_ON) return null
        val lo = GRAVITY * ppm * SCALE_RANGE.first / (2 * fps * fps)
        val hi = GRAVITY * ppm * SCALE_RANGE.second / (2 * fps * fps)

        var curve = seed(pts, fps, ppm, tol, lo, hi) ?: return null
        var on = curve.nearest(pts, 2 * tol)
        repeat(4) {
            val got = on.indices.filter { on[it] >= 0 }
            if (got.size < MIN_ON) return null
            curve = fit(got, got.map { pts[it][on[it]] }, lo, hi)
            on = curve.nearest(pts, tol)
        }

        // One unbroken flight: over short gaps, and over any that is above the picture.
        val got = on.indices.filter { on[it] >= 0 }
        if (got.size < MIN_ON) return null
        val gap = max(1, Math.rint(MAX_GAP_S * fps).toInt())
        val runs = mutableListOf(mutableListOf(got[0]))
        for ((a, b) in got.zipWithNext()) {
            if ((a + 1 until b).count { curve.y(it) >= 0 } > gap) runs += mutableListOf<Int>()
            runs.last() += b
        }
        val run = runs.maxBy { it.size }
        if (run.size < max(MIN_ON.toDouble(), MIN_ON_S * fps)) return null
        val ys = run.map { curve.y(it) }
        if (ys.max() - ys.min() < MIN_MOVE_M * ppm) return null

        val e = run.last()
        val x = curve.x(e)
        val y = curve.y(e)
        // The window has to go on after it, or nothing says that the flight stopped.
        if (e >= n - 1 - gap || y < 0 || y >= height) return null
        if (2 * curve.y[0] * e + curve.y[1] < -RISING * ppm / fps) return null
        val reach = hypot(x - hand[e][0], y - hand[e][1])
        return if (reach <= REACH_M * ppm) End(first + e, run.size, x, y) else null
    }

    /** The curve through two sightings that the most pictures have something on. */
    private fun seed(
        pts: List<List<DoubleArray>>,
        fps: Double,
        ppm: Double,
        tol: Double,
        lo: Double,
        hi: Double,
    ): Curve? {
        val step = max(2, Math.rint(SEED_S * fps).toInt())
        val curves = DoubleArray(CURVES) { lo * (hi / lo).pow(it / (CURVES - 1.0)) }
        val near = Array(pts.size) { ArrayList<DoubleArray>(8) }
        var best = 0
        var found: Curve? = null
        for (k in 0 until pts.size - step) for (p in pts[k]) for (q in pts[k + step]) {
            val vx = (q[0] - p[0]) / step
            val vy = (q[1] - p[1]) / step
            if (abs(vx) > MAX_DRIFT * ppm / fps || abs(vy) > MAX_FALL * ppm / fps) continue
            // What is beside the line first: that is the same for every curvature.
            var most = 0
            for (t in pts.indices) {
                near[t].clear()
                val x = p[0] + vx * (t - k)
                for (s in pts[t]) if (abs(s[0] - x) <= 2 * tol) near[t] += s
                if (near[t].isNotEmpty()) most++
            }
            if (most <= best) continue
            for (a in curves) {
                val m = pts.indices.count { t ->
                    val dt = t - k
                    near[t].any {
                        hypot(it[0] - p[0] - vx * dt, it[1] - p[1] - vy * dt - a * dt * (dt - step)) <= 2 * tol
                    }
                }
                if (m > best) {
                    best = m
                    found = Curve(
                        doubleArrayOf(vx, p[0] - vx * k),
                        doubleArrayOf(a, vy - a * (2 * k + step), p[1] - vy * k + a * k * (k + step)),
                    )
                }
            }
        }
        return found.takeIf { best >= MIN_ON }
    }

    private fun fit(at: List<Int>, xy: List<DoubleArray>, lo: Double, hi: Double): Curve {
        val t = DoubleArray(at.size) { at[it].toDouble() }
        val y = DoubleArray(at.size) { xy[it][1] }
        var cy = PolyFit.polyfit(t, y, 2)
        if (cy[0] < lo || cy[0] > hi) {
            val a = cy[0].coerceIn(lo, hi)
            val line = PolyFit.polyfit(t, DoubleArray(t.size) { y[it] - a * t[it] * t[it] }, 1)
            cy = doubleArrayOf(a, line[0], line[1])
        }
        return Curve(PolyFit.polyfit(t, DoubleArray(at.size) { xy[it][0] }, 1), cy)
    }

    /** [serves] of the [of] tosses that could be followed agree on it; 0 when it is the usual one. */
    data class Delay(val seconds: Double, val serves: Int = 0, val of: Int = 0)

    private const val FEW = 3
    private val ORDINARY_S = -0.03..0.08
    private const val SLACK = 0.15

    /**
     * The delay most serves can share. [ends] holds (when the strike was heard, in pictures and parts
     * of one, the last picture with the ball on its curve). A vote and not a mean: a ball lost early
     * says a delay that is too long by any amount, and two serves that lost it do not lose it alike.
     */
    fun agree(ends: List<Pair<Double, Int>>, fps: Double): Delay {
        val usual = Delay(DEFAULT_S, 0, ends.size)
        if (ends.isEmpty()) return usual
        val lo = ends.map { (a, e) -> a - e - 1 - SLACK }
        val hi = ends.map { (a, e) -> a - e + SLACK }
        val edges = (lo + hi).distinct().sorted()
        val votes = edges.zipWithNext { a, b ->
            val mid = (a + b) / 2
            lo.indices.count { mid in lo[it]..hi[it] }
        }
        val top = votes.max()
        // Of several as good, the shortest: losing the ball only ever adds to it.
        val i = votes.indexOf(top)
        var j = i
        while (j + 1 < votes.size && votes[j + 1] == top) j++
        val a = edges[i] / fps
        val b = edges[j + 1] / fps
        if (top >= FEW && 2 * top >= ends.size) return Delay((a + b) / 2, top, ends.size)
        // The usual delay, moved no further than these serves insist on.
        val d = min(max(DEFAULT_S, a), b)
        return if (top == ends.size && d in ORDINARY_S) Delay(d, top, ends.size) else usual
    }

    /** Which of [n] serves to look at: all of them, or [MAX_SERVES] spread over the video. */
    fun spread(n: Int): List<Int> =
        if (n <= MAX_SERVES) (0 until n).toList()
        else (0 until MAX_SERVES).map { Math.rint(it * (n - 1.0) / (MAX_SERVES - 1)).toInt() }
}
