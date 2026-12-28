package tennis.engine.toss

import tennis.engine.dsp.PolyFit
import tennis.engine.events.Events
import tennis.engine.metrics.Stats
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import tennis.engine.pose.Stature
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

/**
 * The tossed ball's arc: port of `tennis/ball.py` from the detections on. Its comments carry the
 * evidence for every constant here; read them before moving one. The night detector
 * (`detect_bright`) is opt-in on the desktop and is not here.
 *
 * Torso is the real one, so the one band that is denominated in it is converted, as in
 * [Events.DESKTOP_TORSO].
 */
object Toss {
    const val GRAVITY = 9.81
    /** `PLAUSIBLE_TORSO_M` = 0.30 to 0.50 of the desktop's torso. */
    val PLAUSIBLE_TORSO_M = 0.30 / Events.DESKTOP_TORSO..0.50 / Events.DESKTOP_TORSO

    /** Seconds before contact to start looking: `toss.py --before`. */
    const val BEFORE_S = 1.6

    private const val MAX_RESIDUAL_PX = 25.0
    private const val MIN_APEX_M = 0.15
    private const val MAX_APEX_M = 2.5
    private const val LEFT_FRAME_PX = 25.0
    private const val LEFT_FRAME_TRAVEL = 3.0
    private const val LEFT_FRAME_NEAR_PX = 40.0
    private const val MIN_RISE_POINTS = 6
    private const val STATIC_PX = 4.0
    private const val STATIC_FRAC = 0.5
    private const val STATIC_MIN_FRAMES = 10
    private const val ARC_TOL = 25.0
    private const val SEED_X_MAD = 6.0
    private const val SEED_X_FLOOR = 30.0
    private const val MAX_STEP_PX_PER_S = 1800.0
    private const val APEX_SLACK_FRAMES = 5.0
    private const val FILL_SCALE_TOL = 0.35
    private const val SLOWED = 1.2

    class Track(val frames: IntArray, val x: DoubleArray, val y: DoubleArray) {
        val n get() = frames.size
        fun at(keep: List<Int>) = Track(IntArray(keep.size) { frames[keep[it]] }, DoubleArray(keep.size) { x[keep[it]] }, DoubleArray(keep.size) { y[keep[it]] })
    }

    /** Lengths are in torsos, the ball's place against the middle of the body, + to the right of the picture. */
    class Measured(
        val serve: Int,
        val apexFrame: Double = Double.NaN,
        val apexHeight: Double = Double.NaN,
        val apexHeightM: Double = Double.NaN,
        val apexX: Double = Double.NaN,
        val xAtContact: Double = Double.NaN,
        val riseTime: Double = Double.NaN,
        val pxPerM: Double = Double.NaN,
        val nPoints: Int = 0,
        val residual: Double = Double.NaN,
        val rejected: String = "",
    ) {
        internal fun but(rejected: String = this.rejected, pxPerM: Double = this.pxPerM) = Measured(
            serve, apexFrame, apexHeight, apexHeightM, apexX, xAtContact, riseTime, pxPerM, nPoints, residual, rejected)
    }

    /** What was seen of one serve's toss, by each detector, and where the player was at contact. */
    class Seen(val serve: Int, val contact: Int, val torso: Double, val midline: Double, val tracks: Map<String, Track>)

    /** [bodyScale] is px/m by the player's height, null when they gave none; [byHeight] when [scale] is that one. */
    class Resolved(val results: List<Measured>, val detectors: Map<Int, String>, val scale: Double?,
                   val bodyScale: Double? = null, val byHeight: Boolean = false)

    class Body(val torso: Double, val midline: Double, val shoulderY: Double)

    /** What `toss.py` takes from the pose at contact; null when it skips the serve. */
    fun body(t: PoseTrack, contact: Int, rightHanded: Boolean): Body? {
        val i = contact - t.startFrame
        if (i !in 0 until t.nFrames) return null
        val wrist = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        val shoulders = listOf(Landmark.L_SHOULDER, Landmark.R_SHOULDER)
        fun mean(v: List<Double>) = v.filter { it.isFinite() }.average()
        val y = mean(shoulders.map { t.y(i, it) })
        val x = mean((shoulders + Landmark.L_HIP + Landmark.R_HIP).map { t.x(i, it) })
        val torso = Events.nanMedian(t.torsoLength())
        if (!y.isFinite() || !x.isFinite() || !torso.isFinite() || !t.x(i, wrist).isFinite() || !t.y(i, wrist).isFinite()) return null
        return Body(torso, x, y)
    }

    /** How long before contact the hitting hand is still behind the head. */
    private const val UPSWING_S = 0.12

    /**
     * The hand comes towards it as it goes up to the ball. Not after: it is at full reach by then
     * and crosses back over the body, which read a toss a torso in front as one behind.
     */
    fun netward(serves: List<Pair<PoseTrack, Int>>, rightHanded: Boolean): Int {
        val wrist = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        val went = serves.mapNotNull { (t, contact) ->
            val i = contact - t.startFrame
            val j = i - Math.rint(UPSWING_S * t.fps).toInt()
            if (j < 0 || i >= t.nFrames) null else (t.x(i, wrist) - t.x(j, wrist)).takeIf { it.isFinite() }
        }
        val right = went.count { it > 0 }; val left = went.count { it < 0 }
        return if (right >= 3 * left && right > 0) 1 else if (left >= 3 * right && left > 0) -1 else 0
    }

    /**
     * The numbers a player can use, by [tennis.engine.metrics.Metrics] id. [metres] is whether the
     * session's scale is believable; [netward] as above, for a side view.
     */
    fun values(m: Measured, metres: Boolean, angle: String, netward: Int): Map<String, Double> = buildMap {
        if (m.rejected.isNotEmpty()) return@buildMap
        if (metres) put("toss_height", m.apexHeightM)
        if (angle == "rear") put("toss_side", m.xAtContact)
        else if (angle == "side" && netward != 0) put("toss_forward", m.xAtContact * netward)
    }

    /** Every yellow blob considered, then the ones that sit still left out: `detect_colour_both`. */
    fun coloured(cands: List<BallPixels.Blob>, nFrames: Int): Pair<Track, Track> {
        val still = stationary(cands, nFrames)
        return bestPerFrame(cands) to bestPerFrame(cands.filterIndexed { i, _ -> !still[i] })
    }

    internal fun bestPerFrame(cands: List<BallPixels.Blob>): Track {
        val best = sortedMapOf<Int, BallPixels.Blob>()
        for (c in cands) best[c.frame].let { if (it == null || c.score > it.score) best[c.frame] = c }
        return track(best.values)
    }

    fun track(blobs: Collection<BallPixels.Blob>) = blobs.toList().let { b ->
        Track(IntArray(b.size) { b[it].frame }, DoubleArray(b.size) { b[it].x }, DoubleArray(b.size) { b[it].y })
    }

    private fun stationary(c: List<BallPixels.Blob>, nFrames: Int): BooleanArray {
        if (nFrames < STATIC_MIN_FRAMES) return BooleanArray(c.size)
        val need = STATIC_FRAC * nFrames
        // Leaves in the sun give hundreds of blobs a picture, so only near squares are looked in.
        fun square(v: Double) = Math.floor(v / STATIC_PX).toLong()
        val at = c.groupBy { square(it.y) * 100_000 + square(it.x) }
        return BooleanArray(c.size) { i ->
            val f = HashSet<Int>()
            for (dy in -1..1) for (dx in -1..1) at[(square(c[i].y) + dy) * 100_000 + square(c[i].x) + dx]
                ?.forEach { if (hypot(it.x - c[i].x, it.y - c[i].y) <= STATIC_PX) f.add(it.frame) }
            f.size >= need
        }
    }

    /** `_reject_outliers`: the longest believable run, grown across the apex along its own curve. */
    fun cleaned(t: Track, fps: Double): Track {
        if (t.n < 3) return t
        val maxStep = MAX_STEP_PX_PER_S / fps
        val runs = arrayListOf(arrayListOf(0))
        for (i in 1 until t.n) {
            val step = hypot(t.x[i] - t.x[i - 1], t.y[i] - t.y[i - 1])
            if (step <= maxStep * max(1, t.frames[i] - t.frames[i - 1])) runs.last().add(i) else runs.add(arrayListOf(i))
        }
        var keep: List<Int> = runs.maxByOrNull { it.size }!!
        if (keep.size >= 4) {
            val med = Stats.median(DoubleArray(keep.size) { t.x[keep[it]] })
            val mad = Stats.median(DoubleArray(keep.size) { abs(t.x[keep[it]] - med) }).let { if (it == 0.0) 1.0 else it }
            keep.filter { abs(t.x[it] - med) <= max(SEED_X_MAD * mad, SEED_X_FLOOR) }.let { if (it.size >= 4) keep = it }
        }
        if (keep.size >= 4) {
            val c = PolyFit.polyfit(DoubleArray(keep.size) { t.frames[keep[it]].toDouble() }, DoubleArray(keep.size) { t.y[keep[it]] }, 2)
            val apex = if (c[0] > 0) -c[1] / (2 * c[0]) else Double.NaN
            if (apex < t.frames[keep.first()] || apex > t.frames[keep.last()]) {
                val grown = (0 until t.n).filter { abs(PolyFit.evalPoly(c, t.frames[it].toDouble()) - t.y[it]) <= ARC_TOL }
                if (grown.size > keep.size) keep = grown
            }
        }
        return t.at(keep)
    }

    /** `_fit_parabola`: coefficients highest power first or null, and the points that stayed. */
    private fun parabola(f: DoubleArray, y: DoubleArray, fixedA: Double?): Pair<DoubleArray?, List<Int>> {
        var idx = f.indices.toList()
        var coef: DoubleArray? = null
        repeat(3) {
            if (idx.size < (if (fixedA == null) 4 else 3)) return null to idx
            val ff = DoubleArray(idx.size) { f[idx[it]] }
            val yy = DoubleArray(idx.size) { y[idx[it]] }
            val c = if (fixedA == null) PolyFit.polyfit(ff, yy, 2) else {
                val line = PolyFit.polyfit(ff, DoubleArray(ff.size) { yy[it] - fixedA * ff[it] * ff[it] }, 1)
                doubleArrayOf(fixedA, line[0], line[1])
            }
            coef = c
            val r = DoubleArray(ff.size) { yy[it] - PolyFit.evalPoly(c, ff[it]) }
            val mean = r.average()
            val s = sqrt(r.sumOf { (it - mean) * (it - mean) } / r.size)
            if (s < 1e-6) return c to idx
            val keep = idx.filterIndexed { i, _ -> abs(r[i]) <= 2.5 * s }
            if (keep.size == idx.size) return c to idx
            idx = keep
        }
        return coef to idx
    }

    /** Frame numbers run into the thousands; the curve is fitted around contact so the squares stay small. */
    private class Arc(t: Track, contact: Int) {
        private val pre = t.frames.indices.filter { t.frames[it] <= contact - 1 }
        val f = DoubleArray(pre.size) { (t.frames[pre[it]] - contact).toDouble() }
        val x = DoubleArray(pre.size) { t.x[pre[it]] }
        val y = DoubleArray(pre.size) { t.y[pre[it]] }
    }

    /** `measure`: one arc, in torsos and in metres. [scale] pins gravity once the session has shown it. */
    fun measure(t: Track, serve: Int, contact: Int, fps: Double, torso: Double, midline: Double, scale: Double? = null): Measured {
        fun no(why: String, residual: Double = Double.NaN, pxPerM: Double = Double.NaN) =
            Measured(serve, nPoints = t.n, residual = residual, pxPerM = pxPerM, rejected = why)
        val arc = Arc(t, contact)
        if (arc.f.size < 5) return no("too-few-points(${arc.f.size})")
        val (coef, keep) = parabola(arc.f, arc.y, scale?.let { it * GRAVITY / (2 * fps * fps) })
        if (coef == null || coef[0] <= 0) return no("not-a-toss-arc")
        if (keep.size < 5) return no("too-few-inliers(${keep.size})")
        val f = DoubleArray(keep.size) { arc.f[keep[it]] }
        val x = DoubleArray(keep.size) { arc.x[keep[it]] }
        val y = DoubleArray(keep.size) { arc.y[keep[it]] }

        val resid = sqrt(f.indices.sumOf { (PolyFit.evalPoly(coef, f[it]) - y[it]).let { d -> d * d } } / f.size)
        val apexF = -coef[1] / (2 * coef[0])
        val apexY = PolyFit.evalPoly(coef, apexF)
        val pxPerM = 2 * coef[0] * fps * fps / GRAVITY
        val slack = if (scale == null) 0.0 else APEX_SLACK_FRAMES
        if (apexF < f.first() - slack || apexF > f.last() + slack) {
            val rising = 2 * coef[0] * (apexF - f.last())
            val near = max(LEFT_FRAME_NEAR_PX, LEFT_FRAME_TRAVEL * rising)
            val lastY = y.last()
            return if (apexF > f.last() && (lastY <= LEFT_FRAME_PX || (apexY < 0 && lastY <= near)) &&
                f.size >= MIN_RISE_POINTS && resid <= MAX_RESIDUAL_PX)
                no("left-frame-top", resid, if (pxPerM > 20 && pxPerM < 4000) pxPerM else Double.NaN)
            else no("apex-extrapolated", resid)
        }
        if (pxPerM <= 20 || pxPerM >= 4000) return no("implausible-scale(${Math.rint(pxPerM).toInt()}px/m)", resid)
        if (resid > MAX_RESIDUAL_PX) return no("poor-fit(${Math.rint(resid).toInt()}px)", resid)

        val rise = coef[2] - apexY          // the curve at contact, which is frame 0 here
        val apexM = rise / pxPerM
        if (apexM <= MIN_APEX_M || apexM >= MAX_APEX_M) return no("implausible-height(%.1fm)".format(java.util.Locale.ROOT, apexM), resid)
        if (apexF < f.first()) return no("apex-before-first-sighting", resid)
        val line = PolyFit.polyfit(f, x, 1)
        return Measured(serve, apexF + contact, rise / torso, apexM, (PolyFit.evalPoly(line, apexF) - midline) / torso,
            (line[1] - midline) / torso, (apexF - f.first()) / fps, pxPerM, f.size, resid)
    }

    /** The px/m this one arc falls at, fitted freely; null when too short. */
    private fun ownScale(t: Track, contact: Int, fps: Double): Double? {
        val a = Arc(t, contact)
        if (a.f.size < MIN_RISE_POINTS) return null
        return parabola(a.f, a.y, null).first?.let { 2 * it[0] * fps * fps / GRAVITY }
    }

    /** Does this arc, fitted freely, fall at the session's gravity? */
    private fun fallsAt(t: Track, contact: Int, fps: Double, scale: Double): Boolean =
        ownScale(t, contact, fps)?.let { abs(it / scale - 1) <= FILL_SCALE_TOL } == true

    /** False too when there is nothing to check with: `scale_ok`. */
    private fun scaleOk(torsoPx: Double, scale: Double?) =
        scale != null && scale.isFinite() && scale > 0 && torsoPx.isFinite() && torsoPx > 0 && torsoPx / scale in PLAUSIBLE_TORSO_M

    /**
     * Colour first, where `ball.INCUMBENTS` has motion first so that its old numbers stand. The
     * phone has none, and colour sees the ball through the top of the toss, where nothing moves.
     */
    private val INCUMBENTS = listOf("colour", "motion")

    private fun firstMeasured(per: List<Pair<String, List<Measured>>>): Pair<List<Measured>, Map<Int, String>> {
        val who = LinkedHashMap<Int, String>()
        val out = per[0].second.indices.map { i ->
            val hit = per.indexOfFirst { it.second[i].rejected.isEmpty() }
            per[max(0, hit)].second[i].also { who[it.serve] = if (hit < 0) "" else per[hit].first }
        }
        return out to who
    }

    /**
     * `resolve`: every serve's toss at one scale for the session. "colour" and "motion" are always
     * believed first; any other detector may only fill in a serve they lost, or rescue a session
     * they have no believable scale for. [slowed] is how many times slower than life the video is.
     * [bodyScale] (`Stature`), when there is one, judges every scale in place of the torso, and is
     * the session's when the tosses give none it can agree with. Not in slow motion, where a metre
     * would be right and a second would not.
     */
    fun resolve(seen: List<Seen>, fps: Double, slowed: Double = 1.0, bodyScale: Double? = null): Resolved {
        if (seen.isEmpty()) return Resolved(emptyList(), emptyMap(), null, bodyScale)
        val torsoPx = seen.map { it.torso }.filter { it.isFinite() }.let { if (it.isEmpty()) Double.NaN else Stats.median(it.toDoubleArray()) }
        val names = seen.flatMap { it.tracks.keys }.distinct()
        val base = INCUMBENTS.filter { it in names }
        val fillers = names.filter { it !in INCUMBENTS }

        fun believable(scale: Double?) = if (bodyScale != null) Stature.agree(scale, bodyScale) else scaleOk(torsoPx, scale)
        fun fit(name: String, scale: Double?) = seen.map { measure(it.tracks.getValue(name), it.serve, it.contact, fps, it.torso, it.midline, scale) }
        fun clean(m: List<Measured>) = m.filter { it.rejected.isEmpty() && it.pxPerM.isFinite() }.map { it.pxPerM }
        fun gated(name: String, at: Double) = fit(name, at).zip(seen) { m, d ->
            if (m.rejected.isNotEmpty() || fallsAt(d.tracks.getValue(name), d.contact, fps, at)) m else m.but(rejected = "not-falling-at-session-scale")
        }
        fun median(v: List<Double>) = Stats.median(v.toDoubleArray())

        val fits = base.flatMap { fit(it, null) }
        val good = clean(fits)
        var rise = if (good.isNotEmpty() || slowed > SLOWED) emptyList()
                   else fits.filter { it.rejected == "left-frame-top" && it.pxPerM.isFinite() }.map { it.pxPerM }
        var scale = if (good.size >= 3) median(good) else if (rise.isNotEmpty()) median(rise) else null
        // A scale off half an arc is rough: it has to agree with the player's size before anything uses it.
        if (scale != null && good.isEmpty() && torsoPx.isFinite() && !believable(scale)) scale = null

        var (results, who) = firstMeasured(base.map { it to fit(it, scale) })
        val nBase = results.count { it.rejected.isEmpty() }
        if (slowed <= SLOWED) {
            val s = scale
            if (good.size >= 3 && s != null && believable(s)) {
                val (r, filled) = firstMeasured(listOf("" to results) + fillers.map { it to gated(it, s) })
                results = r
                who = filled.mapValues { (i, n) -> n.ifEmpty { who.getValue(i) } }
            } else for (name in fillers) {
                val own = clean(fit(name, null))
                val at = if (own.size >= 3) median(own) else continue
                if (!believable(at)) continue
                val (got, by) = firstMeasured((base + fillers).map { it to gated(it, at) })
                if (got.count { it.rejected.isEmpty() } <= nBase) continue
                results = got; who = by; scale = at; rise = emptyList()
                break
            }
        }
        // With no scale of its own a session is measured arc by arc, each at its own.
        val now = scale ?: clean(results).let { if (it.isEmpty()) null else median(it) }
        val byHeight = bodyScale != null && slowed <= SLOWED && !believable(now)
        if (byHeight) {
            // Only a ball that falls at that scale is measured in it: pinned to a curve that is not
            // its own, it would come out at the wrong height.
            val (got, by) = firstMeasured((base + fillers).map { name ->
                name to fit(name, bodyScale).zip(seen) { m, d ->
                    if (m.rejected.isNotEmpty() || Stature.agree(ownScale(d.tracks.getValue(name), d.contact, fps), bodyScale)) m
                    else m.but(rejected = "not-falling-at-session-scale")
                }
            })
            results = got; who = by; scale = bodyScale; rise = emptyList()
        }
        if (scale == null || rise.isEmpty()) results = results.map { if (it.rejected == "left-frame-top") it.but(pxPerM = Double.NaN) else it }
        return Resolved(results, who, scale, bodyScale, byHeight)
    }

    /** The player's torso in metres by this session's scale, or null with no toss to take one from. */
    fun torsoM(r: Resolved, seen: List<Seen>): Double? {
        val ok = r.results.filter { it.rejected.isEmpty() }
        if (ok.isEmpty()) return null
        return Stats.median(seen.map { it.torso }.toDoubleArray()) / Stats.median(ok.map { it.pxPerM }.toDoubleArray())
    }

    /** Whether this session's metres mean anything: they have to give this player's size, or a person's when it is not known. */
    fun believable(r: Resolved, seen: List<Seen>): Boolean {
        if (r.byHeight) return true
        if (r.bodyScale == null) return torsoM(r, seen)?.let { it in PLAUSIBLE_TORSO_M } == true
        return Stature.agree(measuredAt(r), r.bodyScale)
    }

    /** The px/m the measured tosses were divided by, or null with none. */
    fun measuredAt(r: Resolved): Double? =
        r.results.filter { it.rejected.isEmpty() }.let { if (it.isEmpty()) null else Stats.median(it.map { m -> m.pxPerM }.toDoubleArray()) }
}
