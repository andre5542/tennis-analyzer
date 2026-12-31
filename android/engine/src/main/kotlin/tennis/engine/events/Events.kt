package tennis.engine.events

import tennis.engine.dsp.SavitzkyGolay
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Port of `tennis/events.py`: where the serve checkpoints fall in a pose
 * track. The Python module's docstrings carry the evidence behind every
 * constant and every definition (why trophy is anchored to the tossing arm,
 * why contact is audio-derived, why no gate may test the fault being
 * diagnosed); read them before changing a number here.
 */
object Events {
    val CHECKPOINTS = listOf("trophy", "racket_drop", "contact", "follow_through")

    /** Seconds, never frames: a physical delay. [Timing] measures the real one on each video. */
    const val DEFAULT_AUDIO_OFFSET_S = Timing.DEFAULT_S

    /**
     * This port measures the real one, so the two gates below that are denominated in torsos are
     * carried over by that ratio.
     */
    const val DESKTOP_TORSO = 0.683
    const val MIN_PEAK_SPEED = 8.0 * DESKTOP_TORSO
    const val MIN_CONTACT_VISIBILITY = 0.75
    const val TROPHY_ANGLE = 115.0
    const val EXTENSION_ANGLE = 165.0
    const val MAX_DROP_ANGLE = 90.0
    const val MIN_OVERHEAD_RISE = 0.70 * DESKTOP_TORSO
    const val OVERHEAD_WINDOW = 0.25
    const val TOSS_STILL_UP = 0.70
    val FOLLOW_THROUGH_WINDOW = 0.15 to 0.45

    /** Seconds before contact in which the racket can hang at its lowest. */
    val DROP_RANGE_S = 0.22 to 0.08

    /** Taken when the forearm shows no lowest point in there. */
    const val DROP_S = 0.14

    class ServeEvents(
        val serveIndex: Int,
        val contact: Int,
        val frames: MutableMap<String, Int> = LinkedHashMap(),
        var peakSpeed: Double = 0.0,
        var rejected: String = "",
        var shallowDrop: Boolean = false,
        var dropAngle: Double = Double.NaN,
        /** The frame of the deepest elbow fold, a little before `racket_drop`. */
        var fold: Int? = null,
    ) {
        fun ordered(): List<Pair<String, Int>> = CHECKPOINTS.mapNotNull { k -> frames[k]?.let { k to it } }
    }

    /** numpy's `np.interp` over the valid x-indices, constant beyond the ends, then SG(7, 2). */
    internal fun smooth(track: PoseTrack, lm: Int): Array<DoubleArray> {
        val n = track.nFrames
        val valid = (0 until n).filter { track.x(it, lm).isFinite() }
        if (valid.size < 9) return Array(n) { doubleArrayOf(Double.NaN, Double.NaN) }
        val filled = Array(n) { DoubleArray(2) }
        for (k in 0..1) {
            var j = 0
            for (i in 0 until n) {
                while (j + 1 < valid.size && valid[j + 1] <= i) j++
                val v0 = valid[j]
                filled[i][k] = when {
                    i <= valid.first() -> track.xy[valid.first()][lm][k]
                    i >= valid.last() -> track.xy[valid.last()][lm][k]
                    i == v0 -> track.xy[v0][lm][k]
                    else -> {
                        val v1 = valid[j + 1]
                        val a = track.xy[v0][lm][k]
                        val b = track.xy[v1][lm][k]
                        a + (b - a) * (i - v0).toDouble() / (v1 - v0)
                    }
                }
            }
        }
        return SavitzkyGolay.filter2D(filled, 7, 2)
    }

    /** Interior angle at the elbow in degrees; small == deeply flexed. */
    internal fun elbowAngle(sh: Array<DoubleArray>, el: Array<DoubleArray>, wr: Array<DoubleArray>): DoubleArray =
        DoubleArray(sh.size) { i ->
            val ax = sh[i][0] - el[i][0]
            val ay = sh[i][1] - el[i][1]
            val bx = wr[i][0] - el[i][0]
            val by = wr[i][1] - el[i][1]
            val na = sqrt(ax * ax + ay * ay) + 1e-6
            val nb = sqrt(bx * bx + by * by) + 1e-6
            val cos = ((ax * bx + ay * by) / (na * nb)).coerceIn(-1.0, 1.0)
            Math.toDegrees(acos(cos))
        }

    /** numpy `nanmedian`; NaN for an empty or all-NaN input. */
    internal fun nanMedian(a: DoubleArray, from: Int = 0, to: Int = a.size): Double {
        val v = (max(0, from) until min(to, a.size)).map { a[it] }.filter { it.isFinite() }.sorted()
        if (v.isEmpty()) return Double.NaN
        val m = v.size / 2
        return if (v.size % 2 == 1) v[m] else (v[m - 1] + v[m]) / 2
    }

    /** First index of the minimum ignoring NaN (`np.nanargmin`), or -1 if there is none. */
    private fun nanArgMin(a: DoubleArray, from: Int, to: Int): Int {
        var best = -1
        for (i in from until min(to, a.size)) {
            if (a[i].isNaN()) continue
            if (best < 0 || a[i] < a[best]) best = i
        }
        return best
    }

    private fun nanArgMax(a: DoubleArray, from: Int, to: Int): Int {
        var best = -1
        for (i in from until min(to, a.size)) {
            if (a[i].isNaN()) continue
            if (best < 0 || a[i] > a[best]) best = i
        }
        return best
    }

    /** Was the hitting hand ever over the head in this swing? A window, not a frame. */
    internal fun isOverhead(track: PoseTrack, contactI: Int, hitW: Int): Boolean {
        if (contactI !in 0 until track.nFrames) return false
        val torso = nanMedian(track.torsoLength())
        if (!torso.isFinite() || torso <= 1) return false
        // Python's round() is banker's; rint matches it.
        val w = Math.rint(OVERHEAD_WINDOW * track.fps).toInt()
        val lo = max(0, contactI - w)
        val hi = min(track.nFrames, contactI + w + 1)
        var best = Double.NaN
        for (t in lo until hi) {
            val rise = (track.y(t, Landmark.NOSE) - track.y(t, hitW)) / torso
            if (rise.isFinite() && (best.isNaN() || rise > best)) best = rise
        }
        return best.isFinite() && best >= MIN_OVERHEAD_RISE
    }

    private fun fmt(spec: String, v: Double) = String.format(Locale.ROOT, spec, v)

    fun detect(
        track: PoseTrack,
        audioFrame: Int,
        rightHanded: Boolean = true,
        audioOffset: Int? = null,
        audioOffsetS: Double = DEFAULT_AUDIO_OFFSET_S,
        minPeakSpeed: Double = MIN_PEAK_SPEED,
        trophyAngle: Double = TROPHY_ANGLE,
    ): ServeEvents {
        val fps = track.fps
        val start = track.startFrame
        val hitW = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        val hitE = if (rightHanded) Landmark.R_ELBOW else Landmark.L_ELBOW
        val hitS = if (rightHanded) Landmark.R_SHOULDER else Landmark.L_SHOULDER
        val tossW = if (rightHanded) Landmark.L_WRIST else Landmark.R_WRIST
        val tossS = if (rightHanded) Landmark.L_SHOULDER else Landmark.R_SHOULDER

        // A frame count wins if given; otherwise the physical delay converts at this video's own rate.
        val offset = audioOffset ?: Math.rint(audioOffsetS * fps).toInt()
        val ev = ServeEvents(serveIndex = track.serveIndex, contact = audioFrame - offset)

        if (track.detectionRate < 0.7) { ev.rejected = "sparse-pose"; return ev }

        val torso = nanMedian(track.torsoLength())
        if (!torso.isFinite() || torso <= 1) { ev.rejected = "no-torso"; return ev }

        val wrist = smooth(track, hitW)
        if (wrist.all { it[0].isNaN() }) { ev.rejected = "no-wrist"; return ev }

        val speed = DoubleArray(wrist.size - 1) { i ->
            hypot(wrist[i + 1][0] - wrist[i][0], wrist[i + 1][1] - wrist[i][1]) * fps / torso
        }

        val contactI = ev.contact - start
        val radius = (0.4 * fps).toInt()
        val lo = max(0, contactI - radius)
        val hi = min(speed.size, contactI + radius)
        if (hi <= lo) { ev.rejected = "contact-outside-window"; return ev }

        ev.peakSpeed = (lo until hi).maxOf { speed[it] }
        if (ev.peakSpeed < minPeakSpeed) {
            ev.rejected = "slow-swing(${fmt("%.1f", ev.peakSpeed)})"
            return ev
        }

        if (contactI !in 0 until track.nFrames) { ev.rejected = "contact-outside-window"; return ev }

        // Was the joint every contact metric is read off actually seen at that frame?
        val vis = track.visibility[contactI][hitW]
        if (vis < MIN_CONTACT_VISIBILITY) {
            ev.rejected = "contact-not-visible(${fmt("%.2f", vis)})"
            return ev
        }

        ev.frames["contact"] = ev.contact

        // --- the deepest elbow fold before contact ---
        val sh = smooth(track, hitS)
        val el = smooth(track, hitE)
        val angle = elbowAngle(sh, el, wrist)

        val dLo = max(0, contactI - (1.3 * fps).toInt())
        val dHi = max(dLo + 1, contactI - (0.1 * fps).toInt())
        var dropI = dLo
        val segEnd = min(dHi, angle.size)
        if (dLo < segEnd && (dLo until segEnd).any { !angle[it].isNaN() }) {
            // Hysteresis: anchor on the FIRST full extension, so the folded ready stance is excluded.
            val ext = (dLo until segEnd).firstOrNull { angle[it] >= EXTENSION_ANGLE }
            var after = if (ext != null) ext - dLo else 0
            if ((dLo + after until segEnd).all { angle[it].isNaN() }) after = 0
            val idx = nanArgMin(angle, dLo + after, segEnd)
            dropI = idx
            val deepest = angle[idx]
            ev.dropAngle = deepest
            if (deepest > MAX_DROP_ANGLE && !isOverhead(track, contactI, hitW)) {
                ev.rejected = "not-overhead(${fmt("%.0f", deepest)}deg)"
                return ev
            }
            ev.shallowDrop = deepest > MAX_DROP_ANGLE
            ev.fold = start + dropI
        }

        // --- trophy: where the elbow STARTS to fold, anchored to the tossing arm ---
        if (dropI > dLo && (dLo until min(dropI, angle.size)).any { !angle[it].isNaN() }) {
            val segN = min(dropI, angle.size) - dLo
            val lastExt = (0 until segN).lastOrNull { angle[dLo + it] >= EXTENSION_ANGLE }
            val after = lastExt ?: 0
            val lo2 = dLo + after
            val tailLen = dropI - lo2

            val toss = smooth(track, tossW)
            val tossSh = smooth(track, tossS)
            // From behind the toss arm is near-unseen (visibility ~0.27 vs ~0.98 side): fall back to the elbow alone.
            val tossVis = nanMedian(DoubleArray(track.nFrames) { track.visibility[it][tossW] }, lo2, dropI)
            val height = DoubleArray(track.nFrames) { (tossSh[it][1] - toss[it][1]) / torso }
            val segH = (lo2 until dropI).map { height[it] }
            val peak = segH.filter { !it.isNaN() }.maxOrNull() ?: 0.0

            var trophyI: Int? = null
            if (tossVis >= 0.5 && peak > 1e-6 && segH.isNotEmpty()) {
                val stillUp = segH.indices.filter { segH[it] >= TOSS_STILL_UP * peak }
                if (stillUp.isNotEmpty()) {
                    val a = stillUp.first()
                    val b = min(stillUp.last() + 1, tailLen)
                    val j = nanArgMin(angle, lo2 + a, lo2 + b)
                    if (j >= 0) trophyI = j
                }
            }
            if (trophyI == null) {
                val below = (lo2 until dropI).firstOrNull { angle[it] < trophyAngle }
                trophyI = below ?: nanArgMin(angle, lo2, dropI)
            }
            ev.frames["trophy"] = start + trophyI
        }

        ev.fold?.let {
            val below = DoubleArray(wrist.size) { i -> wrist[i][1] - el[i][1] }
            val after = (ev.frames["trophy"] ?: start) - start + 1
            ev.frames["racket_drop"] = start + lowestForearm(below, contactI, fps, after)
        }

        // --- follow-through: hitting wrist at its lowest, inside a window that closes early ---
        val (lagLo, lagHi) = FOLLOW_THROUGH_WINDOW
        val fLo = min(contactI + (lagLo * fps).toInt(), track.nFrames - 1)
        val fHi = min(contactI + (lagHi * fps).toInt(), track.nFrames)
        val wy = DoubleArray(wrist.size) { wrist[it][1] }
        val ft = nanArgMax(wy, fLo, fHi)
        if (ft >= 0) ev.frames["follow_through"] = start + ft

        return ev
    }

    /**
     * Where the racket hangs lowest, by the forearm. [below] is how far the wrist is under the elbow;
     * [after] the first frame past the trophy.
     */
    internal fun lowestForearm(below: DoubleArray, contactI: Int, fps: Double, after: Int): Int {
        val lo = max(after, contactI - Math.rint(DROP_RANGE_S.first * fps).toInt())
        val hi = contactI - Math.rint(DROP_RANGE_S.second * fps).toInt()
        val usual = max(after, contactI - Math.rint(DROP_S * fps).toInt())
        if (hi <= lo || (lo..hi).any { below[it].isNaN() }) return usual
        // At either end it is not a lowest point, just the first or the last picture looked at.
        return nanArgMax(below, lo, hi + 1).takeIf { it in lo + 1 until hi } ?: usual
    }

    /** Frames to extract around a checkpoint; scales with fps so the span is ~66 ms either side. */
    fun windowFrames(frame: Int, fps: Double, nFrames: Int, span: Pair<Int, Int>? = null): List<Int> {
        val s = span ?: Math.rint(2 * fps / 30).toInt().coerceAtLeast(1).let { -it to it }
        return (frame + s.first..frame + s.second).filter { it in 0 until nFrames }
    }
}
