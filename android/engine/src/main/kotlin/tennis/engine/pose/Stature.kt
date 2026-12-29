package tennis.engine.pose

import tennis.engine.metrics.Stats
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * The player's height as a second ruler, beside the falling ball: port of `tennis/stature.py`,
 * whose comments carry the evidence for every constant here.
 */
object Stature {
    const val HEIGHT_PER_BODY = 1.083
    const val TOLERANCE = 1.20
    const val MIN_LEG_VISIBILITY = 0.5
    const val BEFORE_S = 1.6
    const val MIN_SEEN = 0.3
    val PEOPLE_M = 1.0..2.3

    private val LEGS = listOf(
        intArrayOf(Landmark.L_HIP, Landmark.L_KNEE, Landmark.L_ANKLE, Landmark.L_HEEL),
        intArrayOf(Landmark.R_HIP, Landmark.R_KNEE, Landmark.R_ANKLE, Landmark.R_HEEL))

    /** The body added up along its segments in one picture, in pixels; NaN unseen. */
    internal fun body(t: PoseTrack, i: Int): Double {
        fun x(a: Int, b: Int) = (t.x(i, a) + t.x(i, b)) / 2
        fun y(a: Int, b: Int) = (t.y(i, a) + t.y(i, b)) / 2
        val sx = x(Landmark.L_SHOULDER, Landmark.R_SHOULDER)
        val sy = y(Landmark.L_SHOULDER, Landmark.R_SHOULDER)
        val trunk = hypot(sx - x(Landmark.L_HIP, Landmark.R_HIP), sy - y(Landmark.L_HIP, Landmark.R_HIP))
        val head = hypot(sx - x(Landmark.L_EAR, Landmark.R_EAR), sy - y(Landmark.L_EAR, Landmark.R_EAR))
        val legs = LEGS.filter { leg -> leg.all { t.visibility[i][it] >= MIN_LEG_VISIBILITY } }.map { leg ->
            (1 until leg.size).sumOf { k -> hypot(t.x(i, leg[k - 1]) - t.x(i, leg[k]), t.y(i, leg[k - 1]) - t.y(i, leg[k])) }
        }.filter { it.isFinite() }
        // The longer one: the other points towards the camera or away from it.
        return if (legs.isEmpty()) Double.NaN else trunk + head + legs.max()
    }

    /** One serve's body length in pixels, over the toss; NaN when it was not seen whole. */
    fun bodyPx(t: PoseTrack, contact: Int): Double {
        val i = contact - t.startFrame
        val lo = max(0, i - (BEFORE_S * t.fps).toInt())
        val b = (lo..min(i, t.nFrames - 1)).map { body(t, it) }.filter { it.isFinite() }
        return if (b.isEmpty() || b.size < MIN_SEEN * (i + 1 - lo)) Double.NaN else Stats.median(b.toDoubleArray())
    }

    /** The session's px/m by the player's height, or null without one. */
    fun scale(bodies: List<Double>, heightM: Double?): Double? {
        val b = bodies.filter { it.isFinite() }
        return if (heightM == null || b.isEmpty()) null else Stats.median(b.toDoubleArray()) * HEIGHT_PER_BODY / heightM
    }

    /** Whether two scales could be the same one. False when either is missing. */
    fun agree(a: Double?, b: Double?): Boolean =
        a != null && b != null && a.isFinite() && b.isFinite() && min(a, b) > 0 && max(a, b) / min(a, b) <= TOLERANCE

    /** Metres from "1.78", "1,78", "178" or "178 cm"; null when it is nobody's height. */
    fun parse(text: String): Double? {
        val v = text.trim().lowercase().replace(',', '.').removeSuffix("cm").removeSuffix("m").trim().toDoubleOrNull() ?: return null
        return Math.round((if (v > 3) v / 100 else v) * 1000).div(1000.0).takeIf { it in PEOPLE_M }
    }
}
