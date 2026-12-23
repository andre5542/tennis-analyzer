package tennis.engine.pose

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Port of `tennis/readings.py`: a serve is read a second time from a later first frame, and a third
 * only when the first two disagree by more than [TOL]. The reading nearest the others is kept
 * whole, and what a session's readings differ by is each number's margin.
 */
object Readings {
    /** What readings are compared on, and the difference that is too much, by `Metrics.LABELS` id. */
    val TOL = linkedMapOf(
        "trophy_elbow_h" to 0.08, "trophy_knee_ang" to 8.0, "trophy_shoulder_tilt" to 8.0,
        "trophy_toss_arm" to 8.0, "drop_elbow_ang" to 8.0, "contact_wrist_h" to 0.08,
        "contact_elbow_ang" to 8.0, "min_knee_ang" to 8.0, "contact_x_lean" to 0.08, "trophy_trunk_tilt" to 8.0,
    )
    /** One wild value must not decide between readings that agree on the rest. */
    private const val MAX_VOTE = 2.0

    /** Where each extra reading opens, seconds before contact, and where all of them close after it. */
    val OPENS_S = doubleArrayOf(2.1, 1.9)
    const val CLOSES_S = 0.7

    /** First frame and number of frames of extra reading [k], 0 or 1. */
    fun window(contact: Int, fps: Double, k: Int): Pair<Int, Int> {
        val first = max(0, contact - (OPENS_S[k] * fps).toInt())
        return first to contact + (CLOSES_S * fps).toInt() - first
    }

    fun disagree(a: Map<String, Double>, b: Map<String, Double>) =
        TOL.any { (k, t) -> k in a && k in b && abs(a.getValue(k) - b.getValue(k)) > t }

    /** The reading nearest all the others; the earliest one on a tie. */
    fun central(readings: List<Map<String, Double>>): Int {
        // A number only one of the two has counts as apart, or the reading that lost the most
        // landmarks would be the nearest to everything.
        fun apart(a: Map<String, Double>, b: Map<String, Double>) = TOL.entries.sumOf { (k, t) ->
            if (k in a && k in b) min(abs(a.getValue(k) - b.getValue(k)) / t, MAX_VOTE)
            else if ((k in a) != (k in b)) 1.0 else 0.0
        }
        return readings.indices.minByOrNull { i -> readings.sumOf { apart(readings[i], it) } } ?: 0
    }

    /** [full] with the frames [part] covers read as [part] read them. */
    fun splice(full: PoseTrack, part: PoseTrack): PoseTrack {
        val lo = part.startFrame - full.startFrame
        fun <T> pick(a: Array<T>, b: Array<T>) = { t: Int -> if (t - lo in b.indices) b[t - lo] else a[t] }
        val xy = pick(full.xy, part.xy)
        val vis = pick(full.visibility, part.visibility)
        return PoseTrack(full.serveIndex, full.startFrame, full.fps, Array(full.nFrames) { xy(it) }, Array(full.nFrames) { vis(it) })
    }

    /** Two standard deviations of one serve's number, pooled over the session's serves. */
    fun margins(perServe: List<List<Map<String, Double>>>): Map<String, Double> = buildMap {
        for (k in TOL.keys) {
            val v = perServe.mapNotNull { r ->
                val x = r.mapNotNull { it[k] }
                if (x.size < 2) null else x.average().let { m -> x.sumOf { (it - m) * (it - m) } / (x.size - 1) }
            }
            if (v.isNotEmpty()) put(k, 2 * sqrt(v.average()))
        }
    }
}
