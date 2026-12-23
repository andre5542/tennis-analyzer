package tennis.engine.capture

import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.math.abs

/**
 * Where the player stood in a session's picture, to put the phone back in the same place next
 * time. Two sessions are only worth comparing from one spot (CLAUDE.md: height, distance and
 * angle all move the numbers), and a player's own feet, size and place across the picture are what
 * give a different spot away.
 */
object Stance {
    /** The wait before the serve: seconds from the start of a window, which opens 2.5 s before contact. */
    const val WAIT_S = 1.0

    /** The tallest the player stood while waiting, as x, y shares of a [width] x [height] picture; null if never seen whole. */
    fun of(track: PoseTrack, width: Int, height: Int): FloatArray? {
        val best = (0 until minOf(track.nFrames, (WAIT_S * track.fps).toInt() + 1))
            .filter { tall(track, it).isFinite() }.maxByOrNull { tall(track, it) } ?: return null
        return FloatArray(Landmark.COUNT * 2) { i ->
            (track.xy[best][i / 2][i % 2] / (if (i % 2 == 0) width else height)).toFloat()
        }
    }

    private fun tall(t: PoseTrack, i: Int) =
        (t.y(i, Landmark.L_ANKLE) + t.y(i, Landmark.R_ANKLE)) / 2 - t.y(i, Landmark.NOSE)

    /** A real one from the session, the nearest to the median in feet, size and place: an average of poses is nobody's pose. */
    fun typical(all: List<FloatArray>): FloatArray? {
        if (all.isEmpty()) return null
        val told = all.map(::marks)
        val middle = List(3) { k -> told.map { it[k] }.sorted()[told.size / 2] }
        return all[told.indices.minBy { i -> (0..2).sumOf { k -> abs(told[i][k] - middle[k]) } }]
    }

    /** Feet, head and centre. */
    private fun marks(p: FloatArray): List<Double> {
        fun x(j: Int) = p[2 * j].toDouble()
        fun y(j: Int) = p[2 * j + 1].toDouble()
        return listOf((y(Landmark.L_ANKLE) + y(Landmark.R_ANKLE)) / 2, y(Landmark.NOSE), (x(Landmark.L_ANKLE) + x(Landmark.R_ANKLE)) / 2)
    }
}
