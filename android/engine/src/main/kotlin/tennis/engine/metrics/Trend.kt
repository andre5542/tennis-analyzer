package tennis.engine.metrics

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * The number behind the one thing a player works on for weeks, over every session [History] allows
 * beside this one. Two sessions show a jump and miss a gain of a degree a week; a line through all
 * of them finds it.
 *
 * It tells which way the number went and never whether that is good: a knee bend has no target here
 * ([Practice]), and what a coach asked for is not known.
 */
object Trend {
    /** What can be picked. [floor] is `index.DIRECTION`'s: the smallest change worth a word. */
    enum class Topic(private val ids: Map<String, String>, val floor: Double) {
        /** One camera sees how far in front, or how far across, never both. */
        CONTACT(mapOf("side" to "toss_forward", "rear" to "toss_side"), 0.05),
        /** Knees bend towards the net, which from behind is towards the lens: the angle hardly moves there. */
        LEGS(mapOf("side" to "min_knee_ang"), 5.0);

        /** The [Metrics] id that stands for it at [angle], or null when that camera cannot see it. */
        fun id(angle: String): String? = ids[angle]
    }

    enum class Move { UP, DOWN, NONE, TOO_FEW }

    class Point(val key: History.Key, val row: Metrics.Row)

    /** [points] oldest first. [delta] is how far the line through them climbs, first session to last. */
    class Result(val points: List<Point>, val move: Move, val delta: Double, val margin: Double)

    /** Two always make a perfect line, so nothing says how much sessions wander by themselves. */
    const val MIN_SESSIONS = 3

    /** The sessions up to [current] that give [topic]'s number, and what they say together. */
    fun of(topic: Topic, all: List<Pair<History.Key, List<Metrics.Row>>>, current: History.Key): Result {
        val rows = all.associate { it.first.id to it.second }
        val id = topic.id(current.angle)
        val points = (History.earlier(all.map { it.first }, current) + current).mapNotNull { k ->
            rows[k.id]?.firstOrNull { it.id == id && it.n >= History.MIN_SERVES }?.let { Point(k, it) }
        }
        if (points.size < MIN_SESSIONS) return Result(points, Move.TOO_FEW, 0.0, Double.POSITIVE_INFINITY)
        val (delta, margin) = line(points.map { it.row })
        val move = if (abs(delta) <= max(topic.floor, margin)) Move.NONE else if (delta > 0) Move.UP else Move.DOWN
        return Result(points, move, delta, margin)
    }

    /**
     * How far a straight line through the medians climbs, and the margin of that. By session and not
     * by date, or the first one after a winter would decide alone.
     *
     * The margin is the larger of two. One comes from each median's own [Metrics.Row.margin], and for
     * two sessions is [History.margin]. The other comes from how far the sessions sit from the line,
     * because a player has good and bad days: when those wander by 0.6 of the spread between
     * serves, the first margin alone calls a change on nothing 3 times in 10, and both together at
     * most 1 in 20 (simulated, 12 serves a session, 3 to 16 sessions).
     */
    private fun line(rows: List<Metrics.Row>): Pair<Double, Double> {
        val n = rows.size
        val middle = (n - 1) / 2.0
        val sxx = rows.indices.sumOf { (it - middle) * (it - middle) }
        val weight = rows.indices.map { (n - 1) * (it - middle) / sxx }
        val delta = rows.indices.sumOf { weight[it] * rows[it].median }
        val mean = rows.sumOf { it.median } / n
        val off = rows.indices.sumOf { i -> (rows[i].median - mean - delta * (i - middle) / (n - 1)).let { it * it } }
        val read = sqrt(rows.indices.sumOf { i -> (weight[i] * rows[i].margin).let { it * it } })
        val wander = student(n - 2) * sqrt(off / (n - 2) * weight.sumOf { it * it })
        return delta to max(read, wander)
    }

    /** Student's t, 19 times in 20, both ways. Past the table the formula is good to 0.02. */
    private fun student(freedom: Int): Double = T.getOrNull(freedom - 1) ?: (1.96 + 2.5 / freedom)
    private val T = listOf(12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23)
}
