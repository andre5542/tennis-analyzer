package tennis.engine.metrics

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Port of `tennis/stats.py`: the one quartile estimator.
 *
 * Linear interpolation (numpy's default `np.percentile`), not nearest-rank. Do not "simplify" this to
 * `v[n/4]`.
 */
object Stats {
    fun median(values: DoubleArray): Double = percentile(values, 50.0)

    /** numpy `np.percentile(v, q)` with the default linear method. NaN for an empty input. */
    fun percentile(values: DoubleArray, q: Double): Double {
        if (values.isEmpty()) return Double.NaN
        val v = values.sortedArray()
        val pos = q / 100.0 * (v.size - 1)
        val lo = floor(pos).toInt()
        val hi = minOf(lo + 1, v.size - 1)
        val t = pos - lo
        // numpy's _lerp: switch form at t = 0.5 so the result is exact at both ends.
        return if (t >= 0.5) v[hi] - (v[hi] - v[lo]) * (1 - t) else v[lo] + (v[hi] - v[lo]) * t
    }

    /**
     * How far a session's median may sit from the player's usual, 19 times in 20. `stats.margin` has
     * the reasoning: the spread between serves already holds how much a reading varies, so [reading]
     * only matters when a few serves happen to agree better than they can be read.
     */
    fun margin(iqr: Double, n: Int, reading: Double = 0.0): Double =
        if (n <= 2) Double.POSITIVE_INFINITY else max(1.82 * iqr / sqrt(n - 2.0), 1.25 * reading / sqrt(n.toDouble()))

    fun iqr(values: DoubleArray): Double = percentile(values, 75.0) - percentile(values, 25.0)
}
