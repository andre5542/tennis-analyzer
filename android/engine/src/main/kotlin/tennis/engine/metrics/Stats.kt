package tennis.engine.metrics

import kotlin.math.floor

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

    fun iqr(values: DoubleArray): Double = percentile(values, 75.0) - percentile(values, 25.0)
}
