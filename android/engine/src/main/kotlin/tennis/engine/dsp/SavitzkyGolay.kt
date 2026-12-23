package tennis.engine.dsp

/**
 * Port of `scipy.signal.savgol_filter(x, window_length, polyorder, axis=0)`
 * in its default `mode="interp"`, deriv=0 -- the only shape this codebase
 * calls (`events._smooth` on (T, 2) landmark tracks, `strokes.py` on (T, 2)
 * ball tracks with a variable window).
 *
 * Rather than porting scipy's FIR-coefficient/convolution machinery, this
 * fits a degree-`polyorder` least-squares polynomial in every window and
 * evaluates it at the target point directly -- mathematically identical to
 * what "interp" mode does (a fixed symmetric-window fit convolved across the
 * interior, and a fresh one-sided fit evaluated pointwise at each edge
 * position), just recomputed per output sample instead of precomputed once.
 * At these sizes (tracks of tens to a few hundred frames) that recomputation
 * cost is irrelevant on a phone.
 */
object SavitzkyGolay {
    /** Filters each column of a (n, cols) array independently. */
    fun filter2D(data: Array<DoubleArray>, windowLength: Int, polyorder: Int): Array<DoubleArray> {
        val n = data.size
        require(n > 0)
        val cols = data[0].size
        val halfLen = windowLength / 2
        val out = Array(n) { DoubleArray(cols) }

        // Window start (0-indexed into `data`) and the target's offset within
        // that window, for every output row.
        for (i in 0 until n) {
            val (start, offset) = when {
                n <= windowLength -> 0 to i
                i < halfLen -> 0 to i
                i > n - 1 - halfLen -> (n - windowLength) to (i - (n - windowLength))
                else -> (i - halfLen) to halfLen
            }
            val end = minOf(start + windowLength, n)
            val w = end - start
            val xs = DoubleArray(w) { it.toDouble() }
            for (c in 0 until cols) {
                val ys = DoubleArray(w) { data[start + it][c] }
                val deg = minOf(polyorder, w - 1)
                val coef = PolyFit.polyfit(xs, ys, deg)
                out[i][c] = PolyFit.evalPoly(coef, offset.toDouble())
            }
        }
        return out
    }
}
