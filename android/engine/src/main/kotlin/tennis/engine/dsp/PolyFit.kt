package tennis.engine.dsp

/**
 * Port of `np.polyfit(x, y, deg)`: least-squares polynomial fit, coefficients
 * returned highest power first -- the three call shapes this codebase
 * actually uses are in android/engine/src/test/resources/dsp/polyfit.json
 * (free 3-parameter parabola, a parabola with the quadratic term pinned, and
 * `ballspeed.py`'s `c, b, _ = polyfit(t, s, 2)` framing that a port must not
 * swap).
 *
 * Reproduces numpy's own conditioning trick (scale each Vandermonde column
 * by its 2-norm before solving, unscale the result) rather than solving the
 * raw normal equations directly -- without it, `f`'s magnitude in the toss
 * fixture (30-55) makes the naive `x^4` column badly conditioned.
 */
object PolyFit {
    /** Coefficients highest power first, matching numpy.polyfit(x, y, deg). */
    fun polyfit(x: DoubleArray, y: DoubleArray, deg: Int): DoubleArray {
        val n = x.size
        val ncols = deg + 1
        // Vandermonde, column j is x^(deg-j) -- highest power first.
        val v = Array(n) { i -> DoubleArray(ncols) { j -> Math.pow(x[i], (deg - j).toDouble()) } }
        val scale = DoubleArray(ncols) { j ->
            var s = 0.0
            for (i in 0 until n) s += v[i][j] * v[i][j]
            kotlin.math.sqrt(s)
        }
        for (i in 0 until n) for (j in 0 until ncols) v[i][j] /= scale[j]

        val ata = Array(ncols) { DoubleArray(ncols) }
        val aty = DoubleArray(ncols)
        for (a in 0 until ncols) {
            for (b in 0 until ncols) {
                var s = 0.0
                for (i in 0 until n) s += v[i][a] * v[i][b]
                ata[a][b] = s
            }
            var s2 = 0.0
            for (i in 0 until n) s2 += v[i][a] * y[i]
            aty[a] = s2
        }
        val c = solveLinear(ata, aty)
        for (j in 0 until ncols) c[j] /= scale[j]
        return c
    }

    /** Horner evaluation; coef is highest power first, as polyfit returns. */
    fun evalPoly(coefHighestFirst: DoubleArray, x: Double): Double {
        var r = 0.0
        for (c in coefHighestFirst) r = r * x + c
        return r
    }

    private fun solveLinear(a: Array<DoubleArray>, b: DoubleArray): DoubleArray {
        val n = b.size
        val m = Array(n) { i -> a[i].copyOf() }
        val rhs = b.copyOf()
        for (col in 0 until n) {
            var piv = col
            var best = kotlin.math.abs(m[col][col])
            for (r in col + 1 until n) {
                val v = kotlin.math.abs(m[r][col])
                if (v > best) { best = v; piv = r }
            }
            if (piv != col) {
                val t = m[piv]; m[piv] = m[col]; m[col] = t
                val tb = rhs[piv]; rhs[piv] = rhs[col]; rhs[col] = tb
            }
            val d = m[col][col]
            for (r in col + 1 until n) {
                val f = m[r][col] / d
                for (c2 in col until n) m[r][c2] -= f * m[col][c2]
                rhs[r] -= f * rhs[col]
            }
        }
        val x = DoubleArray(n)
        for (i in n - 1 downTo 0) {
            var s = rhs[i]
            for (j in i + 1 until n) s -= m[i][j] * x[j]
            x[i] = s / m[i][i]
        }
        return x
    }
}
