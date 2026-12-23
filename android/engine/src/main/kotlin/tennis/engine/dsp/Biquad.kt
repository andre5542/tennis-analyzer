package tennis.engine.dsp

/**
 * Port of `scipy.signal.sosfilt`: cascades second-order sections in Direct
 * Form II Transposed, zero initial state (the fixtures never pass `zi`).
 * Section order matters bit-for-bit -- row 0 filters the raw input first,
 * feeding row 1, etc. -- because floating-point rounding is not associative
 * across the cascade, so `ButterworthBandpass.design`'s row order must match
 * scipy's exactly (it does; see that file's doc comment).
 */
object Biquad {
    /** sos: rows of [b0, b1, b2, a0, a1, a2], a0 always 1.0 here. */
    fun sosfilt(sos: Array<DoubleArray>, x: DoubleArray): DoubleArray {
        val f = Cascade(sos)
        return DoubleArray(x.size) { f.step(x[it]) }
    }

    /** The same cascade a sample at a time, keeping its state, for signals too long to hold. */
    class Cascade(sos: Array<DoubleArray>) {
        private val n = sos.size
        private val b0 = DoubleArray(n) { sos[it][0] / sos[it][3] }
        private val b1 = DoubleArray(n) { sos[it][1] / sos[it][3] }
        private val b2 = DoubleArray(n) { sos[it][2] / sos[it][3] }
        private val a1 = DoubleArray(n) { sos[it][4] / sos[it][3] }
        private val a2 = DoubleArray(n) { sos[it][5] / sos[it][3] }
        private val z1 = DoubleArray(n)
        private val z2 = DoubleArray(n)

        fun step(x: Double): Double {
            var v = x
            for (s in 0 until n) {
                val y = b0[s] * v + z1[s]
                z1[s] = b1[s] * v - a1[s] * y + z2[s]
                z2[s] = b2[s] * v - a2[s] * y
                v = y
            }
            return v
        }
    }
}
