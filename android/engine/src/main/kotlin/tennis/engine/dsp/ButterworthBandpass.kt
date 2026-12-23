package tennis.engine.dsp

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

/**
 * Port of `scipy.signal.butter(order, [lo, hi], btype="band", output="sos")`,
 * the exact call `tennis/audio.py::_band_envelope` makes (order is always 4
 * there -- both LOW_BAND and HIGH_BAND). This is NOT a general zpk2sos port:
 * it hard-codes the pole/zero topology that a Butterworth *bandpass* of even
 * order always produces (see below), which is what makes an exact,
 * un-guessed port of scipy's "nearest" SOS pairing tractable at all.
 *
 * That fallback (not just "assume an even split") is what makes this correct for orders/bands where
 * the split isn't 50/50, not only the 4 fixture cases it was checked against.
 *
 * If order is ever made odd (it never is in this codebase), buttap gives a
 * real pole and this specialization no longer applies -- fail loudly rather
 * than silently emit wrong SOS rows.
 */
object ButterworthBandpass {

    /** One second-order section: [b0, b1, b2, a0, a1, a2], a0 always 1.0. */
    fun design(order: Int, band: Pair<Double, Double>, sampleRate: Double): Array<DoubleArray> {
        require(order % 2 == 0) {
            "ButterworthBandpass only implements even orders (see class doc); got $order"
        }
        val nyq = sampleRate / 2.0
        val wn0 = band.first / nyq
        val wn1 = minOf(band.second / nyq, 0.99)

        // --- buttap(order): analog lowpass prototype poles, k=1, no zeros.
        // scipy: m = arange(-N+1, N, 2); p = -exp(1j*pi*m/(2N))
        val n2 = order / 2
        val protoPoles = (0 until order).map { k ->
            val m = (-order + 1 + 2 * k).toDouble()
            val angle = PI * m / (2.0 * order)
            -Complex(cos(angle), sin(angle))
        }

        // --- prewarp (fs fixed at 2.0, matching scipy's digital iirfilter path)
        val fs = 2.0
        val warped0 = 2.0 * fs * tan(PI * wn0 / fs)
        val warped1 = 2.0 * fs * tan(PI * wn1 / fs)
        val wo = kotlin.math.sqrt(warped0 * warped1)
        val bw = warped1 - warped0

        // --- lp2bp_zpk: N zeros at the origin (from the empty lowpass zero
        // set) with the remaining "degree" analog zeros contributed only by
        // the pole-count bookkeeping below; poles double via +/- branches.
        val pLp = protoPoles.map { it * (bw / 2.0) }
        val woSq = Complex(wo * wo, 0.0)
        val pBpPlus = pLp.map { it + Complex.sqrt(it.sq() - woSq) }
        val pBpMinus = pLp.map { it - Complex.sqrt(it.sq() - woSq) }
        val pBp = pBpPlus + pBpMinus // 2*order analog poles
        val kBp = Math.pow(bw, order.toDouble()) // k=1 originally

        // --- bilinear_zpk(z=[0]*order, p=pBp, k=kBp, fs=2.0)
        val fs2 = 2.0 * fs
        val pZ = pBp.map { (Complex(fs2, 0.0) + it) / (Complex(fs2, 0.0) - it) }
        // gain: k * real(prod(fs2 - z_analog) / prod(fs2 - p_analog))
        var numProd = Complex(1.0, 0.0)
        repeat(order) { numProd *= Complex(fs2, 0.0) } // prod(fs2 - 0) for each analog zero
        var denProd = Complex(1.0, 0.0)
        for (p in pBp) denProd *= (Complex(fs2, 0.0) - p)
        val kZ = (numProd / denProd).re * kBp
        // N digital zeros at +1 (mapped origin zeros) plus N at -1 (bilinear's
        // degree padding, since len(pBp) - order == order here).
        var posZerosLeft = order
        var negZerosLeft = order

        // --- zpk2sos, specialized as documented above. pZ holds `order`
        // conjugate pairs; keep one representative (positive-imag half) per
        // pair, worst (largest magnitude) first.
        //
        // buttap's poles pair up as (k, order-1-k) *within* each branch --
        // protoPoles[0] is the conjugate of protoPoles[3], not of
        // protoPoles[1] -- and lp2bp/bilinear both preserve conjugation, so
        // the same (k, order-1-k) pairing holds inside pBpPlus/pBpMinus and
        // therefore inside pZ (whose first `order` entries are the "+" branch,
        // the second `order` the "-" branch).
        val pairs = mutableListOf<Complex>()
        for (branchOffset in intArrayOf(0, order)) {
            for (k in 0 until n2) {
                val a = pZ[branchOffset + k]
                pairs.add(if (a.im >= 0) a else a.conj())
            }
        }
        val remaining = pairs.sortedByDescending { it.abs() }.toMutableList()

        val sos = Array(order) { DoubleArray(6) }
        for (si in order - 1 downTo 0) {
            val p1 = remaining.removeAt(0) // largest magnitude remaining
            val distPos = (p1 - Complex(1.0, 0.0)).abs()
            val distNeg = (p1 - Complex(-1.0, 0.0)).abs()
            val preferPos = distPos <= distNeg
            fun takeZero(): Double {
                return if (preferPos) {
                    if (posZerosLeft > 0) { posZerosLeft--; 1.0 }
                    else { negZerosLeft--; -1.0 }
                } else {
                    if (negZerosLeft > 0) { negZerosLeft--; -1.0 }
                    else { posZerosLeft--; 1.0 }
                }
            }
            val z1 = takeZero()
            val z2 = takeZero()
            val b0 = 1.0
            val b1 = -(z1 + z2)
            val b2 = z1 * z2
            val a1 = -2.0 * p1.re
            val a2 = p1.abs() * p1.abs()
            sos[si] = doubleArrayOf(b0, b1, b2, 1.0, a1, a2)
        }
        sos[0][0] *= kZ
        sos[0][1] *= kZ
        sos[0][2] *= kZ
        return sos
    }
}
