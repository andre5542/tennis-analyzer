package tennis.engine.dsp

import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Minimal complex arithmetic -- just enough for Butterworth filter design
 * (poles/zeros are complex; the audio itself never is). Kotlin/the JVM have
 * no built-in complex type.
 */
data class Complex(val re: Double, val im: Double = 0.0) {
    operator fun plus(o: Complex) = Complex(re + o.re, im + o.im)
    operator fun minus(o: Complex) = Complex(re - o.re, im - o.im)
    operator fun times(o: Complex) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
    operator fun times(s: Double) = Complex(re * s, im * s)
    operator fun div(o: Complex): Complex {
        val d = o.re * o.re + o.im * o.im
        return Complex((re * o.re + im * o.im) / d, (im * o.re - re * o.im) / d)
    }
    operator fun div(s: Double) = Complex(re / s, im / s)
    operator fun unaryMinus() = Complex(-re, -im)
    fun conj() = Complex(re, -im)
    fun abs() = hypot(re, im)
    fun sq() = this * this

    companion object {
        val ZERO = Complex(0.0, 0.0)

        /** Principal square root, matching numpy's branch (re(sqrt) >= 0). */
        fun sqrt(z: Complex): Complex {
            val r = z.abs()
            val re = sqrt((r + z.re) / 2.0)
            var im = sqrt((r - z.re) / 2.0)
            if (z.im < 0) im = -im
            return Complex(re, im)
        }
    }
}
