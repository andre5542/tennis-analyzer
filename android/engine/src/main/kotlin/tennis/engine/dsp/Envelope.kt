package tennis.engine.dsp

import kotlin.math.sqrt

/**
 * Port of `tennis/audio.py::_band_envelope`: Butterworth band-pass (order 4)
 * then per-hop RMS. HOP is passed in rather than hard-coded so tests can
 * exercise it independently of `audio.HOP`'s value in the Python source.
 */
object Envelope {
    fun bandEnvelope(x: DoubleArray, sampleRate: Double, band: Pair<Double, Double>, hop: Int): DoubleArray {
        val sos = ButterworthBandpass.design(4, band, sampleRate)
        val filtered = Biquad.sosfilt(sos, x)
        val nHops = filtered.size / hop
        return DoubleArray(nHops) { h ->
            var sumSq = 0.0
            val base = h * hop
            for (i in 0 until hop) {
                val v = filtered[base + i]
                sumSq += v * v
            }
            sqrt(sumSq / hop + 1e-12)
        }
    }
}
