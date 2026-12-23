package tennis.engine.audio

import tennis.engine.dsp.Biquad
import tennis.engine.dsp.ButterworthBandpass
import tennis.engine.dsp.FindPeaks
import tennis.engine.metrics.Stats
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Port of `tennis.audio.Transient`: one detected acoustic impact. */
data class Transient(
    val time: Double,      // seconds, refined to the sample of peak amplitude
    val strength: Double,  // onset strength, normalised
    val hfRatio: Double,   // high-band / low-band energy; racket >> bounce
)

/**
 * Port of `tennis/audio.py::find_transients`, minus the file read: samples are already-decoded
 * mono PCM (`:app` owns the AAC decode).
 *
 * The desktop holds the whole track and its two filtered copies at once. An 8-minute clip at
 * 48 kHz is 23 million samples, ~550 MB that way in doubles, which a phone's heap does not have.
 * Everything downstream only needs one number per 256-sample hop, so [Stream] filters as the
 * samples arrive and keeps the hops. Same arithmetic in the same order, checked against the
 * Python in `audio/transients.json`.
 */
object Transients {
    const val HOP = 256
    val LOW_BAND = 200.0 to 1200.0
    val HIGH_BAND = 2500.0 to 9000.0

    fun findTransients(
        x: DoubleArray,
        sampleRate: Double,
        minSeparationS: Double = 0.15,
        percentile: Double = 97.0,
    ): List<Transient> = Stream(sampleRate).also { s -> for (v in x) s.push(v) }.finish(minSeparationS, percentile)

    class Stream(private val sampleRate: Double) {
        private val hi = Biquad.Cascade(ButterworthBandpass.design(4, HIGH_BAND, sampleRate))
        private val lo = Biquad.Cascade(ButterworthBandpass.design(4, LOW_BAND, sampleRate))
        private val envHi = Doubles()
        private val envLo = Doubles()
        // Loudest raw sample of each hop and where it was, so the onset can be refined to the
        // sample without keeping the samples.
        private val peak = Doubles()
        private val peakAt = Doubles()
        private var sumHi = 0.0
        private var sumLo = 0.0
        private var best = -1.0
        private var bestAt = 0L
        private var inHop = 0

        /** Samples pushed so far. */
        var samples = 0L
            private set

        fun push(v: Double) {
            val h = hi.step(v)
            val l = lo.step(v)
            sumHi += h * h
            sumLo += l * l
            val a = abs(v)
            if (a > best) { best = a; bestAt = samples }
            samples++
            if (++inHop == HOP) {
                envHi.add(sqrt(sumHi / HOP + 1e-12))
                envLo.add(sqrt(sumLo / HOP + 1e-12))
                closeHop()
            }
        }

        private fun closeHop() {
            peak.add(best); peakAt.add(bestAt.toDouble())
            sumHi = 0.0; sumLo = 0.0; best = -1.0; inHop = 0
        }

        fun finish(minSeparationS: Double = 0.15, percentile: Double = 97.0): List<Transient> {
            // A part hop at the end has no envelope, but its samples still count when an onset
            // just before it is refined.
            if (inHop > 0) closeHop()
            val n = envHi.size
            if (n < 3) return emptyList()

            // Onset strength: positive change in log HF energy, normalised.
            val onset = DoubleArray(n)
            for (i in 1 until n) onset[i] = max(0.0, ln(envHi[i]) - ln(envHi[i - 1]))
            val onsetMax = onset.max()
            for (i in onset.indices) onset[i] /= (onsetMax + 1e-12)

            val threshold = Stats.percentile(onset, percentile)
            val distance = max(1, (minSeparationS * sampleRate / HOP).toInt())
            val found = FindPeaks.findPeaks(onset, threshold, distance)

            return found.indices.indices.map { k ->
                val hop = found.indices[k]
                // The true amplitude peak from two hops before to three after; first one wins, as argmax.
                var at = max(0, hop - 2)
                for (h in at + 1 until min(peak.size, hop + 3)) if (peak[h] > peak[at]) at = h
                Transient(
                    time = peakAt[at] / sampleRate,
                    strength = found.heights[k],
                    hfRatio = envHi[hop] / (envLo[hop] + 1e-12),
                )
            }
        }
    }

    /** A growable DoubleArray: boxing one number per hop would cost more than the numbers. */
    private class Doubles {
        private var a = DoubleArray(1024)
        var size = 0
            private set

        fun add(v: Double) {
            if (size == a.size) a = a.copyOf(size * 2)
            a[size++] = v
        }

        operator fun get(i: Int) = a[i]
    }
}
