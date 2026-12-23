package tennis.engine.audio

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals

class TransientsTest {
    /** `fixtures.synth_court_audio`: the same recipe gives the same samples. */
    private fun courtAudio(case: Json): DoubleArray {
        val sr = case["sample_rate"].asInt()
        val noise = case["noise"].asDouble()
        var state = case["seed"].asInt().toLong()
        val x = DoubleArray((sr * case["seconds"].asDouble()).toInt()) {
            state = (1103515245L * state + 12345L) % 2147483648L
            noise * (state / 1073741824.0 - 1.0)
        }
        for (hit in case["impacts"].asArray()) {
            val (t0, amp, hz, decay) = hit.asDoubleArray().toList()
            val a = Math.rint(t0 * sr).toInt()
            for (i in 0 until minOf(x.size - a, (8 * decay * sr).toInt())) {
                val t = i.toDouble() / sr
                x[a + i] += amp * exp(-t / decay) * sin(2 * PI * hz * t)
            }
        }
        // The desktop reads float32.
        return DoubleArray(x.size) { x[it].toFloat().toDouble() }
    }

    @Test
    fun `matches audio py find_transients on synthetic court sound`() {
        for (case in Fixtures.load("/audio/transients.json")["cases"].asArray()) {
            val name = case["name"].asString()
            val got = Transients.findTransients(courtAudio(case), case["sample_rate"].asDouble())
            val expected = case["expected"].asArray().map { it.asDoubleArray() }
            assertEquals(expected.size, got.size, "$name: how many")
            for ((e, g) in expected.zip(got)) {
                assertRelClose(e[0], g.time, msg = "$name: time")
                assertRelClose(e[1], g.strength, msg = "$name: strength")
                assertRelClose(e[2], g.hfRatio, msg = "$name: hf_ratio")
            }
        }
    }

    @Test
    fun `silence and very short sound find nothing`() {
        assertEquals(0, Transients.findTransients(DoubleArray(0), 44100.0).size)
        assertEquals(0, Transients.findTransients(DoubleArray(300), 44100.0).size)
        assertEquals(0, Transients.findTransients(DoubleArray(44100), 44100.0).size)
    }
}
