package tennis.engine.dsp

import kotlin.test.Test

class EnvelopeTest {
    @Test
    fun `band envelope matches audio py for both bands`() {
        val fixture = Fixtures.load("/dsp/band_envelope.json")
        val sr = fixture["sample_rate"].asDouble()
        val hop = fixture["hop"].asInt()
        val input = fixture["input"].asDoubleArray()

        for (case in fixture["cases"].asArray()) {
            val bandHz = case["band_hz"].asArray().map { it.asDouble() }
            val expected = case["envelope"].asDoubleArray()
            val actual = Envelope.bandEnvelope(input, sr, bandHz[0] to bandHz[1], hop)
            val label = case["band_name"].asString()
            check(actual.size == expected.size) { "$label: length ${actual.size} != ${expected.size}" }
            for (i in expected.indices) {
                assertRelClose(expected[i], actual[i], msg = "$label[$i]")
            }
        }
    }
}
