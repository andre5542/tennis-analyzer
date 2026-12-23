package tennis.engine.dsp

import kotlin.test.Test

class ButterworthBandpassTest {
    @Test
    fun `sos matches scipy for both bands and both sample rates`() {
        val fixture = Fixtures.load("/dsp/butterworth.json")
        val failures = mutableListOf<String>()
        for (case in fixture["cases"].asArray()) {
            val sr = case["sample_rate"].asDouble()
            val bandHz = case["band_hz"].asArray().map { it.asDouble() }
            val order = case["order"].asInt()
            val expected = case["sos"].asDoubleMatrix()
            val actual = ButterworthBandpass.design(order, bandHz[0] to bandHz[1], sr)

            val label = "sr=$sr band=${case["band_name"].asString()}"
            if (actual.size != expected.size) {
                failures.add("$label: section count ${actual.size} != ${expected.size}")
                continue
            }
            for (row in expected.indices) {
                for (col in 0 until 6) {
                    try {
                        assertRelClose(expected[row][col], actual[row][col], msg = "$label row=$row col=$col")
                    } catch (e: AssertionError) {
                        failures.add(e.message ?: "unknown")
                    }
                }
            }
        }
        if (failures.isNotEmpty()) throw AssertionError(failures.joinToString("\n"))
    }
}
