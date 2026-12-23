package tennis.engine.dsp

import kotlin.test.Test

class SavitzkyGolayTest {
    @Test
    fun `matches scipy savgol_filter mode=interp on a (T,2) track for both window sizes`() {
        val fixture = Fixtures.load("/dsp/savgol.json")
        val input = fixture["input"].asDoubleMatrix()

        for (case in fixture["cases"].asArray()) {
            val windowLength = case["window_length"].asInt()
            val polyorder = case["polyorder"].asInt()
            val expected = case["output"].asDoubleMatrix()
            val actual = SavitzkyGolay.filter2D(input, windowLength, polyorder)
            val label = "window=$windowLength"
            check(actual.size == expected.size) { "$label: length ${actual.size} != ${expected.size}" }
            for (i in expected.indices) {
                for (c in expected[i].indices) {
                    assertRelClose(expected[i][c], actual[i][c], msg = "$label row=$i col=$c")
                }
            }
        }
    }
}
