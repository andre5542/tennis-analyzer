package tennis.engine.dsp

import kotlin.test.Test

class BiquadTest {
    @Test
    fun `sosfilt matches scipy on noise and an impulse`() {
        val fixture = Fixtures.load("/dsp/sosfilt.json")
        val sos = fixture["sos"].asDoubleMatrix()

        val noiseIn = fixture["noise_input"].asDoubleArray()
        val noiseExpected = fixture["noise_output"].asDoubleArray()
        val noiseActual = Biquad.sosfilt(sos, noiseIn)
        for (i in noiseExpected.indices) {
            assertRelClose(noiseExpected[i], noiseActual[i], rel = 1e-6, msg = "noise[$i]")
        }

        val impulseIn = fixture["impulse_input"].asDoubleArray()
        val impulseExpected = fixture["impulse_output"].asDoubleArray()
        val impulseActual = Biquad.sosfilt(sos, impulseIn)
        for (i in impulseExpected.indices) {
            assertRelClose(impulseExpected[i], impulseActual[i], rel = 1e-6, msg = "impulse[$i]")
        }
    }
}
