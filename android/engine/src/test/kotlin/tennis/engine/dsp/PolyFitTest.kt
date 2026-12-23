package tennis.engine.dsp

import kotlin.test.Test

class PolyFitTest {
    @Test
    fun `free parabola matches np polyfit`() {
        val fixture = Fixtures.load("/dsp/polyfit.json")["free_parabola"]
        val f = fixture["f"].asDoubleArray()
        val y = fixture["y"].asDoubleArray()
        val expected = fixture["expected_coef"].asDoubleArray()
        val actual = PolyFit.polyfit(f, y, 2)
        for (i in expected.indices) assertRelClose(expected[i], actual[i], msg = "coef[$i]")
    }

    @Test
    fun `pinned parabola matches the fixed-quadratic-term shape ball py uses`() {
        val fixture = Fixtures.load("/dsp/polyfit.json")["pinned_parabola"]
        val f = fixture["f"].asDoubleArray()
        val y = fixture["y"].asDoubleArray()
        val fixedA = fixture["fixed_a"].asDouble()
        val y2 = DoubleArray(f.size) { y[it] - fixedA * f[it] * f[it] }
        val actual = PolyFit.polyfit(f, y2, 1)
        assertRelClose(fixture["expected_b"].asDouble(), actual[0], msg = "b")
        assertRelClose(fixture["expected_c"].asDouble(), actual[1], msg = "c")
    }

    @Test
    fun `decay fit keeps highest-power-first coefficient order`() {
        val fixture = Fixtures.load("/dsp/polyfit.json")["decay_fit"]
        val t = fixture["t"].asDoubleArray()
        val s = fixture["s"].asDoubleArray()
        val expected = fixture["expected_coef_highest_first"].asDoubleArray()
        val actual = PolyFit.polyfit(t, s, 2)
        for (i in expected.indices) assertRelClose(expected[i], actual[i], msg = "coef[$i]")
    }
}
