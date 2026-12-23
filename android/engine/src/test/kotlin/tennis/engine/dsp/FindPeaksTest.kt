package tennis.engine.dsp

import kotlin.test.Test
import kotlin.test.assertEquals

class FindPeaksTest {
    @Test
    fun `matches scipy's height plus distance peak picking`() {
        val fixture = Fixtures.load("/dsp/find_peaks.json")
        val onset = fixture["onset"].asDoubleArray()
        val threshold = fixture["threshold"].asDouble()
        val distance = fixture["distance"].asInt()
        val expectedIndices = fixture["expected_peak_indices"].asArray().map { it.asInt() }
        val expectedHeights = fixture["expected_peak_heights"].asDoubleArray()

        val result = FindPeaks.findPeaks(onset, threshold, distance)

        assertEquals(expectedIndices, result.indices.toList())
        for (i in expectedHeights.indices) {
            assertRelClose(expectedHeights[i], result.heights[i], msg = "height[$i]")
        }
    }
}
