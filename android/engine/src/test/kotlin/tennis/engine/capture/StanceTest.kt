package tennis.engine.capture

import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class StanceTest {
    /** [body] is nose to ankle in pixels, frame by frame; feet at y = 900, centred on [x]. */
    private fun track(x: Double, vararg body: Double) = PoseTrack(1, 0, 10.0,
        Array(body.size) { t -> Array(Landmark.COUNT) { j -> doubleArrayOf(x, if (j == Landmark.NOSE) 900 - body[t] else 900.0) } },
        Array(body.size) { DoubleArray(Landmark.COUNT) { 1.0 } })

    @Test
    fun `the tallest moment of the wait, as shares of the picture`() {
        // Bent over the bounce, up, bent again; the last frame is later than the wait and taller still.
        val p = Stance.of(track(540.0, 300.0, 400.0, 350.0, *DoubleArray(9) { 300.0 }, 500.0), 1080, 1920)!!
        assertEquals(500.0 / 1920, p[2 * Landmark.NOSE + 1].toDouble(), 1e-6)
        assertEquals(0.5, p[2 * Landmark.L_ANKLE].toDouble(), 1e-6)
        assertNull(Stance.of(track(540.0, Double.NaN, Double.NaN), 1080, 1920))
    }

    @Test
    fun `one serve from another place does not move the outline`() {
        val all = listOf(500.0, 510.0, 520.0, 900.0).map { Stance.of(track(it, 400.0), 1080, 1920)!! }
        assertTrue(all[2] === Stance.typical(all))
        assertNull(Stance.typical(emptyList()))
    }
}
