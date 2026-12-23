package tennis.engine.capture

import tennis.engine.capture.Framing.Advice
import tennis.engine.pose.Landmark
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class FramingTest {
    /** A player standing up: ankles at [feet], nose [body] above them, shares of the picture. */
    private fun standing(feet: Double, body: Double, centre: Double = 0.5, ankleSeen: Double = 0.9) = FloatArray(33 * 3).also { p ->
        fun put(j: Int, x: Double, y: Double, v: Double = 0.95) { p[3 * j] = x.toFloat(); p[3 * j + 1] = y.toFloat(); p[3 * j + 2] = v.toFloat() }
        put(Landmark.NOSE, centre, feet - body)
        put(Landmark.L_SHOULDER, centre + 0.04, feet - 0.83 * body); put(Landmark.R_SHOULDER, centre - 0.04, feet - 0.83 * body)
        put(Landmark.L_HIP, centre + 0.03, feet - 0.5 * body); put(Landmark.R_HIP, centre - 0.03, feet - 0.5 * body)
        put(Landmark.L_ANKLE, centre + 0.03, feet, ankleSeen); put(Landmark.R_ANKLE, centre - 0.03, feet - 0.005, ankleSeen)
    }

    private fun advice(feet: Double, body: Double, centre: Double = 0.5, angle: String = "side", ankleSeen: Double = 0.9) =
        Framing.look(standing(feet, body, centre, ankleSeen), angle, 1920).advice

    @Test
    fun `feet near the bottom and half a frame of sky is right`() {
        assertEquals(Advice.GOOD, advice(Framing.FEET_TARGET, 0.40))
        val v = Framing.look(standing(0.85, 0.40), "side", 1920)
        assertEquals(0.85 - 0.40 * 8.8 / 4.61, v.tossTop, 1e-3)
        assertTrue(v.tossTop > 0)
    }

    @Test
    fun `the advice this repo used to give loses the toss`() =
        assertEquals(Advice.TOO_CLOSE, advice(0.95, 0.65))

    @Test
    fun `a camera aimed too low is caught before filming`() {
        for ((feet, torso) in listOf(500.0 to 70.0, 460.0 to 70.0))
            assertEquals(Advice.AIM_UP, Framing.look(standing(feet / 1080, torso * 4.61 / 1080), "side", 1080).advice)
        assertEquals(Advice.GOOD, Framing.look(standing(860.0 / 1080, 70 * 4.61 / 1080), "side", 1080).advice)
    }

    @Test
    fun `each thing that can be wrong has its own advice`() {
        assertEquals(Advice.NOBODY, Framing.look(null, "side", 1920).advice)
        assertEquals(Advice.FEET_HIDDEN, advice(0.99, 0.40, ankleSeen = 0.1))
        assertEquals(Advice.FEET_HIDDEN, advice(1.08, 0.40))
        assertEquals(Advice.AIM_DOWN, advice(0.98, 0.40))
        assertEquals(Advice.TOO_FAR, advice(0.85, 0.12))
        assertEquals(Advice.AIM_LEFT, advice(0.85, 0.40, centre = 0.1))
        assertEquals(Advice.AIM_RIGHT, advice(0.85, 0.40, centre = 0.9))
    }

    @Test
    fun `behind the player the phone stands further back and dead centre`() {
        assertEquals(Advice.TOO_CLOSE, advice(0.85, 0.30, angle = "rear"))
        assertEquals(Advice.GOOD, advice(0.85, 0.23, angle = "rear"))
        assertEquals(Advice.AIM_RIGHT, advice(0.85, 0.23, centre = 0.65, angle = "rear"))
        assertEquals(Advice.GOOD, advice(0.85, 0.23, centre = 0.65, angle = "side"))
    }

    private fun level(roll: Double = 0.0, shake: Double = 0.0) = Level().apply {
        val r = Math.toRadians(roll)
        repeat(10) { add(-9.8 * Math.sin(r) + if (it % 2 == 0) shake else 0.0, 9.8 * Math.cos(r), 0.0) }
    }

    @Test
    fun `ready only after the player has stood there`() {
        val w = FramingWatch()
        for (t in 0L..1900 step 100) { w.add(Advice.GOOD, level(), t); assertFalse(w.ready) }
        w.add(Advice.GOOD, level(), 2000)
        assertTrue(w.ready)
        w.add(Advice.AIM_UP, level(), 2100)
        assertFalse(w.ready)
        assertEquals(Advice.GOOD, w.advice, "one misread frame does not change what is said")
        w.add(Advice.AIM_UP, level(), 2700)
        assertEquals(Advice.AIM_UP, w.advice)
    }

    @Test
    fun `a crooked or shaking phone is never ready`() {
        for ((l, want) in listOf(level(roll = 6.0) to Advice.LEANING, level(shake = 1.0) to Advice.UNSTEADY)) {
            val w = FramingWatch()
            for (t in 0L..5000 step 100) w.add(Advice.GOOD, l, t)
            assertFalse(w.ready)
            assertEquals(want, w.advice)
        }
        assertEquals(6.0, level(roll = 6.0).roll, 1e-6)
    }

    @Test
    fun `a knock is forgotten once the phone settles`() {
        val l = level(shake = 3.0)
        assertFalse(l.still)
        repeat(20) { l.add(0.0, 9.8, 0.0) }
        assertTrue(l.still)
        l.add(0.0, 0.1, 9.8)
        assertTrue(l.roll.isNaN(), "flat on its back it has no roll")
    }
}
