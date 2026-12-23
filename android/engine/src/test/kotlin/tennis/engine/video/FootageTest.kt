package tennis.engine.video

import kotlin.math.sin
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FootageTest {
    private val w = 320
    private val h = 180

    /** A fence and trees under a flat sky, seen from [ox], [oy], with a player at [px] and some sensor noise. */
    private fun scene(ox: Int = 0, oy: Int = 0, px: Int = 150, light: Double = 1.0, seed: Int = 1): Gray {
        val r = Random(seed)
        return Gray(w, h, DoubleArray(w * h) { i ->
            val x = i % w + ox; val y = i / w + oy
            val back = if (y < 70) 200.0 else 100 + 35 * sin(x * 0.31 + sin(y * 0.2) * 3) + 25 * sin(y * 0.43 + x * 0.05)
            val v = if (i % w in px..px + 30 && i / w in 60..160) 30.0 + 20 * sin(i * 0.7) else back
            v * light + r.nextDouble(-2.0, 2.0)
        })
    }

    @Test
    fun `a player moving is not a camera moving`() {
        val s = CameraMotion.between(scene(px = 100), scene(px = 180, seed = 2))!!
        assertEquals(0 to 0, s.dx to s.dy)
        assertFalse(Footage.moved(s))
    }

    @Test
    fun `the background gives the shift away, whatever the light does`() {
        val s = CameraMotion.between(scene(), scene(ox = 4, oy = -3, light = 0.8, seed = 2))!!
        assertEquals(-4 to 3, s.dx to s.dy)
        assertTrue(Footage.moved(s))
        assertFalse(Footage.moved(CameraMotion.between(scene(), scene(ox = 1, seed = 2))), "a pixel is wind")
        assertTrue(Footage.moved(CameraMotion.between(scene(), scene(ox = 90, oy = 40, seed = 2))), "somewhere else altogether")
        assertNull(CameraMotion.between(Gray(w, h, DoubleArray(w * h) { 200.0 }), scene()), "nothing but sky")
    }

    private fun look(at: Double, vararg ox: Int) = at to ox.mapIndexed { i, o -> scene(ox = o, seed = i + 10) }

    @Test
    fun `one knock is told apart from a camera in the hand`() {
        val knocked = Footage.of(30.0, false, 0.0, 1, listOf(look(1.0, 0, 0, 0), look(60.0, 0, 0, 0), look(120.0, 5, 5, 5), look(180.0, 5, 5, 5)))
        assertFalse(knocked.unsteady)
        assertEquals(listOf(120.0), knocked.movedAt)
        val held = Footage.of(30.0, false, 0.0, 1, listOf(look(1.0, 0, 3, 5), look(60.0, 2, 6, 1), look(120.0, 0, 0, 0)))
        assertTrue(held.unsteady)
        assertTrue(held.movedAt.isEmpty())
        assertTrue(Footage.of(60.0, false, 60.0, 1, listOf(look(1.0, 0, 0), look(9.0, 0, 1))).let { !it.unsteady && it.movedAt.isEmpty() && it.slowed == 1.0 })
    }

    /** Pictures that differ from each other wherever the thing in them moved. */
    private fun film(vararg shown: Int) = shown.map { n -> Gray(160, 160, DoubleArray(160 * 160) { if (it % 160 in n * 3 % 150..n * 3 % 150 + 6) 200.0 else 60.0 }) }

    @Test
    fun `pictures shown twice are slow motion, an empty court is not`() {
        assertEquals(2, Repeats.factor(listOf(film(*IntArray(40) { it / 2 }))))
        assertEquals(4, Repeats.factor(listOf(film(*IntArray(48) { it / 4 }))))
        assertEquals(1, Repeats.factor(listOf(film(*IntArray(40) { it }))))
        assertEquals(1, Repeats.factor(listOf(film(*IntArray(40) { 7 }))))
        // 25 pictures a second stored as 30: every fifth one twice.
        assertEquals(1, Repeats.factor(listOf(film(*IntArray(48) { it * 5 / 6 }))))
        // Someone standing about, moving now and then.
        assertEquals(1, Repeats.factor(listOf(film(1, 1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 4, 4, 5, 6, 7, 7, 7, 8, 8, 8, 8, 8, 9))))
    }

    @Test
    fun `the phone's own word on slow motion`() {
        assertEquals(4.0, Footage.slowed(30.0, 120.0, 1), 1e-9)
        assertEquals(1.0, Footage.slowed(59.94, 60.0, 1), 1e-9)
        assertEquals(1.0, Footage.slowed(30.0, 0.0, 1), 1e-9)
        assertEquals(2.0, Footage.slowed(30.0, 30.0, 2), 1e-9)
    }
}
