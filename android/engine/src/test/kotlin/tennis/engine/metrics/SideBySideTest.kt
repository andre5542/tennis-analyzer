package tennis.engine.metrics

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SideBySideTest {
    /** Every second frame of a 60 a second video, and the trophy's own. */
    private val now = SideBySide.Strip(((40..160 step 2) + 71).sorted(), 100, 60.0)
    /** An older one at 30, that starts later before contact and ends sooner. */
    private val then = SideBySide.Strip((905..940).toList(), 930, 30.0)

    @Test
    fun `both are at contact together and as far from it at any time`() {
        assertEquals(100, now.at(0.0)); assertEquals(930, then.at(0.0))
        for (t in SideBySide.times(now, then)) {
            assertTrue(abs(now.time(now.at(t)) - t) <= 0.5 / 30 + 1e-9)
            assertTrue(abs(then.time(then.at(t)) - t) <= 0.5 / 30 + 1e-9, "$t")
        }
    }

    @Test
    fun `only what both have, in order, with nothing skipped`() {
        val t = SideBySide.times(now, then)
        assertEquals(t.sorted(), t)
        assertTrue(0.0 in t)
        assertEquals(-25 / 30.0, t.first(), 1e-9); assertEquals(10 / 30.0, t.last(), 1e-9)
        assertTrue(now.time(71) in t, "the trophy's own picture is skipped")
        assertEquals(t, SideBySide.times(then, now))
        assertEquals(emptyList(), SideBySide.times(now, SideBySide.Strip(emptyList(), 0, 30.0)))
        assertEquals(listOf(0.0), SideBySide.times(SideBySide.Strip(listOf(5), 5, 30.0), now))
    }

    @Test
    fun `the serve shown is the least unusual over all its numbers`() {
        val serves = listOf(1.0 to 10.0, 2.0 to 30.0, 3.0 to 20.0, 9.0 to 21.0, 2.5 to 60.0).map { (a, b) -> mapOf("a" to a, "b" to b) }
        assertEquals(2, SideBySide.mostUsual(serves))
        // One that was hardly read does not win by saying little.
        assertEquals(2, SideBySide.mostUsual(serves + mapOf("a" to 2.75)))
        assertEquals(0, SideBySide.mostUsual(listOf(emptyMap())))
        assertEquals(null, SideBySide.mostUsual(emptyList()))
    }
}
