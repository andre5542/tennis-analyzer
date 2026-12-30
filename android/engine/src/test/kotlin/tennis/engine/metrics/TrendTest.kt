package tennis.engine.metrics

import java.util.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TrendTest {
    private fun key(i: Int, angle: String = "side", right: Boolean = true, algo: Int = 1) = History.Key("$angle-$right-$algo-$i", 1000L * i, angle, right, algo)
    private fun knee(median: Double, iqr: Double = 6.0, n: Int = 12) = Metrics.Row("min_knee_ang", "", "deg", median, iqr, 0.0, 0.0, n)

    private fun trend(rows: List<Metrics.Row>, topic: Trend.Topic = Trend.Topic.LEGS) =
        rows.mapIndexed { i, r -> key(i) to listOf(r) }.let { Trend.of(topic, it, it.last().first) }

    /** Sessions of [serves] serves, 8 degrees apart from each other, on days that are [days] degrees apart. */
    private fun played(rnd: Random, sessions: Int, days: Double, gain: Double, serves: Int = 12) = trend(List(sessions) { i ->
        val day = 120 + gain * i + days * rnd.nextGaussian()
        val v = DoubleArray(serves) { day + 8 * rnd.nextGaussian() }
        knee(Stats.median(v), Stats.iqr(v), serves)
    })

    @Test
    fun `a small steady gain no two sessions show is found over many`() {
        val rows = List(10) { knee(126.0 - 1.2 * it) }
        val steps = rows.zipWithNext { a, b -> History.changes(listOf(b), listOf(a)).getValue("min_knee_ang").clear }
        assertFalse(steps.any { it })
        val r = trend(rows)
        assertEquals(Trend.Move.DOWN, r.move)
        assertEquals(-10.8, r.delta, 1e-9)
        val rnd = Random(1)
        val found = (1..500).count { played(rnd, 12, 2.0, -1.2).move == Trend.Move.DOWN }
        assertTrue(found > 400, "$found of 500")
    }

    @Test
    fun `noise is rarely called a change, even with good and bad days`() {
        val rnd = Random(2)
        for (sessions in listOf(3, 4, 6, 10, 16)) for (days in listOf(0.0, 5.0)) {
            val called = (1..2000).count { played(rnd, sessions, days, 0.0).move != Trend.Move.NONE }
            assertTrue(called <= 120, "$called of 2000 with $sessions sessions, days $days apart")
        }
    }

    @Test
    fun `one or two sessions say nothing, however far apart`() {
        assertEquals(Trend.Move.TOO_FEW, trend(listOf(knee(140.0))).move)
        assertEquals(Trend.Move.TOO_FEW, trend(listOf(knee(140.0), knee(90.0))).move)
        // With three, the line has to be very straight.
        assertEquals(Trend.Move.NONE, trend(listOf(knee(140.0), knee(120.0), knee(115.0))).move)
        assertEquals(Trend.Move.DOWN, trend(listOf(knee(140.0), knee(120.0), knee(100.0))).move)
    }

    @Test
    fun `a change too small for a word is not called one`() {
        assertEquals(Trend.Move.NONE, trend(List(10) { knee(120.0 + it * 0.4, iqr = 0.1) }).move)
    }

    @Test
    fun `only sessions that can be compared count, up to this one, oldest first`() {
        fun s(k: History.Key, r: Metrics.Row = knee(120.0)) = k to listOf(r)
        val now = key(9)
        val r = Trend.of(Trend.Topic.LEGS, listOf(
            s(now), s(key(10)), s(key(3, angle = "rear")), s(key(4, right = false)), s(key(5, algo = 0)),
            s(key(6), knee(60.0, n = 4)), key(7) to emptyList(), s(key(8)), s(key(2)),
        ), now)
        assertEquals(listOf(key(2).id, key(8).id, now.id), r.points.map { it.key.id })
    }

    @Test
    fun `a session without the number is not one of the points`() {
        val all = List(4) { key(it) to if (it == 3) emptyList() else listOf(knee(120.0)) }
        assertEquals(listOf(0L, 1000L, 2000L), Trend.of(Trend.Topic.LEGS, all, all.last().first).points.map { it.key.recordedAt })
    }

    @Test
    fun `each topic is a number the camera could see, or nothing`() {
        assertEquals("toss_forward", Trend.Topic.CONTACT.id("side"))
        assertEquals("toss_side", Trend.Topic.CONTACT.id("rear"))
        for (t in Trend.Topic.entries) for (angle in listOf("side", "rear"))
            t.id(angle)?.let { id -> assertTrue(angle in Metrics.LABELS.first { it.id == id }.angles) }
        val behind = List(5) { key(it, angle = "rear") to listOf(knee(140.0 - 10 * it)) }
        val r = Trend.of(Trend.Topic.LEGS, behind, behind.last().first)
        assertTrue(r.points.isEmpty())
        assertEquals(Trend.Move.TOO_FEW, r.move)
    }
}
