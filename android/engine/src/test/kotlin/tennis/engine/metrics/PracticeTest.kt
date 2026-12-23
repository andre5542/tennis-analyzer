package tennis.engine.metrics

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PracticeTest {
    private fun row(id: String, median: Double, iqr: Double, n: Int = 20) = Metrics.Row(id, id, "", median, iqr, median - iqr, median + iqr, n)
    private fun ids(r: Practice.Report) = r.practise.map { it.id }

    @Test
    fun `only what is wrong on most serves is worth practising`() {
        val r = Practice.report(listOf(
            row("trophy_elbow_h", -0.30, 0.10), row("contact_elbow_ang", 150.0, 40.0), row("drop_elbow_ang", 100.0, 8.0),
            row("toss_forward", 0.4, 0.2), row("min_knee_ang", 170.0, 2.0)), null, "side", 60.0)
        // The arm varies too much to call bent, and no knee angle is right or wrong here.
        assertEquals(listOf("trophy_elbow_h", "drop_elbow_ang"), ids(r))
        assertEquals("trophy", r.practise[0].moment)
        assertTrue(r.practise.all { it.since == null })
    }

    @Test
    fun `an elbow already up is not something to raise further`() {
        val r = Practice.report(listOf(row("trophy_elbow_h", 0.20, 0.04)), listOf(row("trophy_elbow_h", 0.40, 0.04)), "side", 60.0)
        assertTrue(r.practise.isEmpty() && r.better.isEmpty() && r.worse.isEmpty())
    }

    @Test
    fun `a change is told only when it is bigger than the margin of error`() {
        fun since(before: Double, now: Double, iqr: Double) =
            Practice.report(listOf(row("trophy_elbow_h", now, iqr)), listOf(row("trophy_elbow_h", before, iqr)), "side", 60.0)
        assertEquals(Practice.Since.BETTER, since(-0.50, -0.30, 0.10).practise.single().since)
        assertEquals(Practice.Since.WORSE, since(-0.10, -0.30, 0.10).practise.single().since)
        assertEquals(Practice.Since.SAME, since(-0.34, -0.30, 0.10).practise.single().since)
        since(-0.30, 0.02, 0.10).let { assertEquals(listOf("trophy_elbow_h"), it.better); assertTrue(it.practise.isEmpty(), "done is not to do") }
    }

    @Test
    fun `a slow video or a view from behind judges less`() {
        val rows = listOf(row("trophy_elbow_h", -0.30, 0.10), row("contact_elbow_ang", 140.0, 6.0), row("drop_elbow_ang", 120.0, 8.0))
        assertEquals(3, ids(Practice.report(rows, null, "side", 60.0)).size)
        Practice.report(rows, null, "side", 30.0).let {
            assertEquals(listOf("trophy_elbow_h"), ids(it))
            assertEquals(listOf("drop_elbow_ang", "contact_elbow_ang"), it.unjudged)
        }
        assertEquals(listOf("trophy_elbow_h"), ids(Practice.report(rows, null, "rear", 60.0)))
        assertEquals(null, Practice.report(rows, rows, "side", 60.0, fpsBefore = 30.0).practise.first { it.id == "contact_elbow_ang" }.since)
    }

    @Test
    fun `too few serves say nothing, a loose toss says so`() {
        assertFalse(Practice.report(listOf(row("trophy_elbow_h", -0.9, 0.1, n = 4)), null, "side", 60.0).enough)
        assertEquals(listOf("toss_height"), ids(Practice.report(listOf(row("toss_height", 0.8, 0.4)), null, "rear", 30.0)))
        assertTrue(Practice.report(listOf(row("toss_height", 0.8, 0.2)), null, "rear", 30.0).let { it.enough && it.practise.isEmpty() })
    }

    @Test
    fun `the serve shown is the usual one`() {
        val v = listOf(3.0, 1.0, 2.1, 9.0).map { mapOf("a" to it) } + mapOf("b" to 2.0)
        assertEquals(2, Practice.typical(v, "a"))
        assertEquals(null, Practice.typical(v, "c"))
    }
}
