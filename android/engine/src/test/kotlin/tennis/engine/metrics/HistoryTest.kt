package tennis.engine.metrics

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class HistoryTest {
    private fun key(id: String, at: Long, angle: String = "side", right: Boolean = true, algo: Int = 1) =
        History.Key(id, at, angle, right, algo)

    @Test
    fun `only a session that can be compared counts as an earlier one`() {
        val now = key("now", 100)
        val all = listOf(
            now, key("rear", 95, angle = "rear"), key("left", 94, right = false), key("old-code", 93, algo = 0),
            key("later", 120), key("good", 80), key("older", 10),
        )
        assertEquals(listOf("older", "good"), History.earlier(all, now).map { it.id })
        assertTrue(History.earlier(listOf(now, key("rear", 5, angle = "rear")), now).isEmpty())
    }

    private fun row(id: String, median: Double, iqr: Double, n: Int = 9) = Metrics.Row(id, id, "deg", median, iqr, 0.0, 0.0, n)

    @Test
    fun `three serves are not enough to say anything moved`() {
        assertTrue(History.changes(listOf(row("a", 160.0, 6.0, n = 3)), listOf(row("a", 120.0, 6.0))).isEmpty())
        assertEquals(1, History.changes(listOf(row("a", 160.0, 6.0, n = 5)), listOf(row("a", 120.0, 6.0))).size)
    }

    @Test
    fun `a move inside the margin of error is not called a change`() {
        val c = History.changes(
            listOf(row("a", 160.0, 6.0), row("b", 160.0, 6.0), row("new", 1.0, 1.0)),
            listOf(row("a", 158.0, 4.0), row("b", 150.0, 12.0), row("gone", 1.0, 1.0)),
        )
        assertEquals(setOf("a", "b"), c.keys)
        assertEquals(2.0, c.getValue("a").delta)
        assertFalse(c.getValue("a").clear)
        assertTrue(c.getValue("b").clear)
    }
}
