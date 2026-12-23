package tennis.engine.overlay

import tennis.engine.events.Events
import tennis.engine.pose.Landmark
import kotlin.math.hypot
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class OverlayTest {
    private val w = 540
    private val h = 700

    /** A standing player; [move] says where a landmark is instead, null for unseen. */
    private fun body(vararg move: Pair<Int, Pair<Float, Float>?>): FloatArray {
        val at = mutableMapOf<Int, Pair<Float, Float>?>(
            Landmark.NOSE to (270f to 180f),
            Landmark.L_SHOULDER to (240f to 240f), Landmark.R_SHOULDER to (300f to 240f),
            Landmark.L_ELBOW to (220f to 170f), Landmark.R_ELBOW to (360f to 280f),
            Landmark.L_WRIST to (215f to 100f), Landmark.R_WRIST to (380f to 210f),
            Landmark.L_HIP to (250f to 400f), Landmark.R_HIP to (290f to 400f),
            Landmark.L_KNEE to (250f to 510f), Landmark.R_KNEE to (295f to 510f),
            Landmark.L_ANKLE to (250f to 620f), Landmark.R_ANKLE to (295f to 625f),
        )
        at.putAll(move)
        return FloatArray(Landmark.COUNT * 2) { i -> at[i / 2]?.let { if (i % 2 == 0) it.first else it.second } ?: Float.NaN }
    }

    @Test
    fun `every checkpoint draws what its number measures`() {
        for (c in Events.CHECKPOINTS) assertTrue(Overlay(body(), w, h, true).measure(c).isNotEmpty(), c)
    }

    @Test
    fun `every declared target draws`() {
        // `contact` was declared on the desktop for months with nothing drawing it (CLAUDE.md).
        for (c in Overlay.TARGETS) {
            val t = assertNotNull(Overlay(body(), w, h, true).target(c), c)
            assertTrue(t.marks.any { it is Mark.Line && it.arrow }, "$c has an arrow")
            assertTrue(t.text.isNotBlank())
        }
        for (c in Events.CHECKPOINTS - Overlay.TARGETS.toSet()) assertNull(Overlay(body(), w, h, true).target(c), c)
    }

    @Test
    fun `nothing is said when the joint is already there`() {
        assertNull(Overlay(body(Landmark.R_ELBOW to (360f to 238f)), w, h, true).target("trophy"))
        val straight = body(Landmark.R_ELBOW to (300f to 160f), Landmark.R_WRIST to (300f to 80f))
        assertNull(Overlay(straight, w, h, true).target("contact"))
    }

    @Test
    fun `the contact target is the player's own reach, straight above the shoulder`() {
        val t = Overlay(body(), w, h, true).target("contact")!!
        val ring = t.marks.filterIsInstance<Mark.Ring>().single()
        val reach = hypot(60f, 40f) + hypot(20f, 70f)
        assertEquals(300f, ring.x)
        assertEquals((240f - reach).toDouble(), ring.y.toDouble(), 0.01)
    }

    @Test
    fun `a left-hander is measured on the left arm`() {
        val line = Overlay(body(), w, h, false).measure("racket_drop").first() as Mark.Line
        assertEquals(240f to 240f, line.x1 to line.y1)
    }

    @Test
    fun `unseen joints are left out, not drawn at zero`() {
        val o = Overlay(body(Landmark.R_WRIST to null, Landmark.R_ANKLE to null), w, h, true)
        assertTrue(o.measure("contact").isEmpty())
        assertNull(o.target("contact"))
        assertEquals(10, o.skeleton().count { it is Mark.Line })
        assertTrue(o.skeleton().none { it is Mark.Ring && it.x == 0f })
        val mid = o.measure("follow_through").single() as Mark.Line
        assertEquals(620f, mid.y2)          // the ankle that was seen
    }
}
