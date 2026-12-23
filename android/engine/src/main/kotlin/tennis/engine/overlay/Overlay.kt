package tennis.engine.overlay

import tennis.engine.pose.Landmark
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/** What a mark is for; the screen picks the colour. */
enum class Ink { SKELETON, MEASURE, REFERENCE, TARGET }

sealed interface Mark {
    val ink: Ink

    data class Line(val x1: Float, val y1: Float, val x2: Float, val y2: Float, override val ink: Ink,
                    val arrow: Boolean = false) : Mark

    data class Ring(val x: Float, val y: Float, val r: Float, override val ink: Ink, val filled: Boolean = false) : Mark
}

/**
 * Port of `tennis/overlay.py`'s geometry: what to draw on a checkpoint picture so its number can
 * be read as a shape. It returns marks in the picture's own pixels and draws nothing, so all of it
 * is tested without a device and the screen can switch each layer on and off.
 *
 * Targets are built from the player's own limbs, never a borrowed silhouette, and say nothing when
 * the joint is already there (CLAUDE.md, "Showing a finding to the player").
 */
class Overlay(private val points: FloatArray, private val w: Int, private val h: Int, rightHanded: Boolean) {
    private val shoulder = if (rightHanded) Landmark.R_SHOULDER else Landmark.L_SHOULDER
    private val elbow = if (rightHanded) Landmark.R_ELBOW else Landmark.L_ELBOW
    private val wrist = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST

    // Sizes in the desktop's drawings suit a crop about 700 px tall.
    private val unit = max(1f, h / 700f)

    private class P(val x: Float, val y: Float)

    private fun at(lm: Int): P? {
        val x = points[2 * lm]
        val y = points[2 * lm + 1]
        return if (x.isFinite() && y.isFinite()) P(x, y) else null
    }

    fun skeleton(): List<Mark> = buildList {
        for ((a, b) in BONES) {
            val p = at(a) ?: continue
            val q = at(b) ?: continue
            add(Mark.Line(p.x, p.y, q.x, q.y, Ink.SKELETON))
        }
        for (j in BONES.flatMap { listOf(it.first, it.second) }.distinct()) at(j)?.let {
            add(Mark.Ring(it.x, it.y, 4 * unit, Ink.SKELETON, filled = true))
        }
    }

    /** The geometry the checkpoint's own number describes. */
    fun measure(checkpoint: String): List<Mark> {
        val s = at(shoulder)
        val e = at(elbow)
        val k = at(wrist)
        return when (checkpoint) {
            // Elbow height is measured from a level line through the shoulder.
            "trophy" -> if (s == null || e == null) emptyList() else listOf(
                Mark.Line(0f, s.y, w.toFloat(), s.y, Ink.REFERENCE),
                Mark.Line(e.x, s.y, e.x, e.y, Ink.MEASURE),
                Mark.Ring(e.x, e.y, 7 * unit, Ink.MEASURE),
            )
            "racket_drop" -> if (s == null || e == null || k == null) emptyList() else listOf(
                Mark.Line(s.x, s.y, e.x, e.y, Ink.MEASURE),
                Mark.Line(e.x, e.y, k.x, k.y, Ink.MEASURE),
                Mark.Ring(e.x, e.y, 8 * unit, Ink.MEASURE),
            )
            "contact" -> if (s == null || k == null) emptyList() else listOf(
                Mark.Line(0f, s.y, w.toFloat(), s.y, Ink.REFERENCE),
                Mark.Line(k.x, s.y, k.x, k.y, Ink.MEASURE, arrow = true),
            )
            "follow_through" -> midline(k)
            else -> emptyList()
        }
    }

    /** The body's midline from shoulders to ankles, never the whole picture: outside the body it means nothing. */
    private fun midline(k: P?): List<Mark> {
        val hips = listOfNotNull(at(Landmark.L_HIP), at(Landmark.R_HIP))
        val ends = listOfNotNull(at(Landmark.L_SHOULDER), at(Landmark.R_SHOULDER), at(Landmark.L_ANKLE), at(Landmark.R_ANKLE))
        if (hips.isEmpty() || ends.isEmpty()) return emptyList()
        val x = hips.map { it.x }.average().toFloat()
        return buildList {
            add(Mark.Line(x, max(0f, ends.minOf { it.y }), x, min(h.toFloat(), ends.maxOf { it.y }), Ink.REFERENCE))
            if (k != null) {
                add(Mark.Line(x, k.y, k.x, k.y, Ink.MEASURE))
                add(Mark.Ring(k.x, k.y, 7 * unit, Ink.MEASURE))
            }
        }
    }

    class Target(val text: String, val marks: List<Mark>)

    /** Where the joint should be, with an arrow to it; null when it is there already or cannot be seen. */
    fun target(checkpoint: String): Target? {
        val s = at(shoulder) ?: return null
        val e = at(elbow) ?: return null
        return when (checkpoint) {
            "trophy" ->
                if (e.y - s.y <= 2 * unit) null
                else Target("Elbow up to shoulder height", aim(e, P(e.x, s.y)))
            "contact" -> {
                val k = at(wrist) ?: return null
                val reach = hypot(e.x - s.x, e.y - s.y) + hypot(k.x - e.x, k.y - e.y)
                val to = P(s.x, s.y - reach)
                if (hypot(k.x - to.x, k.y - to.y) <= 6 * unit) null
                else Target("Arm straight, wrist over the shoulder", aim(k, to))
            }
            else -> null
        }
    }

    private fun aim(from: P, to: P) = listOf(
        Mark.Ring(to.x, to.y, 9 * unit, Ink.TARGET),
        Mark.Line(to.x - 13 * unit, to.y, to.x + 13 * unit, to.y, Ink.TARGET),
        Mark.Line(from.x, from.y, to.x, to.y, Ink.TARGET, arrow = true),
    )

    companion object {
        /**
         * Checkpoints with a target the port can draw. `overlay.py` has one for the racket drop as
         * well, but it points at the racket's tip, which nothing here tracks yet.
         */
        val TARGETS = listOf("trophy", "contact")

        val BONES = listOf(
            11 to 12, 11 to 13, 13 to 15, 12 to 14, 14 to 16, 11 to 23, 12 to 24, 23 to 24,
            23 to 25, 25 to 27, 24 to 26, 26 to 28,
        )
    }
}
