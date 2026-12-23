package tennis.engine.metrics

import kotlin.math.abs
import kotlin.math.hypot

/**
 * This session against the last one like it: `progress.py`'s rules for the phone.
 *
 * Camera height matters as much and cannot be read from a video, so the screen has to say it.
 */
object History {
    class Key(val id: String, val recordedAt: Long, val angle: String, val rightHanded: Boolean, val algoVersion: Int)

    /** The newest earlier session that can be compared with [current], or null. */
    fun previous(all: List<Key>, current: Key): Key? = all.filter {
        it.id != current.id && it.recordedAt < current.recordedAt && it.angle == current.angle &&
            it.rightHanded == current.rightHanded && it.algoVersion == current.algoVersion
    }.maxByOrNull { it.recordedAt }

    /**
     * How a median moved. [clear] is true when it moved by more than the two medians' [Metrics.Row.margin]
     * together: less than that and two sessions of the same serve would differ as much. It says the
     * number moved, never that the serve got better.
     */
    class Change(val id: String, val before: Double, val delta: Double, val clear: Boolean)

    /** `index.MIN_N`: with fewer, a median and its spread are too loose to say anything moved. */
    const val MIN_SERVES = 5

    fun margin(a: Metrics.Row, b: Metrics.Row) = hypot(a.margin, b.margin)

    fun changes(now: List<Metrics.Row>, before: List<Metrics.Row>): Map<String, Change> {
        val old = before.associateBy { it.id }
        return now.mapNotNull { r ->
            old[r.id]?.takeIf { minOf(it.n, r.n) >= MIN_SERVES }?.let { b ->
                val d = r.median - b.median
                r.id to Change(r.id, b.median, d, abs(d) > margin(r, b))
            }
        }.toMap()
    }
}
