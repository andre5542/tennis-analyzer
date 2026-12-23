package tennis.engine.segment

import tennis.engine.audio.Transient
import kotlin.math.abs

/**
 * Port of `tennis/segment.py`'s `_group`/`_split`/`_cluster`. Port the
 * comments too where they carry the evidence -- see the Python source for
 * the full story (CLAUDE.md's "a chain of ball bounces bridges the quiet"
 * trap is this file).
 */
object Cluster {
    const val CLUSTER_GAP = 1.6
    const val MIN_STRENGTH = 0.45

    /** Runs of transients separated by `gap` seconds of quiet. */
    fun group(
        transients: List<Transient>,
        gap: Double = CLUSTER_GAP,
        minStrength: Double = MIN_STRENGTH,
    ): List<List<Transient>> {
        val strong = transients.filter { it.strength >= minStrength }
        if (strong.isEmpty()) return emptyList()

        val groups = mutableListOf<MutableList<Transient>>()
        var current = mutableListOf(strong[0])
        for (t in strong.drop(1)) {
            if (t.time - current.last().time > gap) {
                groups.add(current)
                current = mutableListOf(t)
            } else {
                current.add(t)
            }
        }
        groups.add(current)
        return groups
    }

    /**
     * Sub-groups when one cluster holds more than one strike: non-maximum suppression on strength at
     * the same `gap`, then each original transient is assigned to the peak that SUPPRESSED it -- the
     * strongest one within `gap` -- not the nearest one.
     */
    fun split(group: List<Transient>, gap: Double): List<List<Transient>> {
        if (group.size < 2) return listOf(group)

        val peaks = mutableListOf<Transient>()
        for (t in group.sortedByDescending { it.strength }) {
            if (peaks.all { abs(t.time - it.time) >= gap }) peaks.add(t)
        }
        if (peaks.size < 2) return listOf(group)

        val orderedPeaks = peaks.sortedBy { it.time }
        val subs = List(orderedPeaks.size) { mutableListOf<Transient>() }
        for (t in group) {
            val within = orderedPeaks.indices.filter { abs(t.time - orderedPeaks[it].time) < gap }
            val best = if (within.isNotEmpty()) {
                within.maxBy { orderedPeaks[it].strength }
            } else {
                orderedPeaks.indices.minBy { abs(t.time - orderedPeaks[it].time) }
            }
            subs[best].add(t)
        }
        return subs.filter { it.isNotEmpty() }
    }

    /** Per-serve groups: quiet-separated runs, then split where one run held more than one strike. */
    fun cluster(
        transients: List<Transient>,
        gap: Double = CLUSTER_GAP,
        minStrength: Double = MIN_STRENGTH,
    ): List<List<Transient>> = group(transients, gap, minStrength).flatMap { split(it, gap) }
}
