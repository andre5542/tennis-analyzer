package tennis.engine.metrics

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Two serves of two sessions on one clock. It starts at contact, the one moment that is timed from
 * the sound, and runs in seconds: the videos need not have the same frame rate.
 */
object SideBySide {
    /** One serve's pictures, by frame number, in order. */
    class Strip(val frames: List<Int>, val contact: Int, val fps: Double) {
        fun time(frame: Int) = (frame - contact) / fps
        /** The picture nearest to [t] seconds from contact. */
        fun at(t: Double): Int = frames.minBy { abs(time(it) - t) }
    }

    /**
     * The moments to step through, in seconds from contact: those both serves have pictures of, and
     * every picture of the one that has more. Outside them one side would stand still.
     */
    fun times(a: Strip, b: Strip): List<Double> {
        if (a.frames.isEmpty() || b.frames.isEmpty()) return emptyList()
        val from = max(a.time(a.frames.first()), b.time(b.frames.first()))
        val to = min(a.time(a.frames.last()), b.time(b.frames.last()))
        val inside = listOf(a, b).map { s -> s.frames.map(s::time).filter { it in from..to } }
        return inside.maxBy { it.size }
    }

    /**
     * The serve that stands for a session when no one number is asked about: the least unusual one
     * over all of them. A number it lacks counts as one spread away, or a serve that was hardly
     * read would win.
     */
    fun mostUsual(serves: List<Map<String, Double>>): Int? {
        if (serves.isEmpty()) return null
        val usual = serves.flatMap { it.keys }.distinct().mapNotNull { id ->
            val v = serves.mapNotNull { it[id] }.toDoubleArray()
            Stats.iqr(v).takeIf { it > 0 }?.let { spread -> Triple(id, Stats.median(v), spread) }
        }
        return serves.indices.minBy { i -> usual.sumOf { (id, mid, spread) -> serves[i][id]?.let { min(abs(it - mid) / spread, 3.0) } ?: 1.0 } }
    }
}
