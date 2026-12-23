package tennis.engine.metrics

import kotlin.math.max

/**
 * What a session says to work on, and nothing it does not say.
 *
 * Only numbers with a target somewhere in this project are judged: the two `overlay.py` draws on
 * the picture, the racket drop's right angle, and where the ball should be. A knee angle or a
 * trunk lean has none, so it is shown and never judged. A finding has to be bigger than the
 * reading's own wobble, which is the [History.Change.clear] rule: half the spread, so that about
 * three serves in four are on the wrong side of the target, and never less than what the pose
 * itself is good for.
 */
object Practice {
    enum class Since { BETTER, WORSE, SAME }

    /** [moment] is the picture to look at; [median] and [iqr] are the reading. */
    class Finding(val id: String, val moment: String, val median: Double, val iqr: Double, val size: Double, val since: Since?)

    /**
     * [practise] worst first. [better] and [worse] are what moved clearly against its target since
     * the session before, whether or not it is still something to practise. [unjudged] are readings
     * this video is too slow for. All empty with [enough] false: too few serves to say anything.
     */
    class Report(val enough: Boolean, val practise: List<Finding>, val better: List<String>, val worse: List<String>, val unjudged: List<String>)

    /** [floor]: `index.DIRECTION`'s, the smallest change worth a word whatever the spread says. */
    private class Topic(val id: String, val moment: String, val floor: Double, val angles: Set<String>, val fast: Boolean, val gap: (Double) -> Double)

    private const val STRAIGHT_ARM = 165.0
    /** An elbow that never folds past this has no racket drop (CLAUDE.md, the gate that threw those serves away). */
    private const val FULL_DROP = 90.0
    /** `index.SPREAD`: a toss whose height spreads more than this is a different toss each time. */
    private const val LOOSE_TOSS_M = 0.30
    /**
     * Below this, seven passes of the same pose model over one 25 fps serve read the arm at contact
     * anywhere from 131 to 176 degrees and the elbow at the drop from 10 to 85 (`clip_parity.py`).
     */
    const val FAST_FPS = 50.0

    private val BOTH = setOf("side", "rear")
    private val SIDE = setOf("side")

    private val TOPICS = listOf(
        Topic("trophy_elbow_h", "trophy", 0.05, BOTH, false) { max(0.0, -it) },
        // The same straight arm reads 147 from behind, and the drop is edge-on there.
        Topic("drop_elbow_ang", "racket_drop", 5.0, SIDE, true) { max(0.0, it - FULL_DROP) },
        Topic("contact_elbow_ang", "contact", 5.0, SIDE, true) { max(0.0, STRAIGHT_ARM - it) },
        Topic("toss_forward", "contact", 0.05, SIDE, false) { max(0.0, -it) },
    )

    fun report(now: List<Metrics.Row>, before: List<Metrics.Row>?, angle: String, fps: Double, fpsBefore: Double = fps): Report {
        val rows = now.filter { it.n >= History.MIN_SERVES }.associateBy { it.id }
        if (rows.isEmpty()) return Report(false, emptyList(), emptyList(), emptyList(), emptyList())
        val old = before.orEmpty().filter { it.n >= History.MIN_SERVES }.associateBy { it.id }
        val practise = ArrayList<Finding>()
        val better = ArrayList<String>(); val worse = ArrayList<String>(); val unjudged = ArrayList<String>()
        for (t in TOPICS) {
            val r = rows[t.id] ?: continue
            if (angle !in t.angles) continue
            if (t.fast && fps < FAST_FPS) { unjudged.add(t.id); continue }
            val gap = t.gap(r.median)
            val b = old[t.id]?.takeIf { !t.fast || fpsBefore >= FAST_FPS }
            val since = b?.let {
                val moved = gap - t.gap(it.median)
                val wobble = max(t.floor, max(r.iqr, it.iqr) / 2)
                if (moved < -wobble) Since.BETTER else if (moved > wobble) Since.WORSE else Since.SAME
            }
            if (since == Since.BETTER) better.add(t.id)
            if (since == Since.WORSE) worse.add(t.id)
            val wobble = max(t.floor, r.iqr / 2)
            if (gap > wobble) practise.add(Finding(t.id, t.moment, r.median, r.iqr, gap / wobble, since))
        }
        // Not where the toss goes but that it goes there every time: the spread is the reading.
        rows["toss_height"]?.let { if (it.iqr > LOOSE_TOSS_M) practise.add(Finding(it.id, "trophy", it.median, it.iqr, it.iqr / LOOSE_TOSS_M, null)) }
        return Report(true, practise.sortedByDescending { it.size }, better, worse, unjudged)
    }

    /** The serve to show for a reading: the one nearest the usual, not the best and not the worst (CLAUDE.md). */
    fun typical(serves: List<Map<String, Double>>, id: String): Int? {
        val v = serves.mapNotNull { it[id] }
        if (v.isEmpty()) return null
        val mid = Stats.median(v.toDoubleArray())
        return serves.indices.filter { id in serves[it] }.minByOrNull { kotlin.math.abs(serves[it].getValue(id) - mid) }
    }
}
