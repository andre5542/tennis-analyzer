package tennis.engine.segment

import tennis.engine.audio.Transient
import tennis.engine.metrics.Metrics
import tennis.engine.metrics.Stats
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack

/** One place a serve may have happened, with `serves.csv`'s columns (`segment.ServeCandidate`). */
data class ServeCandidate(
    val index: Int,
    val time: Double,        // contact: seconds from the first video frame
    val frame: Int,
    val score: Double,
    val strength: Double,
    val hfRatio: Double,
    val reach: Double,
    val motionPre: Double,
    val bottomY: Double,
    val nTransients: Int,
    val rejected: String = "",
)

/**
 * Pass 1 without the motion tier.
 *
 * On the desktop `score_transients` ranks audio clusters with a whole-video motion scan, because pose
 * there is dear and every false candidate costs seconds of it. So every cluster is a candidate here.
 * `reach`, `motion_pre` and `bottom_y` are what the motion trace would have filled; they are written
 * as 0 / NaN, never guessed.
 */
object Candidates {
    /** A wrist above the nose for less than this is landmark noise, not an arm going up. */
    const val POSE_OVERHEAD_MIN_S = 0.10

    /** How long after the wrist's peak contact may come. `segment.CONTACT_AFTER_S` says why. */
    const val CONTACT_AFTER_S = 0.08

    /** One candidate per cluster, timed at its sharpest attack. */
    fun fromAudio(
        transients: List<Transient>,
        fps: Double,
        gap: Double = Cluster.CLUSTER_GAP,
        minStrength: Double = Cluster.MIN_STRENGTH,
    ): List<ServeCandidate> =
        Cluster.cluster(transients, gap, minStrength)
            .map { group -> group.maxBy { it.strength } to group.size }
            .sortedBy { it.first.time }
            .mapIndexed { i, (contact, n) ->
                ServeCandidate(
                    index = i + 1, time = contact.time, frame = Math.rint(contact.time * fps).toInt(),
                    score = contact.strength, strength = contact.strength, hfRatio = contact.hfRatio,
                    reach = 0.0, motionPre = 0.0, bottomY = Double.NaN, nTransients = n,
                )
            }

    /**
     * Port of `segment.serves_from_pose`: candidates from a whole-clip pose track, for a clip with
     * no sound. An episode of the HITTING wrist above the nose is a serve (the tossing arm goes up
     * too, which is why it is not watched), and the straightest arm just after its highest
     * point is contact: [CONTACT_AFTER_S]. The candidate's time is contact itself, so the audio offset for such a session must be zero.
     */
    fun fromPose(
        track: PoseTrack,
        frameH: Int,
        rightHanded: Boolean = true,
        gap: Double = Cluster.CLUSTER_GAP,
    ): List<ServeCandidate> {
        val fps = track.fps
        val n = track.nFrames
        val hit = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        val up = BooleanArray(n) { track.y(it, hit) < track.y(it, Landmark.NOSE) } // NaN compares false
        val minLen = maxOf(1, Math.rint(POSE_OVERHEAD_MIN_S * fps).toInt())
        val quiet = maxOf(1, Math.rint(gap * fps).toInt())

        val runs = ArrayList<IntArray>()
        var i = 0
        while (i < n) {
            if (!up[i]) { i++; continue }
            var j = i
            while (j < n && up[j]) j++
            if (runs.isNotEmpty() && i - runs.last()[1] < quiet) runs.last()[1] = j else runs.add(intArrayOf(i, j))
            i = j
        }

        fun lowerAnkle(t: Int): Double {
            val l = track.y(t, Landmark.L_ANKLE)
            val r = track.y(t, Landmark.R_ANKLE)
            return if (l.isNaN()) r else if (r.isNaN()) l else maxOf(l, r)
        }
        val heights = (0 until n).map { lowerAnkle(it) - track.y(it, Landmark.NOSE) }.filter { it.isFinite() }
        val height = if (heights.isEmpty()) Double.NaN else Stats.median(heights.toDoubleArray())

        val shoulder = if (rightHanded) Landmark.R_SHOULDER else Landmark.L_SHOULDER
        val elbow = if (rightHanded) Landmark.R_ELBOW else Landmark.L_ELBOW
        fun straight(t: Int) = Metrics.angle(track.xy[t][shoulder], track.xy[t][elbow], track.xy[t][hit])

        val out = ArrayList<ServeCandidate>()
        for ((a, b) in runs.map { it[0] to it[1] }) {
            if ((a until b).count { up[it] } < minLen) continue
            val k = (a until b).filter { track.y(it, hit).isFinite() }.minBy { track.y(it, hit) }
            val rise = track.y(k, Landmark.NOSE) - track.y(k, hit)
            val last = k + Math.rint(CONTACT_AFTER_S * fps).toInt()
            val near = (k..minOf(b - 1, last)).filter { straight(it).isFinite() }
            val frame = track.startFrame + (near.maxByOrNull(::straight) ?: k)
            out.add(
                ServeCandidate(
                    index = out.size + 1, time = frame / fps, frame = frame, score = 1.0,
                    strength = 0.0, hfRatio = 0.0,
                    reach = if (height.isFinite() && height > 1) rise / height else 0.0,
                    motionPre = 0.0, bottomY = lowerAnkle(k) / frameH, nTransients = 0,
                )
            )
        }
        return out
    }
}
