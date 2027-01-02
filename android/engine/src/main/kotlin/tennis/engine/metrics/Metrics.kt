package tennis.engine.metrics

import tennis.engine.events.Events
import tennis.engine.pose.Landmark
import tennis.engine.pose.Legs
import tennis.engine.pose.PoseTrack
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Port of `metrics.py`'s per-serve arithmetic (its `serve_values`) and its
 * session summary. Pose-only: the three racket metrics (`racket_drop_depth`,
 * `racket_head_speed_torso`, `racket_head_speed_kmh`) need the racket tracker,
 * which is not ported and 60 fps only, so they are absent here rather than zero.
 * `drop_elbow_ang` and `trophy_toss_arm` are the elbow-fallback ones and ARE
 * here. The comments in `metrics.py` carry the evidence for every bound below
 * (why the knee search is 1.3 s before to 0.5 s after contact, why the toss
 * arm is read at its own peak and not at the trophy frame); they were not
 * copied, read them before moving a number.
 *
 * Torso here is the real shoulder-to-hip distance; the desktop's is 0.683 of
 * that (see CLAUDE.md), so torso-normalised values differ by that scale until
 * the desktop is fixed. The fixtures patch the desktop to match.
 */
object Metrics {
    /** Every angle a session can be filmed from; `unknown` is a clip nobody labelled. */
    private val ANY = setOf("side", "rear", "unknown")

    /**
     * One metric's name, unit, reading note, and the camera angles it means anything at.
     * This table is the only place that decides it (ANDROID.md): the
     * CSV writer and the screens both read [angles] and neither has a rule of its own.
     */
    class Spec(val id: String, val name: String, val unit: String, val note: String,
               val angles: Set<String> = ANY)

    /** Names and order of `metrics.py`'s `LABELS`, restricted to what the engine measures. */
    val LABELS: List<Spec> = listOf(
        Spec("trophy_elbow_h", "Trophy elbow height vs shoulder", "torso", "+ = above"),
        Spec("trophy_knee_ang", "Trophy knee angle", "deg", "180 = straight"),
        Spec("trophy_shoulder_tilt", "Trophy shoulder tilt", "deg", "+ = hit shoulder lower",
            setOf("side", "unknown")),
        Spec("trophy_toss_arm", "Racket elbow when toss arm peaks", "deg", "~90 ideal, 180 = straight"),
        Spec("drop_elbow_ang", "Racket drop depth (elbow)", "deg", "smaller = deeper"),
        Spec("contact_wrist_h", "Contact wrist height vs shoulder", "torso", "+ = above"),
        Spec("contact_elbow_ang", "Contact arm extension", "deg", "180 = straight"),
        Spec("min_knee_ang", "Deepest knee bend", "deg", "smaller = more bend"),
        Spec("contact_x_lean", "Hip-over-ankle at contact", "torso", "+ = into court"),
        // The trunk's forward lean is the depth axis from behind.
        Spec("trophy_trunk_tilt", "Trophy trunk lean from vertical", "deg",
            "side only, 0 = upright", setOf("side")),
        // From the ball, not from the pose: `toss.csv` on the desktop, never in `metrics.csv`.
        Spec("toss_height", "Toss apex above contact", "m", "how far it falls before it is hit"),
        // One camera sees one of the two (CLAUDE.md): in front from the side, to the side from behind.
        Spec("toss_forward", "Ball in front of the body at contact", "torso", "+ = towards the net", setOf("side")),
        Spec("toss_side", "Ball beside the body at contact", "torso", "+ = to the right", setOf("rear")),
    )

    /** Interior angle at b, in degrees; NaN if any point is not finite. */
    internal fun angle(a: DoubleArray, b: DoubleArray, c: DoubleArray): Double {
        val v1x = a[0] - b[0]; val v1y = a[1] - b[1]
        val v2x = c[0] - b[0]; val v2y = c[1] - b[1]
        val n1 = sqrt(v1x * v1x + v1y * v1y) + 1e-6
        val n2 = sqrt(v2x * v2x + v2y * v2y) + 1e-6
        return Math.toDegrees(acos(((v1x * v2x + v1y * v2y) / (n1 * n2)).coerceIn(-1.0, 1.0)))
    }

    private fun finite(vararg p: DoubleArray) = p.all { it[0].isFinite() && it[1].isFinite() }

    /**
     * One accepted serve's values, keyed by [LABELS] id. A key is absent when
     * its landmarks were not all seen -- never zero. Empty for a rejected serve
     * or one with no trophy, the same gate `metrics.main` applies.
     */
    fun serve(track: PoseTrack, ev: Events.ServeEvents, rightHanded: Boolean = true): Map<String, Double> {
        if (ev.rejected.isNotEmpty() || "trophy" !in ev.frames) return emptyMap()

        val s = if (rightHanded) Landmark.R_SHOULDER else Landmark.L_SHOULDER
        val e = if (rightHanded) Landmark.R_ELBOW else Landmark.L_ELBOW
        val w = if (rightHanded) Landmark.R_WRIST else Landmark.L_WRIST
        val oppS = if (rightHanded) Landmark.L_SHOULDER else Landmark.R_SHOULDER
        val tossW = if (rightHanded) Landmark.L_WRIST else Landmark.R_WRIST
        val hip = if (rightHanded) Landmark.R_HIP else Landmark.L_HIP
        val knee = if (rightHanded) Landmark.R_KNEE else Landmark.L_KNEE
        val ankle = if (rightHanded) Landmark.R_ANKLE else Landmark.L_ANKLE

        val torso = Events.nanMedian(track.torsoLength())
        // Smooth exactly as Events.detect does -- raw landmarks give a different number for
        // the quantity the detector acted on. The toss WRIST is deliberately left raw (as in
        // metrics.py): it is read for its own peak only.
        val sm = HashMap<Int, Array<DoubleArray>>()
        for (lm in setOf(s, e, w, oppS, hip, knee, ankle, Landmark.NOSE,
            Landmark.L_SHOULDER, Landmark.R_SHOULDER, Landmark.L_HIP, Landmark.R_HIP)) {
            sm[lm] = Events.smooth(track, lm)
        }
        val n = track.nFrames
        // Smoothing fills every gap: right for a picture the model missed, wrong for a leg it lost.
        for (lm in listOf(knee, ankle)) for (i in 0 until n) if (Legs.lost(track, i, hip, lm)) sm.getValue(lm)[i].fill(Double.NaN)
        val start = track.startFrame
        fun idx(name: String) = ev.frames.getValue(name) - start
        fun at(name: String, lm: Int): DoubleArray {
            val i = idx(name)
            return if (i in 0 until n) sm.getValue(lm)[i] else doubleArrayOf(Double.NaN, Double.NaN)
        }

        val out = LinkedHashMap<String, Double>()

        val tSh = at("trophy", s); val tEl = at("trophy", e); val tOsh = at("trophy", oppS)
        val tHip = at("trophy", hip); val tKn = at("trophy", knee); val tAn = at("trophy", ankle)
        val cSh = at("contact", s); val cWr = at("contact", w); val cEl = at("contact", e)
        val cHip = at("contact", hip); val cAn = at("contact", ankle)

        // Image y grows downward, so (shoulder - point) is positive when the point is ABOVE.
        if (finite(tSh, tEl)) out["trophy_elbow_h"] = (tSh[1] - tEl[1]) / torso
        if (finite(tHip, tKn, tAn)) out["trophy_knee_ang"] = angle(tHip, tKn, tAn)
        if (finite(tSh, tOsh)) {
            out["trophy_shoulder_tilt"] =
                Math.toDegrees(atan2(tSh[1] - tOsh[1], abs(tSh[0] - tOsh[0]) + 1e-6))
        }

        ev.fold?.let { it - start }?.let { fold ->
            // The racket elbow where the TOSS arm peaks -- not at the trophy frame, which is
            // anchored to that arm, so measuring there would be circular.
            val sOpp = sm.getValue(oppS)
            val lo = max(0, idx("contact") - (1.3 * track.fps).toInt())
            val hi = fold
            // hi > lo and a finite sample: np.nanargmax raises on an all-NaN slice (a crash, not a bad number).
            if (hi > lo) {
                var pk = -1
                var best = Double.NaN
                for (i in lo until min(hi, n)) {
                    val h = (sOpp[i][1] - track.y(i, tossW)) / torso
                    if (h.isFinite() && (pk < 0 || h > best)) { pk = i; best = h }
                }
                if (pk >= 0) {
                    val a = angle(sm.getValue(s)[pk], sm.getValue(e)[pk], sm.getValue(w)[pk])
                    if (a.isFinite()) out["trophy_toss_arm"] = a
                }
            }
            val dSh = sm.getValue(s)[fold]; val dEl = sm.getValue(e)[fold]; val dWr = sm.getValue(w)[fold]
            if (finite(dSh, dEl, dWr)) out["drop_elbow_ang"] = angle(dSh, dEl, dWr)
        }

        if (finite(cSh, cWr)) out["contact_wrist_h"] = (cSh[1] - cWr[1]) / torso
        if (finite(cSh, cEl, cWr)) out["contact_elbow_ang"] = angle(cSh, cEl, cWr)
        if (finite(cHip, cAn)) out["contact_x_lean"] = (cHip[0] - cAn[0]) / torso

        // Trunk lean at the trophy: hip midpoint to shoulder midpoint against vertical. Unsigned,
        // because which way "forward" points depends on which side of the court the camera stood.
        val lSh = at("trophy", Landmark.L_SHOULDER); val rSh = at("trophy", Landmark.R_SHOULDER)
        val lHp = at("trophy", Landmark.L_HIP); val rHp = at("trophy", Landmark.R_HIP)
        if (finite(lSh, rSh, lHp, rHp)) {
            val dx = (lSh[0] + rSh[0]) / 2 - (lHp[0] + rHp[0]) / 2
            val dy = (lHp[1] + rHp[1]) / 2 - (lSh[1] + rSh[1]) / 2
            if (dy > 0) out["trophy_trunk_tilt"] = Math.toDegrees(atan2(abs(dx), dy))
        }

        // Deepest knee bend over the SWING ONLY: 1.3 s before to 0.5 s after
        // contact.
        val lo = max(0, idx("contact") - Math.rint(1.3 * track.fps).toInt())
        val hi = min(n, idx("contact") + Math.rint(0.5 * track.fps).toInt() + 1)
        var minKnee = Double.NaN
        for (i in lo until hi) {
            if (!finite(sm.getValue(hip)[i], sm.getValue(knee)[i], sm.getValue(ankle)[i])) continue
            val a = angle(sm.getValue(hip)[i], sm.getValue(knee)[i], sm.getValue(ankle)[i])
            if (minKnee.isNaN() || a < minKnee) minKnee = a
        }
        if (minKnee.isFinite()) out["min_knee_ang"] = minKnee
        return out
    }

    /** [reading]: how far one serve's number may sit from another reading of it (`Readings`), 0 when unknown. */
    class Row(val id: String, val name: String, val unit: String, val median: Double,
              val iqr: Double, val min: Double, val max: Double, val n: Int, val reading: Double = 0.0) {
        /** How far [median] may sit from the player's usual. */
        val margin get() = Stats.margin(iqr, n, reading)
    }

    /** Fewer than this many serves and a median or spread says nothing; metrics.py skips the row. */
    const val MIN_SERVES = 3

    /**
     * Session medians and spreads over every accepted serve, in `metrics.csv`'s row order,
     * leaving out what the camera [angle] cannot measure.
     */
    fun summarise(perServe: List<Map<String, Double>>, angle: String, reading: Map<String, Double> = emptyMap()): List<Row> =
        LABELS.filter { angle in it.angles }.mapNotNull { spec ->
            val v = perServe.mapNotNull { it[spec.id] }.toDoubleArray()
            if (v.size < MIN_SERVES) null
            else Row(spec.id, spec.name, spec.unit, Stats.median(v), Stats.iqr(v), v.min(), v.max(), v.size, reading[spec.id] ?: 0.0)
        }
}
