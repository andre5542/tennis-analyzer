package tennis.engine.pose

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Port of `tennis/legs.py`, which says why: when a player turns into the ball with both feet down,
 * the pose model turns the legs as well, takes each for the other and draws both on top of each
 * other on the way there. Two feet on the ground cannot both slide towards each other, so what does
 * is put back where it stood, or taken out when nobody knows where that was.
 */
object Legs {
    /** Left and right of each pair: hip, knee, ankle, heel, toes. */
    private val PAIRS = listOf(
        Landmark.L_HIP to Landmark.R_HIP, Landmark.L_KNEE to Landmark.R_KNEE, Landmark.L_ANKLE to Landmark.R_ANKLE,
        Landmark.L_HEEL to Landmark.R_HEEL, 31 to 32,
    )
    private val BELOW_HIP = PAIRS.drop(1).flatMap { listOf(it.first, it.second) }
    private val ALL = PAIRS.flatMap { listOf(it.first, it.second) }

    // In body lengths; what each is for is in legs.py.
    private const val APART = 0.10
    private const val LIFT = 0.035
    // Shares of the distance between the feet.
    private const val NEAR = 0.5
    private const val SHARE = 0.2
    private const val SPOT = 0.35
    private const val STILL = 0.15
    private const val SETTLED = 0.04
    // Seconds.
    private const val LOOK_S = 0.25
    private const val BACK_S = 0.35
    private const val HOLD_S = 0.5

    /** [track] with its legs told apart. The one given is left as it is: it may be raw work to keep. */
    fun mend(track: PoseTrack): PoseTrack {
        val body = body(track)
        if (!body.isFinite()) return track
        val xy = Array(track.nFrames) { t -> Array(Landmark.COUNT) { track.xy[t][it].copyOf() } }
        val vis = Array(track.nFrames) { track.visibility[it].copyOf() }
        val n = xy.size
        fun frames(s: Double) = max(1, Math.rint(s * track.fps).toInt())
        val look = frames(LOOK_S)
        val back = frames(BACK_S)
        fun left(i: Int) = xy[i][Landmark.L_ANKLE]
        fun right(i: Int) = xy[i][Landmark.R_ANKLE]
        fun gap(i: Int) = right(i)[0] - left(i)[0]

        // How far a foot rose from picture a to b, NaN left out.
        fun rise(a: Int, b: Int, lm: Int) =
            xy[a][lm][1] - (a..b).minOf { xy[it][lm][1].let { y -> if (y.isNaN()) Double.MAX_VALUE else y } }

        /** Both feet closed in on each other from [a] to [b], on the ground. */
        fun slid(a: Int, b: Int): Boolean {
            val was = gap(a)
            val now = gap(b)
            if (!(was + now).isFinite() || abs(was) < APART * body || now / was > NEAR) return false
            if (min((left(b)[0] - left(a)[0]) / was, (right(a)[0] - right(b)[0]) / was) < SHARE) return false
            return max(rise(a, b, Landmark.L_ANKLE), rise(a, b, Landmark.R_ANKLE)) <= LIFT * body
        }

        fun rename(a: Int, b: Int) {
            for (i in a until b) for ((l, r) in PAIRS) {
                xy[i][l] = xy[i][r].also { xy[i][r] = xy[i][l] }
                vis[i][l] = vis[i][r].also { vis[i][r] = vis[i][l] }
            }
        }

        var until = 0              // names are being put right up to here
        var t = 1
        while (t < n) {
            val start = (max(0, t - look) until t).filter { slid(it, t) }.maxByOrNull { abs(gap(it)) }
            if (start == null) { t++; continue }
            val atL = left(start).copyOf()
            val atR = right(start).copyOf()
            val between = hypot(atL[0] - atR[0], atL[1] - atR[1])
            // NaN, which is never near anything, when a foot was not seen.
            fun off(i: Int, a: DoubleArray, b: DoubleArray) =
                max(hypot(left(i)[0] - a[0], left(i)[1] - a[1]), hypot(right(i)[0] - b[0], right(i)[1] - b[1])) / between
            fun on(i: Int, a: DoubleArray, b: DoubleArray, share: Double) = off(i, a, b) <= share

            val last = (start until t).last { it == start || on(it, atL, atR, STILL) }
            val again = (t until min(n, t + back + 1)).filter { on(it, atL, atR, SPOT) || on(it, atR, atL, SPOT) }
            // The feet can be back a picture or two before the knees are.
            fun knees(i: Int) = xy[i][Landmark.R_KNEE][0] - xy[i][Landmark.L_KNEE][0]
            val wide = knees(start)
            var seen = again.firstOrNull { (if (on(it, atL, atR, SPOT)) 1 else -1) * knees(it) * Math.signum(wide) >= NEAR * abs(wide) }
                ?: again.firstOrNull()
            if (seen == null) {
                var end = t
                while (end + 1 < n && slid(start, end + 1)) end++
                for (i in last + 1..end) for (j in BELOW_HIP) {
                    xy[i][j] = doubleArrayOf(Double.NaN, Double.NaN)
                    vis[i][j] = 0.0
                }
                t = end + 1
                continue
            }
            val swapped = !on(seen, atL, atR, SPOT)
            val nowL = if (swapped) atR else atL
            val nowR = if (swapped) atL else atR
            // Nearly there is not there: wait for the feet to stop.
            while (seen + 1 < n && off(seen + 1, nowL, nowR) < off(seen, nowL, nowR) - SETTLED) seen++
            if (swapped) {
                if (seen < until) {    // the model took them back itself
                    rename(seen, until)
                    until = 0
                } else {
                    var end = seen
                    while (end + 1 < n && (on(end + 1, atR, atL, SPOT) || !left(end + 1)[0].isFinite())) end++
                    until = min(n, end + 1 + frames(HOLD_S))
                    rename(seen, until)
                }
            }
            for (i in last + 1 until seen) {
                val k = (i - last).toDouble() / (seen - last)
                for (j in ALL) for (c in 0..1) xy[i][j][c] = xy[last][j][c] + (xy[seen][j][c] - xy[last][j][c]) * k
                for (j in BELOW_HIP) vis[i][j] = 0.0
            }
            t = seen + 1
        }
        return PoseTrack(track.serveIndex, track.startFrame, track.fps, xy, vis)
    }

    /** Was the body seen in picture [t] of [track] and [joint] not? [mend] refuses a leg that way. */
    fun lost(track: PoseTrack, t: Int, hip: Int, joint: Int) = track.x(t, hip).isFinite() && !track.x(t, joint).isFinite()

    private fun body(track: PoseTrack): Double {
        fun apart(t: Int, a: Int, b: Int) = hypot(track.x(t, a) - track.x(t, b), track.y(t, a) - track.y(t, b))
        val whole = (0 until track.nFrames).mapNotNull { t ->
            fun mid(a: Int, b: Int, k: Int) = (track.xy[t][a][k] + track.xy[t][b][k]) / 2
            val trunk = hypot(mid(Landmark.L_SHOULDER, Landmark.R_SHOULDER, 0) - mid(Landmark.L_HIP, Landmark.R_HIP, 0),
                mid(Landmark.L_SHOULDER, Landmark.R_SHOULDER, 1) - mid(Landmark.L_HIP, Landmark.R_HIP, 1))
            val leg = listOf(
                apart(t, Landmark.L_HIP, Landmark.L_KNEE) + apart(t, Landmark.L_KNEE, Landmark.L_ANKLE),
                apart(t, Landmark.R_HIP, Landmark.R_KNEE) + apart(t, Landmark.R_KNEE, Landmark.R_ANKLE),
            ).filter { it.isFinite() }.maxOrNull()
            leg?.let { trunk + it }?.takeIf { it.isFinite() }
        }.sorted()
        if (whole.isEmpty()) return Double.NaN
        return (whole[(whole.size - 1) / 2] + whole[whole.size / 2]) / 2
    }
}
