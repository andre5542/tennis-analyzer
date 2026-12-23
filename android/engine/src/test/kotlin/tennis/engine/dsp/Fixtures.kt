package tennis.engine.dsp

import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack

object Fixtures {
    fun load(resourcePath: String): Json {
        val stream = Fixtures::class.java.getResourceAsStream(resourcePath)
            ?: error("missing test resource: $resourcePath")
        return Json.parse(stream.bufferedReader().readText())
    }
}

/**
 * Relative tolerance, 1e-6 --
 * plus a small absolute floor (numpy.isclose's atol=1e-8 default), because a
 * pure relative test is meaningless where the expected signal decays toward
 * the noise floor (e.g. the impulse response's tail).
 */
fun assertRelClose(expected: Double, actual: Double, rel: Double = 1e-6, atol: Double = 1e-8, msg: String = "") {
    val diff = kotlin.math.abs(expected - actual)
    val bound = atol + rel * kotlin.math.abs(expected)
    if (diff > bound) {
        throw AssertionError("$msg: expected $expected, got $actual (diff $diff, bound $bound)")
    }
}

/** A scripted serve from `events/cases.json` as the engine's `PoseTrack`. */
fun poseTrack(case: Json): PoseTrack {
    val n = case["n_frames"].asInt()
    val xy = Array(n) { Array(Landmark.COUNT) { doubleArrayOf(Double.NaN, Double.NaN) } }
    val vis = Array(n) { DoubleArray(Landmark.COUNT) { Double.NaN } }
    for (lm in case["landmarks"].asArray().map { it.asInt() }) {
        val rows = case["xy"][lm.toString()].asArray()
        val v = case["visibility"][lm.toString()].asArray()
        for (t in 0 until n) {
            xy[t][lm] = rows[t].asDoubleArray()
            vis[t][lm] = v[t].asDouble()
        }
    }
    return PoseTrack(1, case["start_frame"].asInt(), case["fps"].asDouble(), xy, vis)
}

