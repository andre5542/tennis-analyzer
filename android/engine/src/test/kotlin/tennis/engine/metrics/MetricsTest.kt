package tennis.engine.metrics

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import tennis.engine.dsp.poseTrack
import tennis.engine.events.Events
import kotlin.test.Test
import kotlin.test.assertEquals

class MetricsTest {
    @Test
    fun `quartiles match numpy at every sample size`() {
        for (case in Fixtures.load("/stats/cases.json")["cases"].asArray()) {
            val v = case["values"].asDoubleArray()
            val n = v.size
            assertRelClose(case["median"].asDouble(), Stats.median(v), msg = "median n=$n")
            assertRelClose(case["q1"].asDouble(), Stats.percentile(v, 25.0), msg = "q1 n=$n")
            assertRelClose(case["q3"].asDouble(), Stats.percentile(v, 75.0), msg = "q3 n=$n")
            assertRelClose(case["iqr"].asDouble(), Stats.iqr(v), msg = "iqr n=$n")
        }
    }

    @Test
    fun `per-serve metrics match metrics py serve_values on every scripted serve`() {
        var withMetrics = 0
        for (case in Fixtures.load("/events/cases.json")["cases"].asArray()) {
            val name = case["name"].asString()
            val rh = (case["right_handed"] as Json.Bool).value
            val offset = case["audio_offset"].let { if (it is Json.Null) null else it.asInt() }
            val track = poseTrack(case)
            val ev = Events.detect(track, case["audio_frame"].asInt(), rightHanded = rh, audioOffset = offset)
            val expected = (case["expected"]["metrics"] as Json.Obj).map
            val got = Metrics.serve(track, ev, rh)
            assertEquals(expected.keys, got.keys, "$name: which metrics were measured")
            // Looser than the 1e-6 kernel bound: the desktop stores its smoothed landmarks back into
            // a float32 array, i.e. ~2e-5 px of rounding at x~400, which over a ~20 px shoulder
            // baseline is ~3e-5 deg (seen: 2.8e-5 on `gaps` trophy_shoulder_tilt). Quantisation, not drift.
            for ((k, v) in expected) assertRelClose(v.asDouble(), got.getValue(k), rel = 1e-5, atol = 1e-4, msg = "$name: $k")
            if (expected.isNotEmpty()) withMetrics++
        }
        check(withMetrics >= 8) { "only $withMetrics serves produced metrics; the fixture stopped reaching them" }
    }

    @Test
    fun `a metric seen fewer than three times is not reported`() {
        val rows = Metrics.summarise(listOf(mapOf("contact_x_lean" to 0.1), mapOf("contact_x_lean" to 0.2)), "side")
        assertEquals(0, rows.size)
        val three = Metrics.summarise(List(3) { mapOf("contact_x_lean" to it.toDouble()) }, "side")
        assertEquals(1, three.size)
        assertEquals(1.0, three[0].median)
        assertEquals(1.0, three[0].iqr)
    }

    @Test
    fun `the camera angle decides which metrics are reported`() {
        val serves = List(3) { i -> Metrics.LABELS.associate { it.id to i.toDouble() } }
        fun ids(angle: String) = Metrics.summarise(serves, angle).map { it.id }.toSet()
        // metrics.py's own two rules: no shoulder tilt from behind, trunk lean
        // from the side only.
        assertEquals(setOf("trophy_shoulder_tilt", "trophy_trunk_tilt", "toss_forward"), ids("side") - ids("rear"))
        assertEquals(setOf("trophy_trunk_tilt", "toss_forward"), ids("side") - ids("unknown"))
        assertEquals(Metrics.LABELS.map { it.id }.toSet() - "toss_side", ids("side"))
    }
}
