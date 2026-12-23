package tennis.engine.segment

import tennis.engine.audio.Transient
import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.test.Test
import kotlin.test.assertEquals

class CandidatesTest {
    @Test
    fun `matches segment py serves_from_pose`() {
        for (case in Fixtures.load("/segment/pose_serves.json")["cases"].asArray()) {
            val name = case["name"].asString()
            val rh = (case["right_handed"] as Json.Bool).value
            val wrist = case["wrist_y"].asDoubleArray()
            val elbow = case["elbow"].takeIf { it != Json.Null }?.asDoubleMatrix()
            val xy = Array(wrist.size) { t ->
                Array(Landmark.COUNT) { doubleArrayOf(Double.NaN, Double.NaN) }.also { row ->
                    row[Landmark.NOSE] = doubleArrayOf(500.0, 300.0)
                    row[if (rh) Landmark.R_WRIST else Landmark.L_WRIST] = doubleArrayOf(520.0, wrist[t])
                    row[if (rh) Landmark.L_WRIST else Landmark.R_WRIST] = doubleArrayOf(480.0, 200.0)
                    if (elbow != null) {
                        row[Landmark.R_SHOULDER] = doubleArrayOf(500.0, 330.0)
                        row[Landmark.R_ELBOW] = elbow[t]
                    }
                    if ((case["ankles"] as Json.Bool).value) {
                        row[Landmark.L_ANKLE] = doubleArrayOf(490.0, 800.0)
                        row[Landmark.R_ANKLE] = doubleArrayOf(510.0, 805.0)
                    }
                }
            }
            val track = PoseTrack(0, case["start_frame"].asInt(), case["fps"].asDouble(), xy,
                Array(wrist.size) { DoubleArray(Landmark.COUNT) { 1.0 } })
            val got = Candidates.fromPose(track, 1080, rh)
            val expected = case["expected"].asArray()
            assertEquals(expected.map { it["frame"].asInt() }, got.map { it.frame }, "$name: frames")
            for ((e, g) in expected.zip(got)) {
                assertRelClose(e["time"].asDouble(), g.time, msg = "$name: time")
                assertRelClose(e["reach"].asDouble(), g.reach, msg = "$name: reach")
                val b = e["bottom_y"].asDouble()
                if (b.isNaN()) check(g.bottomY.isNaN()) { "$name: bottom_y" }
                else assertRelClose(b, g.bottomY, msg = "$name: bottom_y")
            }
        }
    }

    @Test
    fun `every audio cluster is a candidate at its sharpest attack`() {
        val got = Candidates.fromAudio(
            listOf(
                Transient(1.00, 0.50, 1.0), Transient(1.60, 0.90, 5.0), Transient(2.20, 0.30, 1.0),
                Transient(9.00, 0.46, 1.0),
            ), fps = 60.0,
        )
        assertEquals(listOf(1.60, 9.00), got.map { it.time })
        assertEquals(listOf(96, 540), got.map { it.frame })
        assertEquals(listOf(1, 2), got.map { it.index })
        // The 0.30 one is under the strength floor and is not counted.
        assertEquals(listOf(2, 1), got.map { it.nTransients })
    }
}
