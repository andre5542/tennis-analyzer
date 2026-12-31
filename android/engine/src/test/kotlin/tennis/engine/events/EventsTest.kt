package tennis.engine.events

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import tennis.engine.dsp.poseTrack
import kotlin.test.Test
import kotlin.test.assertEquals

class EventsTest {
    @Test
    fun `matches events py detect on every scripted serve`() {
        val fixture = Fixtures.load("/events/cases.json")
        var kept = 0
        for (case in fixture["cases"].asArray()) {
            val name = case["name"].asString()
            val offset = case["audio_offset"].let { if (it is Json.Null) null else it.asInt() }
            val ev = Events.detect(
                poseTrack(case), case["audio_frame"].asInt(),
                rightHanded = (case["right_handed"] as Json.Bool).value, audioOffset = offset,
            )
            val exp = case["expected"]
            assertEquals(exp["contact"].asInt(), ev.contact, "$name: contact")
            assertEquals(exp["rejected"].asString(), ev.rejected, "$name: rejected")
            assertEquals(
                exp["frames"].let { (it as Json.Obj).map.mapValues { e -> e.value.asInt() } },
                ev.frames.toMap(), "$name: frames",
            )
            assertEquals(exp["fold"].let { if (it is Json.Null) null else it.asInt() }, ev.fold, "$name: fold")
            assertEquals((exp["shallow_drop"] as Json.Bool).value, ev.shallowDrop, "$name: shallow_drop")
            assertRelClose(exp["peak_speed"].asDouble(), ev.peakSpeed, msg = "$name: peak_speed")
            val da = exp["drop_angle"].asDouble()
            if (da.isNaN()) check(ev.dropAngle.isNaN()) { "$name: drop_angle ${ev.dropAngle}, expected NaN" }
            else assertRelClose(da, ev.dropAngle, msg = "$name: drop_angle")
            if (ev.rejected.isEmpty()) kept++
        }
        // The fixture is only worth something if it reaches the later branches.
        check(kept >= 8) { "only $kept accepted serves; the fixture has stopped exercising the checkpoints" }
    }

    @Test
    fun `window frames scale with fps and clip to the track`() {
        assertEquals(listOf(98, 99, 100, 101, 102), Events.windowFrames(100, 30.0, 500))
        assertEquals((96..104).toList(), Events.windowFrames(100, 60.0, 500))
        assertEquals(listOf(0, 1, 2), Events.windowFrames(0, 30.0, 500))
        assertEquals(listOf(99), Events.windowFrames(100, 30.0, 500, span = -1 to -1))
    }
}
