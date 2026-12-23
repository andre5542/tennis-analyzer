package tennis.engine.crop

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.poseTrack
import kotlin.test.Test
import kotlin.test.assertEquals

class CropTest {
    @Test
    fun `matches crop py compute on every scripted case`() {
        val fixture = Fixtures.load("/crop/cases.json")
        val cases = fixture["cases"].asArray()
        check(cases.size >= 9) { "crop fixture shrank to ${cases.size} cases" }
        for (case in cases) {
            val name = case["name"].asString()
            val frames = case["frames"].let { if (it is Json.Null) null else it.asArray().map { f -> f.asInt() } }
            val kw = (case["kwargs"] as Json.Obj).map
            val box = Crop.compute(
                poseTrack(case), case["frame_w"].asInt(), case["frame_h"].asInt(), frames,
                heightFactor = kw["height_factor"]?.asDouble() ?: 1.55,
                headBias = kw["head_bias"]?.asDouble() ?: 0.85,
            )
            val e = case["expected"].asArray().map { it.asInt() }
            assertEquals(CropBox(e[0], e[1], e[2], e[3]), box, name)
        }
    }

    @Test
    fun `dimensions are always even`() {
        val fixture = Fixtures.load("/crop/cases.json")
        // The too-few-points fallback is a fixed box and not evened, as in Python.
        for (case in fixture["cases"].asArray().filter { it["name"].asString() != "nothing-seen" }) {
            val box = Crop.compute(poseTrack(case), case["frame_w"].asInt(), case["frame_h"].asInt())
            check(box.width % 2 == 0 && box.height % 2 == 0) { "${case["name"].asString()}: $box" }
        }
    }
}
