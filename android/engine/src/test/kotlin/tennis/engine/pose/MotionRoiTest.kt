package tennis.engine.pose

import tennis.engine.crop.CropBox
import tennis.engine.dsp.Fixtures
import kotlin.test.Test
import kotlin.test.assertEquals

class MotionRoiTest {
    @Test
    fun `matches pose py _motion_roi`() {
        for (case in Fixtures.load("/pose/motion_roi.json")["cases"].asArray()) {
            val w = case["w"].asInt()
            val h = case["h"].asInt()
            val roi = MotionRoi(w, h)
            for (frame in case["frames"].asArray()) {
                val g = DoubleArray(w * h) { 90.0 }
                for (r in frame.asArray().map { it.asDoubleArray() })
                    for (y in r[1].toInt() until r[3].toInt()) for (x in r[0].toInt() until r[2].toInt()) g[y * w + x] = r[4]
                roi.add(g)
            }
            val e = case["expected"].asArray().map { it.asInt() }
            assertEquals(CropBox(e[0], e[1], e[2], e[3]), roi.box(), case["name"].asString())
        }
    }

    @Test
    fun `the box scales back to the full frame and stays inside it`() {
        assertEquals(180, MotionRoi.heightFor(1920, 1080))
        assertEquals(568, MotionRoi.heightFor(1080, 1920))
        assertEquals(CropBox(0, 60, 1920, 1080), MotionRoi.toFrame(CropBox(0, 10, 320, 181), 1920, 1080))
    }
}
