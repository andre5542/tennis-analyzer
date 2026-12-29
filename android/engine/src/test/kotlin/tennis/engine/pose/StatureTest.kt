package tennis.engine.pose

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class StatureTest {
    private val fixture = Fixtures.load("/pose/stature.json")

    @Test
    fun `measures the body as the desktop does`() {
        val cases = fixture["cases"].asArray()
        assertTrue(cases.size >= 5)
        for (c in cases) {
            val name = c["name"].asString()
            val points = (c["xy"] as Json.Obj).map.map { (j, p) -> j.toInt() to p.asArray().map { q -> q.asArray().map { if (it is Json.Null) Double.NaN else it.asDouble() } } }.toMap()
            val visible = c["visible"].asArray().map { it.asInt() }.toSet()
            val n = points.values.first().size
            val track = PoseTrack(1, c["start"].asInt(), c["fps"].asDouble(),
                Array(n) { t -> Array(Landmark.COUNT) { j -> points[j]?.get(t)?.toDoubleArray() ?: doubleArrayOf(Double.NaN, Double.NaN) } },
                Array(n) { DoubleArray(Landmark.COUNT) { if (it in visible) 0.9 else 0.1 } })
            val got = Stature.bodyPx(track, c["contact"].asInt())
            // The desktop keeps its landmarks in single precision.
            if (c["body_px"] is Json.Null) assertTrue(got.isNaN(), "$name: $got") else assertRelClose(c["body_px"].asDouble(), got, 1e-6, msg = name)
        }
        assertRelClose(fixture["scale"].asDouble(), Stature.scale(listOf(400.0, 420.0, Double.NaN, 410.0), 1.78)!!)
        assertEquals(null, Stature.scale(listOf(400.0), null))
        assertEquals(null, Stature.scale(listOf(Double.NaN), 1.78))
    }

    @Test
    fun `a height is typed in any usual way`() {
        for (t in listOf("1.78", "1,78", "178", "178 cm", "1.78m", " 178 CM ")) assertEquals(1.78, Stature.parse(t), t)
        for (t in listOf("5.10", "17.8", "0", "tall", "", "NaN")) assertEquals(null, Stature.parse(t), t)
    }

    @Test
    fun `two scales agree up to a fifth`() {
        assertTrue(Stature.agree(230.0, 275.0) && Stature.agree(275.0, 230.0))
        assertFalse(Stature.agree(230.0, 290.0) || Stature.agree(230.0, null) || Stature.agree(null, null) || Stature.agree(0.0, 0.0))
    }
}
