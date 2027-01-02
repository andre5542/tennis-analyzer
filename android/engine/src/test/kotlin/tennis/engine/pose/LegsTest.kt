package tennis.engine.pose

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class LegsTest {
    private fun points(j: Json): Map<Int, List<DoubleArray>> = (j as Json.Obj).map.map { (lm, text) ->
        lm.toInt() to text.asString().split(" ").map { if (it == "nan") Double.NaN else it.toDouble() }.chunked(2) { it.toDoubleArray() }
    }.toMap()

    @Test
    fun `tells the legs apart as the desktop does`() {
        val cases = Fixtures.load("/pose/legs.json")["cases"].asArray()
        assertTrue(cases.size >= 8)
        for (c in cases) {
            val name = c["name"].asString()
            val seen = points(c["xy"])
            val n = seen.values.first().size
            fun track() = PoseTrack(1, 100, c["fps"].asDouble(),
                Array(n) { t -> Array(Landmark.COUNT) { j -> seen[j]?.get(t)?.copyOf() ?: doubleArrayOf(Double.NaN, Double.NaN) } },
                Array(n) { DoubleArray(Landmark.COUNT) { if (it in seen) 0.9 else 0.0 } })
            val raw = track()
            val got = Legs.mend(raw)
            for ((j, want) in points(c["expected"])) for (t in 0 until n) for (k in 0..1) {
                val a = want[t][k]
                val b = got.xy[t][j][k]
                assertTrue(a.isNaN() && b.isNaN() || abs(a - b) < 0.02, "$name: landmark $j in picture $t is $b, not $a")
            }
            assertEquals(c["unseen"].asArray().map { it.asInt() }, (0 until n).filter { got.visibility[it][Landmark.R_ANKLE] == 0.0 }, name)
            // PosePass keeps the same arrays for a stopped analysis to go on from.
            val before = track()
            for (t in 0 until n) for (j in seen.keys) assertTrue(before.xy[t][j].contentEquals(raw.xy[t][j]), "$name: what was read is changed")
        }
    }

    @Test
    fun `a track with nobody in it is left alone`() {
        val t = PoseTrack(1, 0, 30.0, Array(20) { Array(Landmark.COUNT) { doubleArrayOf(Double.NaN, Double.NaN) } }, Array(20) { DoubleArray(Landmark.COUNT) })
        assertTrue(Legs.mend(t) === t)
    }
}
