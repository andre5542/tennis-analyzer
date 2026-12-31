package tennis.engine.events

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

/** Against `tennis/timing.py`, on `fixtures.py`'s scripted tosses and votes. */
class TimingTest {
    private val cases = Fixtures.load("/timing/cases.json")
    private fun Json.point() = asArray().let { doubleArrayOf(it[0].asDouble(), it[1].asDouble()) }

    @Test
    fun `a toss ends in the picture timing py says`() {
        for (c in cases["tosses"].asArray()) {
            val name = c["name"].asString()
            val end = Timing.tossEnd(
                c["sightings"].asArray().map { f -> f.asArray().map { it.point() } }, c["first"].asInt(),
                c["fps"].asDouble(), c["hand"].asArray().map { it.point() }, c["torso"].asDouble(), c["height"].asInt(),
            )
            val exp = c["expected"]
            if (exp is Json.Null) { assertNull(end, name); continue }
            assertNotNull(end, name)
            assertEquals(exp["frame"].asInt() to exp["n"].asInt(), end.frame to end.n, name)
            assertEquals(exp["x"].asDouble(), end.x, 1e-6, name)
            assertEquals(exp["y"].asDouble(), end.y, 1e-6, name)
        }
    }

    @Test
    fun `the serves of a video vote as in timing py`() {
        for ((i, c) in cases["votes"].asArray().withIndex()) {
            val d = Timing.agree(c["ends"].asArray().map { it.point().let { p -> p[0] to p[1].toInt() } }, c["fps"].asDouble())
            val exp = c["expected"]
            assertEquals(exp["serves"].asInt() to exp["of"].asInt(), d.serves to d.of, "vote $i")
            assertEquals(exp["seconds"].asDouble(), d.seconds, 1e-9, "vote $i")
        }
    }

    @Test
    fun `the racket drop is where the forearm hangs lowest`() {
        for ((i, c) in cases["drops"].asArray().withIndex()) {
            val below = c["below"].asArray().map { it.asDouble() }.toDoubleArray()
            assertEquals(c["expected"].asInt(), Events.lowestForearm(below, c["contact"].asInt(), c["fps"].asDouble(), c["after"].asInt()), "drop $i")
        }
    }

    @Test
    fun `the ball is looked for around the sound and above the shoulders`() {
        val xy = Array(300) { t -> Array(Landmark.COUNT) { j -> doubleArrayOf(t.toDouble(), 100.0 + j) } }
        val track = PoseTrack(1, 1000, 60.0, xy, Array(300) { DoubleArray(Landmark.COUNT) { 1.0 } })
        val w = assertNotNull(Timing.window(track, 1150.4, rightHanded = true))
        assertEquals(Triple(1060, 1162, 111), Triple(w.first, w.last, w.rows))
        assertEquals(listOf(60.0, 116.0), w.hand.first().toList())
        assertEquals(102, w.hand.size)
        assertNull(Timing.window(track, 990.0, rightHanded = true), "before the track")
    }

    @Test
    fun `twelve serves are taken from all over a long video`() {
        assertEquals(listOf(0, 1, 2), Timing.spread(3))
        assertEquals(listOf(0, 3, 5, 8, 11, 13, 16, 18, 21, 24, 26, 29), Timing.spread(30))
    }
}
