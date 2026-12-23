package tennis.engine.pose

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import tennis.engine.metrics.History
import tennis.engine.metrics.Metrics
import tennis.engine.metrics.Stats
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals

class ReadingsTest {
    private val fixture = Fixtures.load("/pose/readings.json")
    private fun numbers(j: Json) = (j as Json.Obj).map.mapValues { it.value.asDouble() }

    @Test
    fun `keeps the reading the desktop keeps and gives the same margins`() {
        for (s in fixture["sessions"].asArray()) {
            val serves = s["serves"].asArray().map { r -> r.asArray().map(::numbers) }
            assertEquals(s["kept"].asArray().map { it.asInt() }, serves.map(Readings::central))
            assertEquals(s["disagree"].asArray().map { it == Json.Bool(true) }, serves.map { Readings.disagree(it.first(), it.last()) })
            val margins = Readings.margins(serves)
            val expected = numbers(s["margins"])
            assertEquals(expected.keys, margins.keys)
            for ((k, v) in expected) assertRelClose(v, margins.getValue(k), msg = k)
        }
        for (w in fixture["windows"].asArray()) {
            val e = w["expected"].asArray().map { it.asInt() }
            assertEquals(e[0] to e[1], Readings.window(w["contact"].asInt(), w["fps"].asDouble(), w["k"].asInt()))
        }
    }

    @Test
    fun `a median's margin and what counts as moved are the desktop's`() {
        for (c in fixture["margin"].asArray())
            assertRelClose(c["expected"].asDouble(), Stats.margin(c["iqr"].asDouble(), c["n"].asInt(), c["reading"].asDouble()))
        fun row(j: Json) = numbers(j).let {
            Metrics.Row("x", "x", "", it.getValue("median"), it.getValue("iqr"), 0.0, 0.0, it.getValue("n").toInt(), it["reading"] ?: 0.0)
        }
        for (c in fixture["moved"].asArray()) {
            val (a, b) = row(c["a"]) to row(c["b"])
            assertEquals(c["expected"] == Json.Bool(true), abs(a.median - b.median) > maxOf(c["floor"].asDouble(), History.margin(a, b)))
        }
    }

    @Test
    fun `an extra reading replaces the frames it covers and no others`() {
        fun track(start: Int, n: Int, v: Double) =
            PoseTrack(1, start, 60.0, Array(n) { Array(Landmark.COUNT) { doubleArrayOf(v, v) } }, Array(n) { DoubleArray(Landmark.COUNT) { v } })
        val whole = Readings.splice(track(100, 60, 0.0), track(150, 20, 1.0))
        assertEquals(60, whole.nFrames)
        assertEquals(listOf(0.0, 1.0), listOf(whole.xy[49][0][0], whole.visibility[50][0]))
    }
}
