package tennis.engine.toss

import tennis.engine.dsp.Fixtures
import tennis.engine.dsp.Json
import tennis.engine.dsp.assertRelClose
import tennis.engine.session.TossCsv
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class TossTest {
    private fun ints(j: Json) = j.asArray().map { it.asInt() }

    private fun same(name: String, want: Json, got: Toss.Track) {
        assertEquals(ints(want["frames"]), got.frames.toList(), "$name frames")
        // OpenCV works the enclosing circle out in single precision, and stops when it is close.
        for (i in got.frames.indices) {
            assertRelClose(want["x"].asDoubleArray()[i], got.x[i], atol = 0.02, msg = "$name x at ${got.frames[i]}")
            assertRelClose(want["y"].asDoubleArray()[i], got.y[i], atol = 0.02, msg = "$name y at ${got.frames[i]}")
        }
    }

    @Test
    fun `finds the same blobs as the desktop, pixel for pixel`() {
        val j = Fixtures.load("/toss/pixels.json")
        val rgb = (j["palette"] as Json.Obj).map.map { (k, v) -> v.asDoubleArray().map { it.toInt() }.let { (r, g, b) -> k[0] to ((0xff shl 24) or (r shl 16) or (g shl 8) or b) } }.toMap()
        val w = j["width"].asInt(); val h = j["height"].asInt(); val start = j["start"].asInt()
        val pictures = j["pictures"].asArray().map { p -> p.asString().let { s -> IntArray(s.length) { rgb.getValue(s[it]) } } }
        val gray = pictures.map { BallPixels.gray(it) }
        same("motion", j["motion"], Toss.track((1 until pictures.lastIndex).mapNotNull { BallPixels.moved(start + it, gray[it - 1], gray[it], gray[it + 1], w, h) }))
        val (all, moving) = Toss.coloured(pictures.flatMapIndexed { i, p -> BallPixels.coloured(start + i, p, w, h) }, pictures.size)
        same("colour", j["colour"], all)
        same("colour, still ones out", j["colour_still"], moving)
        val want = ints(j["is_ball"])
        j["colours"].asArray().map(::ints).forEachIndexed { i, (r, g, b) ->
            assertEquals(want[i] == 1, BallPixels.isBallColour((r shl 16) or (g shl 8) or b), "$r $g $b")
        }
    }

    @Test
    fun `whole sessions come out as the desktop has them`() {
        val cases = Fixtures.load("/toss/cases.json")["cases"].asArray()
        assertTrue(cases.size >= 10)
        for (c in cases) {
            val name = c["name"].asString()
            val fps = c["fps"].asDouble()
            val more = (c as Json.Obj).map
            val body = more["body_scale"]?.asDouble()
            val seen = c["serves"].asArray().map { s ->
                Toss.Seen(s["serve"].asInt(), s["contact"].asInt(), s["torso"].asDouble(), s["midline"].asDouble(),
                    (s["tracks"] as Json.Obj).map.mapValues { (det, t) ->
                        Toss.cleaned(Toss.Track(ints(t["frames"]).toIntArray(), t["x"].asDoubleArray(), t["y"].asDoubleArray()), fps).also {
                            assertEquals(ints(t["kept"]), it.frames.toList(), "$name, serve ${s["serve"].asInt()}, $det")
                        }
                    })
            }
            val r = Toss.resolve(seen, fps, c["slowed"].asDouble(), body)
            if (c["scale"] is Json.Null) assertEquals(null, r.scale, name) else assertRelClose(c["scale"].asDouble(), r.scale!!, msg = "$name scale")
            assertEquals(more["by_height"] == Json.Bool(true), r.byHeight, "$name by height")
            assertEquals(c["csv"].asString(), TossCsv.write(r, "flag"), name)
            c["results"].asArray().zip(r.results).forEach { (want, got) ->
                val at = "$name, serve ${got.serve}"
                assertEquals(want["rejected"].asString(), got.rejected, at)
                assertEquals(c["detectors"][got.serve.toString()].asString(), r.detectors[got.serve], at)
                assertEquals(want["n_points"].asInt(), got.nPoints, at)
                for ((k, v) in listOf("apex_frame" to got.apexFrame, "apex_height" to got.apexHeight, "apex_height_m" to got.apexHeightM,
                    "apex_x" to got.apexX, "x_at_contact" to got.xAtContact, "rise_time" to got.riseTime, "px_per_m" to got.pxPerM, "residual" to got.residual)) {
                    if (want[k] is Json.Null) assertTrue(v.isNaN(), "$at: $k $v") else assertRelClose(want[k].asDouble(), v, atol = 1e-6, msg = "$at: $k")
                }
            }
        }
    }

    @Test
    fun `the hitting hand shows where the net is`() {
        fun serve(goes: Double) = PoseTrack(1, 100, 50.0, Array(20) { t -> Array(Landmark.COUNT) { doubleArrayOf(500 + goes * minOf(t, 16 - t), 300.0) } },
            Array(20) { DoubleArray(Landmark.COUNT) { 1.0 } }) to 108
        assertEquals(1, Toss.netward(listOf(serve(9.0), serve(5.0), serve(7.0), serve(-1.0)), true))
        assertEquals(-1, Toss.netward(listOf(serve(-9.0)), true))
        assertEquals(0, Toss.netward(listOf(serve(-9.0), serve(4.0)), true))
        assertEquals(0, Toss.netward(emptyList(), true))
        val m = Toss.Measured(1, apexHeightM = 0.7, xAtContact = -0.4)
        assertEquals(mapOf("toss_height" to 0.7, "toss_forward" to 0.4), Toss.values(m, true, "side", -1))
        assertEquals(mapOf("toss_side" to -0.4), Toss.values(m, false, "rear", 0))
        assertEquals(emptyMap(), Toss.values(Toss.Measured(1, rejected = "x"), true, "side", 1))
    }

    @Test
    fun `metres are believed only when they give a person's size`() {
        val r = Toss.Resolved(listOf(Toss.Measured(1, pxPerM = 230.0)), emptyMap(), 230.0)
        fun seen(torso: Double) = listOf(Toss.Seen(1, 0, torso, 0.0, emptyMap()))
        assertTrue(Toss.believable(r, seen(127.0)))
        assertFalse(Toss.believable(r, seen(260.0)))
        assertFalse(Toss.believable(Toss.Resolved(emptyList(), emptyMap(), null), seen(127.0)))
        assertEquals("", TossCsv.flag(r, 0.55, true))
        assertEquals("implausible-scale(torso 1.13 m)", TossCsv.flag(r, 1.13, false))

        // With a height it is this player's size that decides, whatever a torso usually is.
        fun known(body: Double, by: Boolean = false) = Toss.Resolved(r.results, emptyMap(), 230.0, body, by)
        assertTrue(Toss.believable(known(250.0), seen(80.0)))
        assertFalse(Toss.believable(known(300.0), seen(127.0)))
        assertEquals("implausible-scale(by the toss you are 1.30 times your height)", TossCsv.flag(known(300.0), 0.55, false))
        assertTrue(Toss.believable(known(230.0, by = true), seen(127.0)))
        assertEquals("approximate-scale(from your height)", TossCsv.flag(known(230.0, by = true), 0.55, true))
    }
}
