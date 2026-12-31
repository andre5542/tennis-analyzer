package tennis.engine.video

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class YuvFrameTest {
    /** A stored picture whose brightness is `10 + x + 3y` and whose colour splits left from right. */
    private fun frame(w: Int, h: Int, rotation: Int, interleaved: Boolean = false, full: Boolean = true): YuvFrame {
        val stride = w + 6                      // codecs pad rows
        val y = ByteBuffer.allocate(stride * h)
        for (r in 0 until h) for (c in 0 until w) y.put(r * stride + c, (10 + c + 3 * r).toByte())
        val ps = if (interleaved) 2 else 1
        val cs = w / 2 * ps + 4
        // An interleaved plane is one buffer seen twice, and its last row stops at the last sample.
        val uv = ByteBuffer.allocate(cs * (h / 2) * 2)
        val u = if (interleaved) uv else ByteBuffer.allocate(cs * h / 2)
        val v = if (interleaved) uv.duplicate().apply { position(1) }.slice() else ByteBuffer.allocate(cs * h / 2)
        for (r in 0 until h / 2) for (c in 0 until w / 2) {
            u.put(r * cs + c * ps, 128.toByte())
            v.put(r * cs + c * ps, (if (c < w / 4) 128 else 178).toByte())
        }
        return YuvFrame(w, h, YuvFrame.Plane(y, stride, 1), YuvFrame.Plane(u, cs, ps), YuvFrame.Plane(v, cs, ps),
            rotation, bt709 = true, fullRange = full)
    }

    private fun green(argb: Int) = (argb shr 8) and 0xff
    private fun red(argb: Int) = (argb shr 16) and 0xff

    /** Where a stored pixel is shown, written out longhand so the class is not checked against itself. */
    private fun shown(sx: Int, sy: Int, w: Int, h: Int, rotation: Int) = when (rotation) {
        0 -> sx to sy
        90 -> (h - 1 - sy) to sx        // clockwise quarter turn: the top edge becomes the right edge
        180 -> (w - 1 - sx) to (h - 1 - sy)
        else -> sy to (w - 1 - sx)
    }

    @Test
    fun `every pixel comes out where the player would see it`() {
        val w = 16; val h = 12
        for (interleaved in listOf(false, true)) for (rot in listOf(0, 90, 180, 270)) {
            val f = frame(w, h, rot, interleaved)
            assertEquals(if (rot % 180 == 0) 16 to 12 else 12 to 16, f.width to f.height)
            val px = f.argb(0, 0, f.width, f.height)
            for (sy in 0 until h) for (sx in 0 until w / 2) {       // the uncoloured half: grey = brightness
                val (dx, dy) = shown(sx, sy, w, h, rot)
                assertEquals(10 + sx + 3 * sy, green(px[dy * f.width + dx]), "rot $rot at $sx,$sy")
            }
            val (rx, ry) = shown(w - 1, 0, w, h, rot)
            assertTrue(red(px[ry * f.width + rx]) > green(px[ry * f.width + rx]) + 60, "rot $rot: colour follows")
        }
    }

    @Test
    fun `a box is the same pixels as that part of the whole`() {
        for (rot in listOf(0, 90, 180, 270)) {
            val f = frame(16, 12, rot)
            val all = f.argb(0, 0, f.width, f.height)
            for ((x0, y0) in listOf(0 to 0, 3 to 2, 5 to 3)) {
                val part = f.argb(x0, y0, 7, 8)
                for (y in 0 until 8) for (x in 0 until 7)
                    assertEquals(all[(y0 + y) * f.width + x0 + x], part[y * 7 + x], "rot $rot box $x0,$y0 at $x,$y")
            }
        }
    }

    @Test
    fun `limited range black and white stretch to 0 and 255`() {
        fun flat(level: Int): Int {
            val y = ByteBuffer.allocate(16).also { b -> repeat(16) { b.put(it, level.toByte()) } }
            val c = ByteBuffer.allocate(4).also { b -> repeat(4) { b.put(it, 128.toByte()) } }
            val f = YuvFrame(4, 4, YuvFrame.Plane(y, 4, 1), YuvFrame.Plane(c, 2, 1), YuvFrame.Plane(c, 2, 1))
            assertEquals(green(f.argb(0, 0, 1, 1)[0]).toDouble(), f.gray(2, 2)[0], 1.0)
            return green(f.argb(0, 0, 1, 1)[0])
        }
        assertEquals(0, flat(16))
        assertEquals(255, flat(235))
    }

    @Test
    fun `the small grey picture is the big one, turned the same way`() {
        for (rot in listOf(0, 90, 180, 270)) {
            val f = frame(24, 12, rot)
            val g = f.gray(f.width / 3, f.height / 3)
            val px = f.argb(0, 0, f.width, f.height)
            // Middle pixel of each 3x3 cell, on a linear ramp, is the cell's mean. Coloured half skipped.
            for (y in 0 until f.height / 3) for (x in 0 until f.width / 3) {
                val p = px[(y * 3 + 1) * f.width + x * 3 + 1]
                if (red(p) == green(p)) assertTrue(abs(green(p) - g[y * (f.width / 3) + x]) <= 1.0, "rot $rot cell $x,$y")
            }
        }
    }

    @Test
    fun `frames are numbered in the order they are shown`() {
        val stored = longArrayOf(0, 120_000, 40_000, 80_000, 240_000, 160_000, 200_000)
        val ix = FrameIndex(stored)
        assertEquals(7, ix.count)
        assertEquals(25.0, ix.fps, 1e-9)
        assertEquals(listOf(0, 3, 1, 2), stored.take(4).map(ix::frameAt))
        assertEquals(1, ix.frameAt(41_000))       // rounded by the decoder
        assertEquals(6, ix.frameAt(999_000))
        assertFalse(ix.variableRate)
    }

    @Test
    fun `a moment falls between the pictures shown around it`() {
        val even = FrameIndex(LongArray(100) { 5_000 + it * 40_000L })
        assertEquals(10.5, even.placeAt(0.42), 1e-9)
        assertEquals(-1.0, even.placeAt(-0.04), 1e-9)
        assertEquals(101.0, even.placeAt(4.04), 1e-9)
        // Three pictures the phone never took: the average rate would be off by up to three.
        val gap = FrameIndex(LongArray(100) { (if (it < 50) it else it + 3) * 40_000L })
        assertEquals(60.25, gap.placeAt(63.25 * 0.04), 1e-9)
        assertEquals(49.5, gap.placeAt(51 * 0.04), 1e-9)
    }

    @Test
    fun `uneven frame times are noticed and rounded ones are not`() {
        assertFalse(FrameIndex(LongArray(60) { Math.round(it * 1e6 / 59.94) }).variableRate)
        var t = 0L
        assertTrue(FrameIndex(LongArray(60) { t += if (it % 5 == 0) 66_000 else 33_000; t }).variableRate)
    }
}
