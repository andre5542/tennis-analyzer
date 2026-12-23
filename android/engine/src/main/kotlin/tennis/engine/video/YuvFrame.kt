package tennis.engine.video

import java.nio.ByteBuffer

/**
 * One decoded picture as the codec leaves it: YUV 4:2:0, stored orientation. Reads out of it are
 * in DISPLAY coordinates, so nothing after this class has to know a phone was held upright. That
 * is the rotation trap in CLAUDE.md: the file says 1920x1080 plus a quarter turn, and a crop
 * computed against the stored size lands on the wrong axis without failing.
 *
 * Only the pixels asked for are converted. A player's box is about a third of the frame, and
 * converting the rest to RGB is most of what decoding costs on a phone.
 */
class YuvFrame(
    private val storedW: Int,
    private val storedH: Int,
    private val y: Plane,
    private val u: Plane,
    private val v: Plane,
    private val rotation: Int = 0,
    bt709: Boolean = true,
    private val fullRange: Boolean = false,
    private val left: Int = 0,
    private val top: Int = 0,
) {
    class Plane(val data: ByteBuffer, val rowStride: Int, val pixelStride: Int)

    init {
        require(rotation in setOf(0, 90, 180, 270)) { "rotation $rotation" }
    }

    private val quarter = rotation == 90 || rotation == 270
    val width: Int = if (quarter) storedH else storedW
    val height: Int = if (quarter) storedW else storedH

    // 10-bit fixed point. BT.709 for HD, BT.601 for SD; limited range unless the file says full.
    private val yScale = if (fullRange) 1024 else 1192
    private val yBase = if (fullRange) 0 else 16
    private val rv = if (bt709) (if (fullRange) 1613 else 1836) else (if (fullRange) 1436 else 1634)
    private val gu = if (bt709) (if (fullRange) 192 else 218) else (if (fullRange) 352 else 401)
    private val gv = if (bt709) (if (fullRange) 479 else 546) else (if (fullRange) 731 else 832)
    private val bu = if (bt709) (if (fullRange) 1900 else 2163) else (if (fullRange) 1815 else 2066)

    /** The display-space box as packed ARGB, row by row. The box must be inside the frame. */
    fun argb(x0: Int, y0: Int, w: Int, h: Int, out: IntArray = IntArray(w * h)): IntArray {
        require(x0 >= 0 && y0 >= 0 && x0 + w <= width && y0 + h <= height) { "box $x0,$y0 ${w}x$h in ${width}x$height" }
        require(out.size >= w * h)
        // The same box in stored coordinates, and where each stored pixel lands in `out`.
        val sx0: Int; val sy0: Int; val sw: Int; val sh: Int
        val stepX: Int; val stepY: Int; val start: Int
        when (rotation) {
            0 -> { sx0 = x0; sy0 = y0; sw = w; sh = h; stepX = 1; stepY = w; start = 0 }
            // display (dx, dy) = (H-1-sy, sx)
            90 -> { sx0 = y0; sy0 = storedH - x0 - w; sw = h; sh = w; stepX = w; stepY = -1; start = w - 1 }
            // display (dx, dy) = (W-1-sx, H-1-sy)
            180 -> { sx0 = storedW - x0 - w; sy0 = storedH - y0 - h; sw = w; sh = h; stepX = -1; stepY = -w; start = w * h - 1 }
            // display (dx, dy) = (sy, W-1-sx)
            else -> { sx0 = storedW - y0 - h; sy0 = x0; sw = h; sh = w; stepX = -w; stepY = 1; start = w * (h - 1) }
        }
        val yRow = ByteArray(sw * y.pixelStride)
        val cw = (sx0 + sw + 1) / 2 - sx0 / 2
        val uRow = ByteArray(cw * u.pixelStride)
        val vRow = ByteArray(cw * v.pixelStride)
        for (r in 0 until sh) {
            val sy = sy0 + r
            read(y, top + sy, left + sx0, yRow)
            read(u, (top + sy) / 2, (left + sx0) / 2, uRow)
            read(v, (top + sy) / 2, (left + sx0) / 2, vRow)
            var o = start + r * stepY
            val odd = (left + sx0) and 1
            for (c in 0 until sw) {
                val yy = ((yRow[c * y.pixelStride].toInt() and 0xff) - yBase) * yScale
                val k = minOf((c + odd) shr 1, cw - 1)
                val uu = (uRow[k * u.pixelStride].toInt() and 0xff) - 128
                val vv = (vRow[k * v.pixelStride].toInt() and 0xff) - 128
                val red = clamp((yy + rv * vv + 512) shr 10)
                val green = clamp((yy - gu * uu - gv * vv + 512) shr 10)
                val blue = clamp((yy + bu * uu + 512) shr 10)
                out[o] = (0xff shl 24) or (red shl 16) or (green shl 8) or blue
                o += stepX
            }
        }
        return out
    }

    /** The whole picture as grey levels at [w] x [h], display orientation, for [tennis.engine.pose.MotionRoi]. */
    fun gray(w: Int, h: Int): DoubleArray {
        // Averages a 3x3 of samples per cell: enough to steady the noise, and 16x fewer reads
        // than every pixel of a 1080p frame.
        val out = DoubleArray(w * h)
        val row = ByteArray(storedW * y.pixelStride)
        val sw = if (quarter) h else w
        val sh = if (quarter) w else h
        val xs = Array(sw) { c -> IntArray(3) { k -> ((c + (k + 0.5) / 3) * storedW / sw).toInt().coerceAtMost(storedW - 1) } }
        for (r in 0 until sh) for (k in 0 until 3) {
            val sy = ((r + (k + 0.5) / 3) * storedH / sh).toInt().coerceAtMost(storedH - 1)
            read(y, top + sy, left, row)
            for (c in 0 until sw) {
                var sum = 0
                for (x in xs[c]) sum += row[x * y.pixelStride].toInt() and 0xff
                val at = when (rotation) {
                    0 -> r * w + c
                    90 -> c * w + (w - 1 - r)
                    180 -> (h - 1 - r) * w + (w - 1 - c)
                    else -> (h - 1 - c) * w + r
                }
                out[at] += sum.toDouble()
            }
        }
        val scale = yScale / 1024.0 / 9
        for (i in out.indices) out[i] = ((out[i] - yBase * 9) * scale).coerceIn(0.0, 255.0)
        return out
    }

    private fun read(p: Plane, row: Int, col: Int, into: ByteArray) {
        val at = row * p.rowStride + col * p.pixelStride
        // Absolute bulk get is API 35+; position() on a duplicate works everywhere. The last row
        // of an interleaved plane can end one byte short.
        val b = p.data.duplicate()
        b.position(at)
        b.get(into, 0, minOf(into.size, b.remaining()))
    }

    private fun clamp(x: Int) = if (x < 0) 0 else if (x > 255) 255 else x
}
