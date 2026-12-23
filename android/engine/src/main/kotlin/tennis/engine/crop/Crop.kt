package tennis.engine.crop

import tennis.engine.metrics.Stats
import tennis.engine.pose.Landmark
import tennis.engine.pose.PoseTrack

/** A crop rectangle in full-frame pixels, as `tennis/crop.py`'s `CropBox`. */
data class CropBox(val x0: Int, val y0: Int, val x1: Int, val y1: Int) {
    val width: Int get() = x1 - x0
    val height: Int get() = y1 - y0
}

/**
 * Port of `tennis/crop.py`'s geometry: a portrait box around the player,
 * sized from their own pixel height so two clips shot from different
 * distances give cells with the player the same size. Rendering the crop is
 * the app's job; this only decides where it is.
 *
 * Kept line for line with the Python, including what looks odd: when the box
 * is taller than the frame it is capped to the frame without re-deriving the
 * width, so the aspect is not preserved there. `crop/cases.json` pins that.
 */
object Crop {
    const val OUTPUT_W = 720
    const val OUTPUT_H = 960

    fun compute(
        track: PoseTrack,
        frameW: Int,
        frameH: Int,
        frames: List<Int>? = null,
        heightFactor: Double = 1.55,
        headBias: Double = 0.85,
        aspect: Double = OUTPUT_W.toDouble() / OUTPUT_H,
    ): CropBox {
        // `frames` restricts the measurement to the checkpoint span, so walking
        // to collect balls does not inflate the box. Frames outside the track
        // are dropped; if none is left, the whole window is used.
        var rows: List<Int> = (0 until track.nFrames).toList()
        if (!frames.isNullOrEmpty()) {
            val idx = frames.map { it - track.startFrame }.filter { it in 0 until track.nFrames }
            if (idx.isNotEmpty()) rows = idx
        }

        val xs = ArrayList<Double>()
        val ys = ArrayList<Double>()
        for (t in rows) for (lm in 0 until Landmark.COUNT) {
            val x = track.x(t, lm)
            val y = track.y(t, lm)
            if (x.isFinite()) xs.add(x)
            if (y.isFinite()) ys.add(y)
        }
        if (xs.size < 4 || ys.size < 4) {
            val side = (minOf(frameW, frameH) * 0.6).toInt()
            return CropBox(0, 0, (side * aspect).toInt(), side)
        }

        val yArr = ys.toDoubleArray()
        val top = Stats.percentile(yArr, 1.0)
        val bottom = Stats.percentile(yArr, 99.0)
        val bodyH = maxOf(bottom - top, 40.0)

        var boxH = bodyH * heightFactor
        var boxW = boxH * aspect

        // Horizontal centre from the hips, which barely move during a serve.
        val hips = rows.flatMap { t -> listOf(track.x(t, Landmark.L_HIP), track.x(t, Landmark.R_HIP)) }
            .filter { it.isFinite() }
        val cx = if (hips.isNotEmpty()) Stats.median(hips.toDoubleArray())
        else Stats.median(xs.toDoubleArray())

        // The racket overflows upward, never down, so the spare height goes up.
        val extra = boxH - bodyH
        var x0 = cx - boxW / 2
        var y0 = top - extra * headBias

        // Slide back inside the frame rather than clipping.
        x0 = minOf(maxOf(0.0, x0), maxOf(0.0, frameW - boxW))
        y0 = minOf(maxOf(0.0, y0), maxOf(0.0, frameH - boxH))
        boxW = minOf(boxW, frameW.toDouble())
        boxH = minOf(boxH, frameH.toDouble())

        // Even dimensions: ffmpeg rounds an odd crop down, and on the phone
        // the same request keeps the overlay and the still in agreement.
        val w = boxW.toInt() and 1.inv()
        val h = boxH.toInt() and 1.inv()
        return CropBox(x0.toInt(), y0.toInt(), x0.toInt() + w, y0.toInt() + h)
    }
}
