package tennis.engine.pose

/** BlazePose's 33-landmark indices, the ones the engine actually reads. */
object Landmark {
    const val NOSE = 0
    const val L_EAR = 7
    const val R_EAR = 8
    const val L_SHOULDER = 11
    const val R_SHOULDER = 12
    const val L_ELBOW = 13
    const val R_ELBOW = 14
    const val L_WRIST = 15
    const val R_WRIST = 16
    const val L_HIP = 23
    const val R_HIP = 24
    const val L_KNEE = 25
    const val R_KNEE = 26
    const val L_ANKLE = 27
    const val R_ANKLE = 28
    const val L_HEEL = 29
    const val R_HEEL = 30
    const val COUNT = 33
}

/**
 * Port of `tennis/pose.py`'s `PoseTrack`: the landmarks for one serve window,
 * in full-frame pixels, NaN where not detected.
 *
 * `xy[t][landmark] = [x, y]`; `visibility[t][landmark]`. The model is the one
 * the Python side has, because the checkpoint logic reads it and nothing else;
 * `:app` decides how a landmarker's output is filled into it,
 * not what shape it takes.
 */
class PoseTrack(
    val serveIndex: Int,
    val startFrame: Int,
    val fps: Double,
    val xy: Array<Array<DoubleArray>>,
    val visibility: Array<DoubleArray>,
) {
    val nFrames: Int get() = xy.size

    fun x(t: Int, lm: Int) = xy[t][lm][0]
    fun y(t: Int, lm: Int) = xy[t][lm][1]

    /** Fraction of frames with the nose found, as `pose.PoseTrack.detection_rate`. */
    val detectionRate: Double
        get() = if (nFrames == 0) 0.0 else xy.count { it[Landmark.NOSE][0].isFinite() }.toDouble() / nFrames

    /** (x, y) of a landmark pair's mean per frame; NaN only where both are NaN. */
    private fun pairMean(t: Int, a: Int, b: Int): DoubleArray {
        val out = DoubleArray(2)
        for (k in 0..1) {
            val va = xy[t][a][k]
            val vb = xy[t][b][k]
            out[k] = when {
                va.isFinite() && vb.isFinite() -> (va + vb) / 2
                va.isFinite() -> va
                vb.isFinite() -> vb
                else -> Double.NaN
            }
        }
        return out
    }

    /** Shoulder-to-hip distance per frame; the scale-invariance unit. */
    fun torsoLength(): DoubleArray = DoubleArray(nFrames) { t ->
        val sh = pairMean(t, Landmark.L_SHOULDER, Landmark.R_SHOULDER)
        val hp = pairMean(t, Landmark.L_HIP, Landmark.R_HIP)
        Math.hypot(sh[0] - hp[0], sh[1] - hp[1])
    }
}
