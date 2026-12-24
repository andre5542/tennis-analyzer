package tennis.app.ml

import android.content.Context
import android.graphics.Bitmap
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker

/**
 * MediaPipe's pose landmarker in VIDEO mode, with the desktop's settings
 * (`tennis/pose.py`: one pose, 0.5 for detection, presence and tracking), so
 * a difference in landmarks is the runtime's and not a tuning difference.
 *
 * VIDEO mode carries tracker state between calls, which CLAUDE.md warns makes
 * pose not reproducible per serve; timestamps must strictly increase over the
 * runner's whole life.
 */
class PoseRunner(
    context: Context,
    modelAsset: String = MODEL_ASSET,
    delegate: Delegate = Delegate.CPU,
) : AutoCloseable {
    private val landmarker: PoseLandmarker = PoseLandmarker.createFromOptions(
        context,
        PoseLandmarker.PoseLandmarkerOptions.builder()
            .setBaseOptions(
                BaseOptions.builder().setModelAssetPath(modelAsset).setDelegate(delegate).build()
            )
            .setRunningMode(RunningMode.VIDEO)
            .setNumPoses(1)
            .setMinPoseDetectionConfidence(0.5f)
            .setMinPosePresenceConfidence(0.5f)
            .setMinTrackingConfidence(0.5f)
            .build(),
    )

    /**
     * Landmarks for one frame as `[x0, y0, v0, x1, y1, v1, ...]` in the
     * bitmap's pixels, 33 landmarks, or null when no pose was found -- the
     * desktop's NaN row.
     */
    fun detect(frame: Bitmap, timestampMs: Long): FloatArray? {
        val result = landmarker.detectForVideo(BitmapImageBuilder(frame).build(), timestampMs)
        val pose = result.landmarks().firstOrNull() ?: return null
        val out = FloatArray(N_LANDMARKS * 3) { Float.NaN }
        for ((j, lm) in pose.withIndex()) {
            if (j >= N_LANDMARKS) break
            out[3 * j] = lm.x() * frame.width
            out[3 * j + 1] = lm.y() * frame.height
            out[3 * j + 2] = lm.visibility().orElse(0f)
        }
        return out
    }

    override fun close() = landmarker.close()

    companion object {
        const val MODEL_ASSET = "pose_landmarker_full.task"

        /** From behind the usual model often follows the tossing arm; this one does not, at twice the time. */
        const val REAR_MODEL_ASSET = "pose_landmarker_heavy.task"

        /** The desktop's `pose.MODEL_OF_ANGLE`, which has the numbers. */
        fun modelFor(angle: String) = if (angle == "rear") REAR_MODEL_ASSET else MODEL_ASSET
        const val N_LANDMARKS = 33
    }
}
