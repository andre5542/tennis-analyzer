package tennis.app.capture

import android.graphics.Bitmap
import tennis.app.ml.PoseRunner
import tennis.engine.capture.Framing

/** Finds the player in a picture from the camera and says how they are framed. */
class FramingEye(private val runner: PoseRunner, private val angle: String, private val filmedHeight: Int) : AutoCloseable {
    fun look(picture: Bitmap, atMs: Long): Framing.View {
        val points = runner.detect(picture, atMs)?.also {
            for (j in 0 until PoseRunner.N_LANDMARKS) { it[3 * j] /= picture.width; it[3 * j + 1] /= picture.height }
        }
        return Framing.look(points, angle, filmedHeight)
    }

    override fun close() = runner.close()
}
