package tennis.app

import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.mediapipe.tasks.core.Delegate
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.ml.PoseRunner
import java.io.File

/**
 * Pose on the device (ANDROID.md): decode a real clip on the device, run pose
 * on every frame, and write the track where the desktop can diff it
 * (`pose_parity.py`). Measures decode and pose time separately, on the CPU
 * delegate for the whole clip and on the GPU delegate for a short stretch
 * where the device has one.
 *
 * The clip is a test asset that CI downloads (`clip.mp4`, never committed);
 * without it the test is skipped rather than failed.
 */
@RunWith(AndroidJUnit4::class)
class PoseSpikeTest {
    @Test
    fun poseOverAWholeClip() {
        val inst = InstrumentationRegistry.getInstrumentation()
        val target = inst.targetContext
        val haveClip = inst.context.assets.list("")?.contains(CLIP) == true
        assumeTrue("no $CLIP test asset; CI downloads one", haveClip)

        val clip = File(target.cacheDir, CLIP)
        inst.context.assets.open(CLIP).use { input -> clip.outputStream().use { input.copyTo(it) } }

        val rows = ArrayList<FloatArray?>()
        val decodeMs = ArrayList<Double>()
        val poseMs = ArrayList<Double>()
        var gpu = "not tried"
        FrameSource(clip.path).use { src ->
            PoseRunner(target, delegate = Delegate.CPU).use { pose ->
                var i = 0
                while (i < src.frameCount) {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val frames = src.batch(i, BATCH)
                    if (frames.isEmpty()) break
                    val per = (SystemClock.elapsedRealtimeNanos() - t0) / 1e6 / frames.size
                    for (f in frames) {
                        decodeMs.add(per)
                        val p0 = SystemClock.elapsedRealtimeNanos()
                        rows.add(pose.detect(f, (rows.size * 1000.0 / src.fps).toLong()))
                        poseMs.add((SystemClock.elapsedRealtimeNanos() - p0) / 1e6)
                        f.recycle()
                    }
                    i += frames.size
                }
            }
            gpu = gpuTiming(target, src)
            File(target.filesDir, OUT).writeText(
                json(src.width, src.height, src.fps, src.rotation, rows, decodeMs, poseMs, gpu)
            )
        }

        val found = rows.count { it != null }
        check(rows.isNotEmpty()) { "decoded no frames" }
        check(found * 2 >= rows.size) { "pose found a player on only $found of ${rows.size} frames" }
    }

    /** Median ms per frame on the GPU delegate over a short stretch, or why not. */
    private fun gpuTiming(target: android.content.Context, src: FrameSource): String = try {
        PoseRunner(target, delegate = Delegate.GPU).use { pose ->
            val frames = src.batch(0, minOf(30, src.frameCount))
            val ms = frames.mapIndexed { k, f ->
                val t0 = SystemClock.elapsedRealtimeNanos()
                pose.detect(f, (k * 1000.0 / src.fps).toLong())
                ((SystemClock.elapsedRealtimeNanos() - t0) / 1e6).also { f.recycle() }
            }.drop(5).sorted()
            if (ms.isEmpty()) "no frames" else "%.1f".format(ms[ms.size / 2])
        }
    } catch (e: Throwable) {
        "unavailable: ${e.javaClass.simpleName}: ${e.message?.take(120)}"
    }

    private fun json(
        w: Int, h: Int, fps: Double, rotation: Int, rows: List<FloatArray?>,
        decodeMs: List<Double>, poseMs: List<Double>, gpu: String,
    ): String {
        fun num(v: Float) = if (v.isFinite()) v.toString() else "null"
        // An exception message can hold newlines and quotes; JSON allows neither raw.
        fun str(v: String) = v.replace("\\", "\\\\").replace("\"", "'")
            .map { if (it < ' ') ' ' else it }.joinToString("")
        val sb = StringBuilder()
        sb.append("{\"width\":$w,\"height\":$h,\"fps\":$fps,\"rotation\":$rotation,")
        sb.append("\"device\":\"").append(str(android.os.Build.MODEL)).append("\",")
        sb.append("\"abi\":\"").append(android.os.Build.SUPPORTED_ABIS.firstOrNull() ?: "").append("\",")
        sb.append("\"gpu_ms_median\":\"").append(str(gpu)).append("\",")
        sb.append("\"decode_ms\":").append(decodeMs.joinToString(",", "[", "]") { "%.2f".format(it) }).append(',')
        sb.append("\"pose_ms\":").append(poseMs.joinToString(",", "[", "]") { "%.2f".format(it) }).append(',')
        sb.append("\"frames\":[")
        rows.forEachIndexed { t, r ->
            if (t > 0) sb.append(',')
            if (r == null) sb.append("null")
            else sb.append(r.joinToString(",", "[", "]") { num(it) })
        }
        sb.append("]}")
        return sb.toString()
    }

    private companion object {
        const val CLIP = "clip.mp4"
        const val OUT = "pose_device.json"
        const val BATCH = 8
    }
}
