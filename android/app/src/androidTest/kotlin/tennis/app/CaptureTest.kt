package tennis.app

import android.Manifest
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.capture.Camera
import tennis.app.capture.FramingEye
import tennis.app.ml.PoseRunner
import tennis.app.pipeline.Jobs
import tennis.app.store.Session
import tennis.app.store.Setup
import tennis.engine.capture.Framing
import tennis.engine.capture.Framing.Advice
import tennis.engine.pose.Landmark
import java.io.File

@RunWith(AndroidJUnit4::class)
class CaptureTest : ByTouch() {
    /** A real player in a real picture, moved about: the pose model and the rule together. */
    @Test
    fun theGuideReadsARealPlayer() {
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val f = File(target.cacheDir, "framing.mp4")
        inst.context.assets.open(CLIP).use { i -> f.outputStream().use { i.copyTo(it) } }
        val picture = MediaMetadataRetriever().use { it.setDataSource(f.path); it.getFrameAtIndex(0)!! }
            .copy(Bitmap.Config.ARGB_8888, false)

        fun look(b: Bitmap, angle: String = "side") = FramingEye(PoseRunner(target), angle, b.height).use { it.look(b, 1) }
            .also { Log.i(TAG, "$angle ${b.width}x${b.height}: ${it.advice} feet %.2f head %.2f toss %.2f centre %.2f".format(it.feet, it.head, it.tossTop, it.centre)) }

        // As filmed: the toss of this clip does leave the top of the picture (CLAUDE.md, the public samples).
        val filmed = look(picture)
        assertTrue("${filmed.advice}", filmed.advice in setOf(Advice.TOO_CLOSE, Advice.AIM_UP))
        assertTrue("toss top ${filmed.tossTop}", filmed.tossTop < 0)

        fun upright(body: Double, feet: Double, centre: Double = 0.5): Bitmap {
            val k = body * 1920 / ((filmed.feet - filmed.head) * picture.height)
            val left = centre * 1080 - filmed.centre * picture.width * k
            val top = feet * 1920 - filmed.feet * picture.height * k
            return Bitmap.createBitmap(1080, 1920, Bitmap.Config.ARGB_8888).also { b ->
                Canvas(b).apply {
                    drawColor(Color.rgb(90, 130, 170))
                    drawBitmap(picture, null, RectF(left.toFloat(), top.toFloat(), (left + picture.width * k).toFloat(), (top + picture.height * k).toFloat()), null)
                }
            }
        }
        assertEquals(Advice.GOOD, look(upright(0.38, Framing.FEET_TARGET)).advice)
        assertEquals(Advice.AIM_UP, look(upright(0.38, 0.55)).advice)
        assertEquals(Advice.TOO_CLOSE, look(upright(0.60, 0.90)).advice)
        assertEquals(Advice.AIM_RIGHT, look(upright(0.38, Framing.FEET_TARGET, 0.88)).advice)
        assertEquals("too close for a rear camera", Advice.TOO_CLOSE, look(upright(0.38, Framing.FEET_TARGET), "rear").advice)
    }

    /** By touch: to the camera, filming, back, and on to the analysis. The emulator's camera shows no player. */
    @Test
    fun filmingLeadsToAnAnalysis() {
        val permissions = mutableListOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
        if (android.os.Build.VERSION.SDK_INT >= 33) permissions += Manifest.permission.POST_NOTIFICATIONS
        for (p in permissions) ui.grantRuntimePermission(target.packageName, p)

        // Last time: someone stood here, in a session with nothing else in it.
        val stood = FloatArray(33 * 2) { Float.NaN }
        with(Landmark) {
            for ((j, x, y) in listOf(Triple(NOSE, .50f, .47f), Triple(L_SHOULDER, .55f, .54f), Triple(R_SHOULDER, .45f, .54f),
                Triple(L_HIP, .53f, .66f), Triple(R_HIP, .47f, .66f), Triple(L_KNEE, .54f, .76f), Triple(R_KNEE, .46f, .76f),
                Triple(L_ANKLE, .55f, .85f), Triple(R_ANKLE, .45f, .85f))) { stood[2 * j] = x; stood[2 * j + 1] = y }
        }
        val store = Jobs.store(target)
        store.save(Session("side_before", "before", 1, Setup("side", true), 60.0, 1080, 1920, 1, 1, "sound",
            emptyList(), emptyList(), emptyList(), emptyList(), stood))

        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
        tap("Film a session")
        waitFor("Where will the phone stand?")
        tap("From the side")
        shoot("a-where")
        tap("Open the camera")
        waitFor("Stand where you serve", 60)            // said only once a picture has been looked at
        waitFor("White outline")
        shoot("b-framing")
        store.delete("side_before")
        tap("Start when I'm in place")
        waitFor("Filming starts by itself")
        shoot("c-armed")
        // Nobody ever stands there, so it must not have started.
        Thread.sleep(4000)
        assertNotNull(find("Filming starts by itself"))
        // The player walks into place: told so out loud, then filmed with nobody at the phone.
        Camera.pretend = Framing.View(Advice.GOOD, 0.85, 0.47, 0.12, 0.5)
        waitFor("That's right")
        waitFor("Filming  0:05", 40)
        Camera.pretend = null
        shoot("d-filming")
        tap("Stop")
        // The emulator's microphone beeps, so it may hear something; what matters is that it says so in words.
        val end = SystemClock.elapsedRealtime() + 240_000
        while (Jobs.state !is Jobs.State.Failed && SystemClock.elapsedRealtime() < end) SystemClock.sleep(500)
        val failed = Jobs.state as Jobs.State.Failed
        Log.i(TAG, "analysed: ${failed.message} ${failed.rejected}")
        waitFor(failed.message)
        assertTrue(failed.message, failed.message.startsWith("No ball strikes") || "none held up" in failed.message)
        shoot("e-nothing")
        tap("OK")
        assertTrue(Jobs.state is Jobs.State.Idle)

        val uri = target.contentResolver.query(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, arrayOf(MediaStore.Video.Media._ID),
            "${MediaStore.Video.Media.DISPLAY_NAME} LIKE 'Serves_%'", null, "${MediaStore.Video.Media._ID} DESC")!!.use {
            assertTrue("the video is not in the gallery", it.moveToFirst())
            android.content.ContentUris.withAppendedId(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, it.getLong(0))
        }
        MediaMetadataRetriever().use { m ->
            m.setDataSource(target, uri)
            fun meta(k: Int) = m.extractMetadata(k)
            val turn = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)!!.toInt()
            val w = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)!!.toInt()
            val h = meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)!!.toInt()
            val ms = meta(MediaMetadataRetriever.METADATA_KEY_DURATION)!!.toLong()
            Log.i(TAG, "filmed ${w}x$h turned $turn, $ms ms, ${meta(MediaMetadataRetriever.METADATA_KEY_VIDEO_FRAME_COUNT)} frames")
            assertEquals("yes", meta(MediaMetadataRetriever.METADATA_KEY_HAS_AUDIO))
            assertTrue("$ms ms", ms > 4000)
            assertTrue("not upright: ${w}x$h turned $turn", if (turn % 180 == 0) h > w else w > h)
        }
    }

    private companion object {
        const val TAG = "CaptureTest"
        const val CLIP = "clip.mp4"
    }
}
