package tennis.app

import android.content.Intent
import android.net.Uri
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.pipeline.Jobs
import tennis.app.store.Setup
import java.io.File

/** A side view and a rear view brought home together: the second waits, and starts by itself. */
@RunWith(AndroidJUnit4::class)
class QueueTest : ByTouch() {
    @After fun letGo() { Jobs.hold = false }

    @Test
    fun theSecondVideoWaitsItsTurn() {
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val side = File(target.cacheDir, "side.mp4")
        inst.context.assets.open(CLIP).use { i -> side.outputStream().use { i.copyTo(it) } }
        val rear = File(target.cacheDir, "rear.mp4").apply { writeText("not a video") }
        fun request(f: File, angle: String) = Jobs.Request(Uri.fromFile(f), f.name, 0, "20300101_0000", Setup(angle, true))

        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
        waitFor("Film a session")
        Jobs.hold = true                        // as if the camera were open: the first one stays where it is
        inst.runOnMainSync { Jobs.start(target, request(side, "side")); Jobs.start(target, request(rear, "rear")) }
        waitFor("side.mp4")
        waitFor("Next: rear.mp4, from behind")
        shoot("f-waiting")
        SystemClock.sleep(3000)
        assertEquals("side.mp4", (Jobs.state as Jobs.State.Running).title)

        tap("Stop")
        val end = SystemClock.elapsedRealtime() + 30_000
        while (Jobs.state !is Jobs.State.Failed && SystemClock.elapsedRealtime() < end) SystemClock.sleep(200)
        // The stopped one leaves nothing behind; the second was tried, and says it was no video.
        assertEquals("rear.mp4", (Jobs.state as Jobs.State.Failed).title)
        assertTrue(Jobs.waiting.isEmpty() && Jobs.failed.isEmpty())
        tap("OK")
        assertTrue(Jobs.state is Jobs.State.Idle)
    }

    private companion object { const val CLIP = "clip.mp4" }
}
