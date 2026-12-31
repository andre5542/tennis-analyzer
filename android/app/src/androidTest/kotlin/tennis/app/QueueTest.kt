package tennis.app

import android.accessibilityservice.AccessibilityService
import android.app.NotificationManager
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.pipeline.AnalyseService
import tennis.app.pipeline.Jobs
import tennis.app.store.Setup
import java.io.File

/** A side view and a rear view brought home together: the second waits, and starts by itself. */
@RunWith(AndroidJUnit4::class)
class QueueTest : ByTouch() {
    @After fun letGo() {
        Jobs.hold = false
        if (Build.VERSION.SDK_INT >= 35) shell("device_config delete activity_manager $ALLOWANCE")
    }

    @Test
    fun theSecondVideoWaitsItsTurn() {
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val side = File(target.cacheDir, "side.mp4")
        inst.context.assets.open(CLIP).use { i -> side.outputStream().use { i.copyTo(it) } }
        val rear = File(target.cacheDir, "rear.mp4").apply { writeText("not a video") }
        fun request(f: File, angle: String) = Jobs.Request(Uri.fromFile(f), f.name, 0, "20300101_0000", Setup(angle, true, 1.83.takeIf { angle == "side" }))

        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
        waitFor("Film a session")
        Jobs.hold = true                        // as if the camera were open: the first one stays where it is
        inst.runOnMainSync { Jobs.start(target, request(side, "side")); Jobs.start(target, request(rear, "rear")) }
        waitFor("side.mp4")
        waitFor("Next: rear.mp4, from behind")
        shoot("f-waiting")
        // Both are on disk by now, as they were asked for: the phone may stop the app at any moment.
        fun said(r: Jobs.Request) = listOf(r.uri, r.title, r.recordedAt, r.stamp, r.setup)
        assertEquals(listOf(request(side, "side"), request(rear, "rear")).map(::said), Jobs.left(target).map(::said))
        SystemClock.sleep(3000)
        assertEquals("side.mp4", (Jobs.state as Jobs.State.Running).title)

        tap("Stop")
        val end = SystemClock.elapsedRealtime() + 30_000
        while (Jobs.state !is Jobs.State.Failed && SystemClock.elapsedRealtime() < end) SystemClock.sleep(200)
        // The stopped one leaves nothing behind; the second was tried, and says it was no video.
        assertEquals("rear.mp4", (Jobs.state as Jobs.State.Failed).title)
        assertTrue(Jobs.waiting.isEmpty() && Jobs.failed.isEmpty() && Jobs.left(target).isEmpty())
        tap("OK")
        assertTrue(Jobs.state is Jobs.State.Idle)
    }

    /** The system wants it stopped, its day's worth being used up: everything waits for the player to come back. */
    @Test
    fun aPausedQueueGoesOnWhenTheAppIsOpened() {
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val side = File(target.cacheDir, "side.mp4")
        inst.context.assets.open(CLIP).use { i -> side.outputStream().use { i.copyTo(it) } }
        Jobs.hold = true
        open()
        waitFor("Film a session")
        inst.runOnMainSync {
            for (n in listOf("one.mp4", "two.mp4")) Jobs.start(target, Jobs.Request(Uri.fromFile(side), n, 0, "20300101_0000", Setup("side", true)))
        }
        waitFor("Next: two.mp4")
        inst.runOnMainSync { Jobs.pause = true; Jobs.cancel() }         // what the service's onTimeout does
        until { Jobs.state is Jobs.State.Idle }
        assertEquals(listOf("one.mp4", "two.mp4"), Jobs.left(target).map { it.title })

        open()
        until { (Jobs.state as? Jobs.State.Running)?.title == "one.mp4" }
        waitFor("Next: two.mp4")
        tap("Remove")
        assertEquals(listOf("one.mp4"), Jobs.left(target).map { it.title })

        // Paused with the app on screen, and another video asked for: that one goes behind it.
        inst.runOnMainSync { Jobs.pause = true; Jobs.cancel() }
        until { Jobs.state is Jobs.State.Idle }
        inst.runOnMainSync { Jobs.start(target, Jobs.Request(Uri.fromFile(side), "three.mp4", 0, "20300101_0000", Setup("side", true))) }
        assertEquals("one.mp4", (Jobs.state as Jobs.State.Running).title)
        assertEquals(listOf("one.mp4", "three.mp4"), Jobs.left(target).map { it.title })
        waitFor("Next: three.mp4")
        tap("Remove")
        tap("Stop")
        until { Jobs.state is Jobs.State.Idle }
        assertTrue(Jobs.left(target).isEmpty())
    }

    /** With the phone in the bag the end is only in the notice, so it has to be there until the app is opened. */
    @Test
    fun theNoticeStaysUntilTheAppIsOpened() {
        if (Build.VERSION.SDK_INT >= 33) ui.grantRuntimePermission(target.packageName, android.Manifest.permission.POST_NOTIFICATIONS)
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val side = File(target.cacheDir, "side.mp4")
        inst.context.assets.open(CLIP).use { i -> side.outputStream().use { i.copyTo(it) } }
        val manager = target.getSystemService(NotificationManager::class.java)
        fun ready() = manager.activeNotifications.any { it.id == AnalyseService.NOTE_READY }
        open()
        waitFor("Film a session")
        inst.runOnMainSync { Jobs.start(target, Jobs.Request(Uri.fromFile(side), "bag.mp4", 0, "20300101_0000", Setup("side", true))) }
        waitFor("bag.mp4")
        ui.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME)
        until(300) { Jobs.state is Jobs.State.Done }
        SystemClock.sleep(3000)
        assertTrue("no notice", ready())

        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        waitFor("1 serve, from the side")
        until { Jobs.state is Jobs.State.Idle }
        assertTrue("still there", !ready())
        Jobs.store(target).list().forEach { Jobs.store(target).delete(it.id) }
    }

    /** Android 15 and later stop this kind of work after six hours off screen. Here, after ten seconds. */
    @Test
    fun theDaysWorthRunsOut() {
        assumeTrue(Build.VERSION.SDK_INT >= 35)
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val side = File(target.cacheDir, "side.mp4")
        inst.context.assets.open(CLIP).use { i -> side.outputStream().use { i.copyTo(it) } }
        shell("device_config put activity_manager $ALLOWANCE 10000")
        Jobs.hold = true
        open()
        waitFor("Film a session")
        inst.runOnMainSync { Jobs.start(target, Jobs.Request(Uri.fromFile(side), "long.mp4", 0, "20300101_0000", Setup("side", true))) }
        waitFor("long.mp4")
        ui.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME)
        until(90) { Jobs.state is Jobs.State.Idle }
        assertEquals(listOf("long.mp4"), Jobs.left(target).map { it.title })

        // A service that does not stop in time brings the app down ten seconds later.
        SystemClock.sleep(15_000)
        open()
        until { (Jobs.state as? Jobs.State.Running)?.title == "long.mp4" }
        // And it is not refused: the player being back gives a new allowance.
        SystemClock.sleep(3000)
        assertTrue("${Jobs.state}", Jobs.state is Jobs.State.Running)
        tap("Stop")
        until { Jobs.state is Jobs.State.Idle }
        assertTrue(Jobs.left(target).isEmpty())
    }

    /** What cannot be gone on with says so once, and is not tried again each time the app is opened. */
    @Test
    fun whatCannotGoOnSaysSo() {
        fun left(title: String, tries: Int) {
            // As the queue looks after the app was stopped.
            val r = Jobs.Request(Uri.fromFile(File(target.cacheDir, "gone.mp4")), title, 0, "20300101_0000", Setup("side", true), "side_20300101_0009", tries)
            File(Jobs.work(target).apply { mkdirs() }, "queue.json").writeText(org.json.JSONArray(listOf(r.toJson())).toString())
            open()
            until { (Jobs.state as? Jobs.State.Failed)?.title == title }
        }
        left("Brings the app down.mp4", AnalyseService.MAX_TRIES)
        waitFor("The phone stopped this analysis 3 times at the same place")
        shoot("g-gave-up")
        assertTrue(Jobs.left(target).isEmpty())
        tap("OK")
        left("Was only lent.mp4", 1)
        waitFor("The phone stopped this analysis, and the video can no longer be opened")
        shoot("h-video-gone")
        assertTrue(Jobs.left(target).isEmpty())
        tap("OK")
        assertTrue(Jobs.state is Jobs.State.Idle)
    }

    private fun open() = target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))

    private fun until(seconds: Int = 30, what: () -> Boolean) {
        val end = SystemClock.elapsedRealtime() + seconds * 1000
        while (!what()) { assertTrue("still ${Jobs.state}", SystemClock.elapsedRealtime() < end); SystemClock.sleep(200) }
    }

    private fun shell(command: String) =
        ParcelFileDescriptor.AutoCloseInputStream(ui.executeShellCommand(command)).use { it.readBytes() }

    private companion object {
        const val CLIP = "clip.mp4"
        const val ALLOWANCE = "media_processing_fgs_timeout_duration"
    }
}
