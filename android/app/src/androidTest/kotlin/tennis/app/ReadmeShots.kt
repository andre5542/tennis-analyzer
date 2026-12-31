package tennis.app

import android.content.Intent
import android.net.Uri
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Scratch: the README's pictures of the app, from two real public clips. Nothing is edited. */
@RunWith(AndroidJUnit4::class)
class ReadmeShots : ByTouch() {
    private fun share(asset: String, name: String): Intent {
        val clip = File(target.cacheDir, name)
        inst.context.assets.open(asset).use { i -> clip.outputStream().use { i.copyTo(it) } }
        return Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            .setAction(Intent.ACTION_SEND).setType("video/mp4").putExtra(Intent.EXTRA_STREAM, Uri.fromFile(clip))
    }
    private fun step(what: String, f: () -> Unit) = try { f() } catch (e: Throwable) { android.util.Log.e("AnalysisTest", "SHOT $what: ${e.message}") }

    @Test
    fun pictures() {
        File(target.filesDir, "sessions").deleteRecursively()
        ui.grantRuntimePermission(target.packageName, android.Manifest.permission.POST_NOTIFICATIONS)
        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        waitFor("Before you film"); shoot("r1-empty")
        target.startActivity(share("wide.mp4", "Tennis court.mp4"))
        waitFor("Where was the camera?"); tap("From the side"); tap("Find my serves")
        waitFor("Your usual serve", 300)
        step("first") { shoot("r2-first") }
        tap("Back")
        waitFor("Analyse a video")
        target.startActivity(share("upright.mp4", "My serve.mp4"))
        waitFor("Where was the camera?"); tap("From the side"); waitFor("Height in cm, if you like"); shoot("r3-setup"); tap("Find my serves")
        step("working") { waitFor("Watching each serve", 60); shoot("r4-working") }
        waitFor("Your usual serve", 300)
        SystemClock.sleep(1500)
        shoot("r5-session")
        step("numbers") { waitFor("Knee angle at trophy"); shoot("r6-numbers") }
        step("list") { waitFor("Wrist height at contact"); shoot("r7-numbers") }
        step("serve") {
            tap("Serve 1"); waitFor("At contact"); shoot("r8-contact")
            tap("Trophy"); waitFor("before contact"); shoot("r9-trophy")
            tap("Racket drop"); SystemClock.sleep(800); shoot("r10-drop")
        }
        step("back") { tap("Back"); waitFor("Your usual serve") }
        step("compare") {
            tap("See it beside an earlier session"); waitFor("Then"); waitFor("Now"); shoot("r11-compare")
            tap("Trophy"); SystemClock.sleep(800); shoot("r12-compare-trophy"); tap("Back")
        }
        step("home") { tap("Back"); waitFor("Analyse a video"); shoot("r13-home") }
    }
}
