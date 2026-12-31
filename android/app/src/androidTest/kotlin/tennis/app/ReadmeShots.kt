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
        target.startActivity(share("wide.mp4", "My serve.mp4"))
        waitFor("Where was the camera?"); tap("From the side"); waitFor("Height in cm, if you like"); tap("Find my serves")
        waitFor("Your usual serve", 300)
        SystemClock.sleep(1500)
        step("top") { waitFor("1 serve, from the side"); shoot("s1-session") }
        step("serve") {
            tap("Serve 1"); waitFor("At contact"); shoot("s2-contact")
            tap("Trophy"); waitFor("Elbow height at trophy"); shoot("s3-trophy")
            waitFor("Trunk lean at trophy"); shoot("s4-trophy-numbers")
            step("drop") { tap("Racket drop"); SystemClock.sleep(800); shoot("s5-drop") }
            step("contact") { tap("Contact"); waitFor("Arm extension at contact"); shoot("s6-contact-numbers") }
        }
    }
}
