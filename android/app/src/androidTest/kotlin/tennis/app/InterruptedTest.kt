package tennis.app

import android.content.Intent
import android.net.Uri
import android.os.Process
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.pipeline.Analysis
import tennis.app.pipeline.Jobs
import tennis.app.store.SessionStore
import java.io.File

/**
 * An analysis stopped again and again ends the same as one left alone. A test cannot outlive the
 * app it kills, so `scripts/emulator_interrupt.sh` does the stopping, and this is only its first
 * part and its last. Without its `part` argument both are skipped.
 */
@RunWith(AndroidJUnit4::class)
class InterruptedTest {
    private val inst = InstrumentationRegistry.getInstrumentation()
    private val target = inst.targetContext
    private val alone = SessionStore(File(target.filesDir, "parity"))      // AnalysisTest left it

    private fun only(part: String) = assumeTrue(InstrumentationRegistry.getArguments().getString("part") == part)

    private fun video(name: String): Uri {
        val f = File(target.filesDir, name)
        inst.context.assets.open(name).use { i -> f.outputStream().use { i.copyTo(it) } }
        return Uri.fromFile(f)
    }

    @Test
    fun begin() {
        only("begin")
        File(target.filesDir, "sessions").deleteRecursively()
        Jobs.work(target).deleteRecursively()
        val setup = alone.load(ID)!!.setup

        // The first serve of another video, for the script to put among this one's. It has the same
        // serves at the same moments under more sky, so only its key tells them apart.
        val elsewhere = File(target.cacheDir, "elsewhere").apply { deleteRecursively() }
        var enough = false
        val other = Analysis(target, SessionStore(File(target.cacheDir, "nowhere")), elsewhere) { enough = true }
        try {
            other.run(video("side_toss.mp4"), "x", "x", 0, setup, cancelled = { enough })
            throw AssertionError("was not stopped")
        } catch (_: Analysis.Cancelled) { }
        elsewhere.walk().single { it.isFile }.copyTo(File(target.filesDir, "other.bin"), overwrite = true)

        target.startActivity(Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK))
        val uri = video("$ID.mp4")
        inst.runOnMainSync { Jobs.start(target, Jobs.Request(uri, "$ID.mp4", 0, "20300101_0000", setup)) }
        val end = SystemClock.elapsedRealtime() + 180_000
        while (Jobs.work(target).walk().none { it.name == "serve-001.bin" }) {
            assertTrue("no serve saved, ${Jobs.state}", SystemClock.elapsedRealtime() < end)
            SystemClock.sleep(50)
        }
        SystemClock.sleep(3000)         // well into the second
        Process.killProcess(Process.myPid())
    }

    @Test
    fun sameAsLeftAlone() {
        only("same")
        val store = Jobs.store(target)
        val s = store.list().single()
        val a = alone.dir(ID)
        val b = store.dir(s.id)
        fun files(d: File) = d.walk().filter { it.isFile }.map { it.relativeTo(d).path }.sorted().toList()
        assertEquals(files(a), files(b))
        for (f in files(a)) {
            if (f.endsWith(".jpg")) assertArrayEquals(f, File(a, f).readBytes(), File(b, f).readBytes())
            else assertEquals(f, File(a, f).readText(), File(b, f).readText().replace(s.id, ID))
        }
        assertTrue("${files(a)}", files(a).size > 20)
        assertEquals("left behind", emptyList<String>(), files(Jobs.work(target)))
    }

    private companion object { const val ID = "side_session" }
}
