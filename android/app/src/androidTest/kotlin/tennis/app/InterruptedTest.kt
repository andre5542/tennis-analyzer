package tennis.app

import android.content.Intent
import android.net.Uri
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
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
        // With a height that overrules the toss, so losing it over a stop would change the metres.
        val setup = alone.load(ID)!!.setup
        assertNotNull(setup.heightM)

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
        val s = Jobs.store(target).list().single()
        assertEquals(alone.load(ID)!!.setup, s.setup)
        assertTrue("the height did not give the metres", s.roughMetres)
        same(ID, Jobs.store(target), s.id)
        assertEquals("left behind", emptyList<String>(), files(Jobs.work(target)))
    }

    /** With no sound the serves are found from pose first. This clip has a rejected serve too, and one read three times. */
    @Test
    fun aSilentClipToo() {
        only("same")
        val store = SessionStore(File(target.cacheDir, "silent"))
        val keep = File(target.cacheDir, "silent-work").apply { deleteRecursively() }
        val setup = alone.load("rear")!!.setup
        var pieces = 0
        fun run(until: Int) = Analysis(target, store, keep) { pieces++ }.also {
            it.run(video("rear.mp4"), "rear", "rear.mp4", 0, setup, cancelled = { pieces >= until })
        }
        // Stopped once the search is over and one serve is read, and again two pieces later.
        for (until in listOf(2, 4)) try { run(until); throw AssertionError("was not stopped") } catch (_: Analysis.Cancelled) { }
        assertEquals(4, files(keep).size)
        assertTrue(run(Int.MAX_VALUE).resumed)
        same("rear", store, "rear")
    }

    private fun files(d: File) = d.walk().filter { it.isFile }.map { it.relativeTo(d).path }.sorted().toList()

    /** Byte for byte, but for the session's own name. */
    private fun same(id: String, store: SessionStore, other: String) {
        val a = alone.dir(id)
        val b = store.dir(other)
        assertEquals(files(a), files(b))
        assertTrue("${files(a)}", files(a).size > 20)
        for (f in files(a)) {
            if (f.endsWith(".jpg")) assertArrayEquals(f, File(a, f).readBytes(), File(b, f).readBytes())
            else assertEquals(f, File(a, f).readText(), File(b, f).readText().replace(other, id))
        }
        Log.i("InterruptedTest", "$id: ${files(a).size} files the same")
    }

    private companion object { const val ID = "side_session" }
}
