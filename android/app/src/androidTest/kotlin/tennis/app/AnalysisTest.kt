package tennis.app

import android.net.Uri
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.pipeline.Analysis
import tennis.app.store.Session
import tennis.app.store.SessionStore
import tennis.app.store.Setup
import tennis.engine.pose.Landmark
import java.io.File

/**
 * The emulator check in ANDROID.md: whole clips through the whole pipeline on a device. The session
 * folders are left in `files/parity/` for `clip_parity.py` to compare with the desktop.
 *
 * The clips are test assets that CI makes from public footage (`make_test_clips.py`) and never
 * commits; without them these tests are skipped.
 */
@RunWith(AndroidJUnit4::class)
class AnalysisTest {
    private val inst = InstrumentationRegistry.getInstrumentation()
    private val target = inst.targetContext

    private fun asset(name: String): Uri {
        assumeTrue("no $name test asset; CI makes one", inst.context.assets.list("")?.contains(name) == true)
        val f = File(target.cacheDir, name)
        inst.context.assets.open(name).use { i -> f.outputStream().use { i.copyTo(it) } }
        return Uri.fromFile(f)
    }

    private fun analyse(name: String, angle: String = "side", heightM: Double? = null): Session {
        val store = SessionStore(File(target.filesDir, "parity"))
        val id = name.removeSuffix(".mp4")
        store.delete(id)
        val stages = LinkedHashSet<Analysis.Stage>()
        var last = -1f
        val t0 = SystemClock.elapsedRealtime()
        val s = Analysis(target, store).run(asset(name), id, name, 0L, Setup(angle, rightHanded = true, heightM)) { stage, p ->
            if (stages.add(stage)) last = -1f
            assertTrue("$stage went backwards: $last to $p", p >= last && p <= 1f)
            last = p
        }
        Log.i("AnalysisTest", "$name: ${s.frameCount} frames in ${SystemClock.elapsedRealtime() - t0} ms, " +
            "${s.serves.size} serves, rejected ${s.rejected}")
        assertEquals(Analysis.Stage.entries, stages.toList())

        // The player waits on their feet, in the picture: what the next session's outline is drawn from.
        val stance = s.stance!!
        val feet = stance[2 * Landmark.L_ANKLE + 1]
        assertTrue("feet $feet, head ${stance[1]}", stance[1] in 0f..feet && feet <= 1.05f)

        // What was saved is what was returned, and every picture it names is there.
        val back = store.load(id)!!
        assertEquals(s.toJson().toString(), back.toJson().toString())
        for (serve in back.serves) {
            for ((_, f) in serve.frames) assertTrue("serve ${serve.number} frame $f", store.still(id, serve.number, f).exists())
            for (f in serve.strip) assertTrue(store.still(id, serve.number, f).exists())
        }
        return s
    }

    /** Stored on its side with a quarter-turn flag, as a phone held upright does, and silent. */
    @Test
    fun rotatedSilentClip() {
        val s = analyse("side_rotated.mp4")
        assertEquals("shown size", 1920 to 1080, s.width to s.height)
        assertEquals("pose", s.foundBy)
        assertEquals(1, s.serves.size)
    }

    /** Three silent serves from behind, where the usual model loses the racket arm. */
    @Test
    fun fromBehind() {
        val s = analyse("rear.mp4", "rear")
        assertEquals("${s.rejected}", 3, s.serves.size + s.rejected.size)
        assertTrue("${s.rejected}", s.serves.size >= 2)
    }

    /** Three serves with bounces and strikes, so the session has medians to report. */
    @Test
    fun sessionWithSound() {
        // Nobody's height here: a toss and a height that cannot both be right, to see the height win.
        val s = analyse("side_session.mp4", heightM = 1.30)
        assertTrue("${s.warnings}", s.roughMetres)
        assertEquals("sound", s.foundBy)
        assertEquals(3, s.serves.size)
        assertTrue("medians for ${s.metrics.map { it.id }}", s.metrics.size >= 8)
        assertTrue("margins ${s.margins}", s.margins.size >= 8 && s.metrics.any { it.reading > 0 })
    }

    /** The same session with tosses of known height drawn over it. */
    @Test
    fun tosses() {
        // The tosses are drawn for a 0.55 m torso, which is about 1.80 m of player.
        val s = analyse("side_toss.mp4", heightM = 1.80)
        assertFalse("${s.warnings}", s.roughMetres)
        assertEquals(3, s.serves.size)
        // Drawn 0.45, 0.60 and 0.75 m above the frame the ball is hit in, which may be read one frame off.
        s.serves.map { it.values.getValue("toss_height") }.zip(listOf(0.45, 0.60, 0.75)).forEach { (read, drawn) ->
            assertEquals("${s.warnings}", drawn, read, 0.16)
        }
        assertTrue("${s.metrics.map { it.id }}", s.metrics.map { it.id }.containsAll(listOf("toss_height", "toss_forward")))
    }
}
