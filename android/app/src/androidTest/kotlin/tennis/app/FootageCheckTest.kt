package tennis.app

import android.net.Uri
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.ui.Words
import tennis.app.video.Clip
import tennis.app.video.FootageCheck
import tennis.engine.video.Footage
import java.io.File

/** The same real serve filmed well and badly (`make_test_clips.py`): each fault is found, and only that one. */
@RunWith(AndroidJUnit4::class)
class FootageCheckTest {
    private val inst = InstrumentationRegistry.getInstrumentation()

    private fun check(name: String): Footage {
        assumeTrue(inst.context.assets.list("")?.contains(name) == true)
        val f = File(inst.targetContext.cacheDir, "check-$name")
        inst.context.assets.open(name).use { i -> f.outputStream().use { i.copyTo(it) } }
        val uri = Uri.fromFile(f)
        val t0 = System.nanoTime()
        return FootageCheck.check(inst.targetContext, uri, Clip(inst.targetContext, uri)).also {
            Log.i("AnalysisTest", "$name: slowed ${it.slowed}, unsteady ${it.unsteady}, moved ${it.movedAt}, ${(System.nanoTime() - t0) / 1_000_000} ms; ${Words.footage(it)}")
        }
    }

    @Test
    fun aTripodAtNormalSpeed() {
        check("side_steady.mp4").let {
            assertEquals(1.0, it.slowed, 0.0)
            assertFalse(it.unsteady)
            assertTrue("${it.movedAt}", it.movedAt.isEmpty())
            // 25 frames a second is all that is left to say.
            assertEquals(1, Words.footage(it).size)
        }
    }

    @Test
    fun eachFaultIsFound() {
        check("side_slow.mp4").let {
            assertEquals(2.0, it.slowed, 0.0)
            assertTrue("${it.movedAt}", !it.unsteady && it.movedAt.isEmpty())
        }
        check("side_handheld.mp4").let {
            assertTrue(it.unsteady)
            assertEquals(1.0, it.slowed, 0.0)
        }
        // The public sample, by hand: the background goes 16 px in two seconds.
        assertTrue(check("side_session.mp4").unsteady)
        check("side_moved.mp4").let {
            assertFalse(it.unsteady)
            assertEquals("${it.movedAt}", 1, it.movedAt.size)
        }
    }
}
