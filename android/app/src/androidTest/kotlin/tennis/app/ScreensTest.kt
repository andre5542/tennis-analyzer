package tennis.app

import android.app.UiAutomation
import android.content.Intent
import android.net.Uri
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import tennis.app.pipeline.Jobs
import java.io.File

/**
 * A player's first visit, by touch: an empty app, a video shared to it, the wait, the session,
 * one serve. It finds things by the words on screen, so a label nobody can act on fails it, and
 * leaves a picture of each step in `files/screens/`.
 */
@RunWith(AndroidJUnit4::class)
class ScreensTest : ByTouch() {
    @Test
    fun aFirstSession() {
        assumeTrue(inst.context.assets.list("")?.contains(CLIP) == true)
        val clip = File(target.cacheDir, "My serves.mp4")
        inst.context.assets.open(CLIP).use { i -> clip.outputStream().use { i.copyTo(it) } }
        File(target.filesDir, "sessions").deleteRecursively()
        if (android.os.Build.VERSION.SDK_INT >= 33) ui.grantRuntimePermission(target.packageName, android.Manifest.permission.POST_NOTIFICATIONS)

        val home = Intent(target, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        target.startActivity(home)
        waitFor("Before you film")
        shoot("1-empty")

        target.startActivity(Intent(home).setAction(Intent.ACTION_SEND).setType("video/mp4")
            .putExtra(Intent.EXTRA_STREAM, Uri.fromFile(clip)))
        waitFor("Where was the camera?")
        // Not startable until the angle is given: a wrong one would spoil every number unseen.
        assertTrue("startable with no angle", pressable("Find my serves") == null)
        tap("From the side")
        waitFor("Height in cm, if you like")
        shoot("2-setup")
        // Turned on its side to look at the screen, the phone keeps the video and what was chosen.
        ui.setRotation(UiAutomation.ROTATION_FREEZE_90)
        SystemClock.sleep(2000)
        waitFor("My serves.mp4")
        assertTrue("the angle is forgotten", pressable("Find my serves") != null)
        shoot("2-setup-turned")
        ui.setRotation(UiAutomation.ROTATION_FREEZE_0)
        SystemClock.sleep(2000)
        waitFor("My serves.mp4")
        tap("Find my serves")
        waitFor("Watching each serve", 120)
        shoot("3-working")

        waitFor("Your usual serve", 300)
        waitFor("3 serves")
        waitFor("It takes 5 serves to tell a habit from a one-off")
        shoot("4-session")
        tap("Serve 1")
        waitFor("At contact")
        shoot("5-contact")
        waitFor("The arrow points to the target")
        tap("Trophy")
        waitFor("Elbow height at trophy")
        shoot("6-trophy")
        tap("Next")
        waitFor("Serve 2 of 3")
        // A let is taken out, and its numbers with it; then put back.
        tap("Don't count this one")
        waitFor("This one is not counted")
        shoot("9-not-counted")
        assertEquals(2, Jobs.store(target).list().single().counted.size)
        assertTrue("two serves have no usual one", Jobs.store(target).list().single().metrics.isEmpty())
        tap("Count this serve")
        waitFor("Don't count this one")
        assertTrue(Jobs.store(target).list().single().metrics.isNotEmpty())
        tap("Back")
        waitFor("Your usual serve")
        tap("Back")
        waitFor("Analyse a video")
        shoot("7-home")
        assertTrue(Jobs.state is Jobs.State.Idle)

        // Last month's session: this one again, dated back, with a lower elbow.
        val store = Jobs.store(target)
        val now = store.list().single()
        // Three serves are too few to compare, so both sessions are made to claim a basketful.
        // At 60 frames a second, too, or the arm and the drop are left out of the advice.
        fun claimTwenty(o: org.json.JSONObject) = o.apply {
            put("fps", 60.0)
            getJSONArray("metrics").let { a -> for (i in 0 until a.length()) a.getJSONObject(i).put("n", 20) }
        }
        val then = claimTwenty(org.json.JSONObject(now.toJson().toString())).put("id", "side_last_month")
            .put("recorded_at", now.recordedAt - 30L * 24 * 3600 * 1000)
        // Both elbows are made low, this time's by less, so there is one thing to practise and it got better.
        val today = claimTwenty(org.json.JSONObject(now.toJson().toString()))
        for (o in listOf(today, then)) o.getJSONArray("metrics").let { a ->
            for (i in 0 until a.length()) a.getJSONObject(i).let {
                if (it.getString("id") == "trophy_elbow_h") it.put("median", if (o === today) -0.6 else -1.0).put("iqr", 0.1)
            }
        }
        store.dir(now.id).copyRecursively(store.dir("side_last_month"), overwrite = true)
        store.save(tennis.app.store.Session.fromJson(then))
        store.save(tennis.app.store.Session.fromJson(today))
        tap("3 serves")
        waitFor("Get your racket elbow up to your shoulder")
        waitFor("Better than last time already")
        shoot("10-practise")
        tap("See it on a usual serve")
        waitFor("Previous")
        shoot("11-usual-serve")
        tap("Back")
        waitFor("Compared with")
        waitFor("Was ")
        shoot("8-compared")

        // Seven sessions with a little more bend each time, and a contact point that only wanders.
        val reach = listOf(0.21, 0.30, 0.18, 0.27, 0.22, 0.29, 0.23)
        for (i in 0..6) {
            val o = org.json.JSONObject(today.toString()).put("recorded_at", now.recordedAt - (6 - i) * 7L * 24 * 3600 * 1000)
            if (i < 6) o.put("id", "side_week_$i")
            o.getJSONArray("metrics").let { a ->
                for (j in 0 until a.length()) a.getJSONObject(j).let {
                    when (it.getString("id")) {
                        "min_knee_ang" -> it.put("median", 128.0 - 2.5 * i + i % 2).put("iqr", 6.0)
                        "toss_forward" -> it.put("median", reach[i]).put("iqr", 0.12)
                    }
                }
            }
            if (i < 6) store.dir(now.id).copyRecursively(store.dir("side_week_$i"), overwrite = true)
            store.save(tennis.app.store.Session.fromJson(o))
        }
        store.dir("side_last_month").deleteRecursively()
        tap("Back")
        waitFor("Analyse a video")
        tap("3 serves")
        tap("Working on something else?")
        waitFor("What are you working on?")
        shoot("12-pick")
        tap("Leg drive")
        waitFor("Working on: leg drive")
        waitFor("Your knees bend more than when you started")
        waitFor("Only fair if the phone stood in the same place")
        assertTrue("the chart is not said aloud", described("Chart of deepest knee bend, one dot for each of 7 sessions"))
        shoot("13-leg-drive")
        tap("Change")
        tap("Contact point")
        waitFor("No clear change since")
        waitFor("Only fair if the phone stood in the same place")
        shoot("14-contact-point")
        // Picked once: still there on the way back in.
        tap("Back")
        waitFor("Analyse a video")
        tap("3 serves")
        waitFor("Working on: contact point")

        // The first of the seven shows another serve, so that the two sides can be told apart.
        val first = store.list().last()
        store.setOut(first, setOf(first.serves[0].number, first.serves[1].number))
        store.save(store.load(first.id)!!.let { s -> tennis.app.store.Session.fromJson(s.toJson().put("metrics", first.toJson().getJSONArray("metrics"))) })
        tap("See it beside an earlier session")
        waitFor("Both the same time from contact")
        waitFor("Then"); waitFor("Now")
        shoot("15-then-and-now")
        tap("Trophy")
        waitFor("Each at its own trophy")
        waitFor("Your usual numbers")
        waitFor("Now")
        shoot("16-then-and-now-trophy")
        slide(1.0)
        waitFor("Both the same time from contact")
        assertEquals("the two sides are not at the same time", 1, texts().filter { it.endsWith("after contact") }.toSet().size)
        assertEquals(2, texts().count { it.endsWith("after contact") })
        shoot("17-then-and-now-slid")
        tap("Back")
        waitFor("Working on: contact point")
    }

    /** Libraries ask for the network; the installed app must not have it. */
    @Test
    fun hasNoWayToSendAVideoAnywhere() {
        val asked = target.packageManager.getPackageInfo(target.packageName, android.content.pm.PackageManager.GET_PERMISSIONS)
            .requestedPermissions.orEmpty().toList()
        assertTrue("asks for $asked", "android.permission.INTERNET" !in asked)
    }

    private companion object {
        const val CLIP = "side_toss.mp4"
    }
}
