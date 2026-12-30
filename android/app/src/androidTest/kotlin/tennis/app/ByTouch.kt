package tennis.app

import android.graphics.Bitmap
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.FileOutputStream

/** Works the app the way a player does: by the words on screen, so a label nobody can act on fails a test. */
abstract class ByTouch {
    protected val inst = InstrumentationRegistry.getInstrumentation()
    protected val target = inst.targetContext
    protected val ui = inst.uiAutomation
    protected val shots = File(target.filesDir, "screens")

    private fun nodes(n: AccessibilityNodeInfo?): Sequence<AccessibilityNodeInfo> = sequence {
        if (n == null) return@sequence
        yield(n)
        for (i in 0 until n.childCount) yieldAll(nodes(n.getChild(i)))
    }

    /** What is on screen now. The service caches what it saw, and a title that changed in place stays old there. */
    private fun root(): AccessibilityNodeInfo? {
        if (android.os.Build.VERSION.SDK_INT >= 34) ui.clearCache()
        return ui.rootInActiveWindow
    }

    protected fun find(text: String): AccessibilityNodeInfo? =
        nodes(root()).firstOrNull { it.text?.toString()?.startsWith(text) == true }

    /** Whether something on screen now is described to a screen reader this way. */
    protected fun described(text: String): Boolean =
        nodes(root()).any { it.contentDescription?.toString()?.startsWith(text) == true }

    protected fun waitFor(text: String, seconds: Int = 30): AccessibilityNodeInfo {
        val end = SystemClock.elapsedRealtime() + seconds * 1000
        var way = DOWN
        val seen = LinkedHashSet<String>()
        while (SystemClock.elapsedRealtime() < end) {
            // A new screen gets a moment to draw before anything on it is moved.
            repeat(4) { find(text)?.let { return it }; SystemClock.sleep(200) }
            // Lists only build what is near the screen, so look down to the end, then back up, like anyone
            // would. By direction, not class: a row of buttons scrolls too, and pushing it along hides the
            // one being looked for, while a list reports no scrolling class at all.
            val page = nodes(root()).firstOrNull { way in it.actionList }
            nodes(root()).mapNotNullTo(seen) { it.text?.toString() }
            if (page != null) halfPage(way) else way = if (way == DOWN) UP else DOWN
        }
        shoot("lost")
        throw AssertionError("never saw \"$text\"; seen: " + seen.joinToString(" | "))
    }

    /** With a finger, and half a page at a time: the list's own page is as tall as it is, bar included, and steps over a line. */
    private fun halfPage(way: AccessibilityNodeInfo.AccessibilityAction) {
        val m = target.resources.displayMetrics
        val (from, to) = if (way == DOWN) 0.75 to 0.40 else 0.40 to 0.75
        val x = m.widthPixels / 2
        val swipe = ui.executeShellCommand("input swipe $x ${(m.heightPixels * from).toInt()} $x ${(m.heightPixels * to).toInt()} 500")
        ParcelFileDescriptor.AutoCloseInputStream(swipe).use { it.readBytes() }     // over when it says nothing more
    }

    /** What a finger on [text] would press, read afresh: the service caches nodes, enabled or not. */
    protected fun pressable(text: String): AccessibilityNodeInfo? {
        var n: AccessibilityNodeInfo? = waitFor(text)
        while (n != null) {
            n.refresh()
            if (n.isClickable) return n.takeIf { it.isEnabled }
            n = n.parent
        }
        return null
    }

    protected fun tap(text: String) {
        val end = SystemClock.elapsedRealtime() + 5000
        while (true) {
            if (pressable(text)?.performAction(AccessibilityNodeInfo.ACTION_CLICK) == true) break
            if (SystemClock.elapsedRealtime() > end) { shoot("stuck"); throw AssertionError("\"$text\" cannot be tapped") }
            SystemClock.sleep(300)
        }
        SystemClock.sleep(600)
    }

    protected fun texts(): List<String> = nodes(root()).mapNotNull { it.text?.toString() }.toList()

    /** Puts the slider on screen [part] of the way along, as a screen reader does. */
    protected fun slide(part: Double) {
        val bar = nodes(root()).first { it.rangeInfo != null }
        val to = bar.rangeInfo.let { it.min + (it.max - it.min) * part.toFloat() }
        val args = android.os.Bundle().apply { putFloat(AccessibilityNodeInfo.ACTION_ARGUMENT_PROGRESS_VALUE, to) }
        check(bar.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SET_PROGRESS.id, args)) { "the slider does not move" }
        SystemClock.sleep(600)
    }

    protected fun shoot(name: String) {
        SystemClock.sleep(500)
        shots.mkdirs()
        ui.takeScreenshot()?.let { b -> FileOutputStream(File(shots, "$name.jpg")).use { b.compress(Bitmap.CompressFormat.JPEG, 80, it) } }
    }

    private companion object {
        val DOWN: AccessibilityNodeInfo.AccessibilityAction = AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_DOWN
        val UP: AccessibilityNodeInfo.AccessibilityAction = AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_UP
    }
}
