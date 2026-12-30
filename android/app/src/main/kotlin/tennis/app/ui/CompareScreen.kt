package tennis.app.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import tennis.app.store.Serve
import tennis.app.store.Session
import tennis.app.store.SessionStore
import tennis.engine.metrics.History
import tennis.engine.metrics.Metrics
import tennis.engine.metrics.Practice
import tennis.engine.metrics.SideBySide
import tennis.engine.overlay.Overlay
import kotlin.math.abs
import kotlin.math.roundToInt

private fun strip(s: Session, v: Serve) = SideBySide.Strip(v.strip, v.frames.getValue("contact"), s.fps)

/** The serve that stands for [s]: its most usual one for [id], the number being worked on, or over all of them. */
private fun usualServe(s: Session, id: String?): Serve? {
    val serves = s.counted.filter { "contact" in it.frames && it.strip.isNotEmpty() }
    val values = serves.map { it.values }
    return (id?.let { Practice.typical(values, it) } ?: SideBySide.mostUsual(values))?.let { serves[it] }
}

/** A usual serve of [now] beside one of an earlier session, both moved by one slider. */
@Composable
fun CompareScreen(store: SessionStore, now: Session, onBack: () -> Unit) {
    val earlier by produceState<List<Session>?>(null, now.id) { value = withContext(Dispatchers.IO) { store.earlier(now) } }
    var chosen by rememberSaveable { mutableStateOf<String?>(null) }
    // The first one: over weeks a serve moves by more than it does since last time.
    val then = earlier?.let { all -> all.firstOrNull { it.id == chosen } ?: all.firstOrNull() }
    val topic = topic(LocalContext.current)
    val id = topic?.id(now.setup.angle)?.takeIf { i -> then != null && listOf(now, then).all { s -> s.metrics.any { it.id == i } } }
    val new = remember(now, id) { usualServe(now, id) }
    val old = remember(then, id) { then?.let { usualServe(it, id) } }

    Page("Then and now", onBack) { pad ->
        if (then == null || new == null || old == null) {
            if (earlier != null) Text("There is no earlier session to put beside this one.", Modifier.padding(pad).padding(16.dp))
            return@Page
        }
        val a = remember(then, old) { strip(then, old) }
        val b = remember(now, new) { strip(now, new) }
        val times = remember(a, b) { SideBySide.times(a, b) }
        val moments = Words.checkpoints(now.setup.angle).filter { it in old.frames && it in new.frames }
        // One of the moments, each side at its own, or a time from contact, the same for both.
        var moment by rememberSaveable { mutableStateOf<String?>("contact") }
        var time by rememberSaveable { mutableStateOf(0.0) }
        var lines by rememberSaveable { mutableStateOf(true) }
        val at = moment?.takeIf { it in moments }
        val oldFrame = at?.let { old.frames.getValue(it) } ?: a.at(time)
        val newFrame = at?.let { new.frames.getValue(it) } ?: b.at(time)
        val step = (at?.let { b.time(newFrame) } ?: time).let { t -> times.indices.minByOrNull { abs(times[it] - t) } ?: 0 }

        Column(Modifier.padding(pad)) {
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (m in moments) FilterChip(selected = at == m, onClick = { moment = m }, label = { Text(Words.CHECKPOINT.getValue(m)) })
            }
            Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Side("Then", then, old, oldFrame, a, at, lines, store)
                    Side("Now", now, new, newFrame, b, at, lines, store)
                }
                if (times.size > 1) Slider(value = step.toFloat(), onValueChange = { moment = null; time = times[it.roundToInt().coerceIn(times.indices)] },
                    valueRange = 0f..times.lastIndex.toFloat())
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(if (at != null && at != "contact") "Each at its own ${Words.CHECKPOINT.getValue(at).lowercase()}." else "Both the same time from contact.",
                        Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                    FilterChip(selected = lines, onClick = { lines = !lines }, label = { Text("Lines") })
                }
                if (at != null) Moved(now, then, at)
                val all = earlier.orEmpty()
                if (all.size > 1) {
                    Text("Compare with", style = MaterialTheme.typography.titleSmall)
                    val days = all.groupingBy { Words.day(it.recordedAt) }.eachCount()
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        for (s in all) FilterChip(selected = s.id == then.id, onClick = { chosen = s.id },
                            label = { Text(Words.day(s.recordedAt).let { if (days.getValue(it) > 1) Words.date(s.recordedAt) else it }) })
                    }
                }
                Text("Each side is a usual serve of its session" + (id?.let { ", by ${Words.name(it).replaceFirstChar(Char::lowercase)}" } ?: "") +
                    ", not the best one. Only fair if the phone stood in the same place, at the same height.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Spacer(Modifier.height(24.dp))
            }
        }
    }
}

/** Every crop is sized by the player's own body, so the player is as tall on both sides. */
@Composable
private fun RowScope.Side(word: String, s: Session, v: Serve, frame: Int, strip: SideBySide.Strip, moment: String?, lines: Boolean, store: SessionStore) = Column(Modifier.weight(1f)) {
    val overlay = remember(v, frame) { v.points[frame]?.let { Overlay(it, v.cropW, v.cropH, s.setup.rightHanded) } }
    val tallest = (LocalConfiguration.current.screenHeightDp / 2).dp
    StillImage(store.still(s.id, v.number, frame), Modifier.heightIn(max = tallest).aspectRatio(v.cropW.toFloat() / v.cropH, matchHeightConstraintsFirst = true)) {
        if (lines && overlay != null) {
            draw(overlay.skeleton(), v.cropW)
            if (moment != null) draw(overlay.measure(moment), v.cropW)
        }
    }
    Text(word, fontWeight = FontWeight.SemiBold)
    Text(Words.day(s.recordedAt), style = MaterialTheme.typography.bodySmall)
    Text(Words.fromContact(strip.time(frame), s.fps), style = MaterialTheme.typography.bodySmall)
}

/** The two sessions' usual numbers for a moment. Not the two serves' own: one serve says little. */
@Composable
private fun Moved(now: Session, then: Session, moment: String) {
    val changes = remember(now, then) { History.changes(now.comparable(then), then.comparable(now)) }
    val rows = now.metrics.associateBy { it.id }
    val ids = Words.VALUES.getValue(moment).filter { id -> id in changes && Metrics.LABELS.first { it.id == id }.angles.contains(now.setup.angle) }
    if (ids.isEmpty()) return
    Text("Your usual numbers", style = MaterialTheme.typography.titleSmall)
    for (id in ids) {
        val c = changes.getValue(id)
        Column {
            Text(Words.name(id))
            Row {
                Text(Words.value(id, c.before), Modifier.weight(1f))
                Text(Words.value(id, rows.getValue(id).median), Modifier.weight(1f), fontWeight = if (c.clear) FontWeight.SemiBold else FontWeight.Normal)
            }
            Text(if (c.clear) "Moved by more than the margin of error." else "About the same.", style = MaterialTheme.typography.bodySmall,
                color = if (c.clear) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}
