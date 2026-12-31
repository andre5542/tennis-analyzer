package tennis.app.ui

import android.content.Context
import android.content.SharedPreferences
import android.graphics.BitmapFactory
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import tennis.app.store.MetricRow
import tennis.app.store.Serve
import tennis.app.store.Session
import tennis.app.store.SessionStore
import tennis.engine.metrics.History
import tennis.engine.metrics.Metrics
import tennis.engine.metrics.Practice
import tennis.engine.metrics.Trend
import tennis.engine.overlay.Mark
import tennis.engine.overlay.Overlay
import java.io.File
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

@Composable
fun SessionScreen(store: SessionStore, s: Session, onServe: (Int, String) -> Unit, onCompare: () -> Unit, onBack: () -> Unit, onDelete: () -> Unit) {
    var asking by remember { mutableStateOf(false) }
    val earlier by produceState<List<Session>?>(null, s.id) { value = withContext(Dispatchers.IO) { store.earlier(s) } }
    val before = earlier?.lastOrNull()
    val prefs = prefs(LocalContext.current)
    var topic by remember { mutableStateOf(topic(prefs)) }
    var picking by rememberSaveable { mutableStateOf(false) }
    val changes = remember(s, before) {
        before?.let { b -> History.changes(s.comparable(b), b.comparable(s)) }.orEmpty()
    }
    Page(Words.date(s.recordedAt), onBack, actions = { TextButton(onClick = { asking = true }) { Text("Delete") } }) { pad ->
        LazyColumn(Modifier.fillMaxSize().padding(pad), contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            item {
                Text("${Words.serves(s.counted.size)}, ${Words.angle(s.setup.angle).lowercase()}", style = MaterialTheme.typography.titleLarge)
                Text("Tap one to see its four moments.", style = MaterialTheme.typography.bodyMedium)
            }
            topic?.let { t -> item { WorkingOnCard(s, earlier, t, changes) { picking = true } } }
            if (s.warnings.isNotEmpty()) item {
                Card(colors = CardDefaults.cardColors(MaterialTheme.colorScheme.secondaryContainer), modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text("About this video", style = MaterialTheme.typography.titleSmall)
                        for (w in s.warnings) Text(w, style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }
            item {
                LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    items(s.serves, key = { it.number }) { v ->
                        Column(Modifier.clickable { onServe(v.number, "contact") }) {
                            v.frames["contact"]?.let { StillImage(store.still(s.id, v.number, it), Modifier.height(170.dp).alpha(if (v.number in s.out) 0.35f else 1f)) }
                            Text("Serve ${position(s, v)}", fontWeight = FontWeight.Medium)
                            Text(if (v.number in s.out) "Not counted" else Words.clock(v.timeS), style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
            if (before != null && s.counted.isNotEmpty()) item {
                OutlinedButton(onClick = onCompare, Modifier.fillMaxWidth()) { Text("See it beside an earlier session") }
            }
            item { PracticeCard(s, before, topic, onServe) { picking = true } }
            item {
                Text("Your usual serve", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(top = 8.dp))
                Text(
                    if (s.metrics.isEmpty()) "A usual serve needs at least ${Metrics.MIN_SERVES}. Each serve's own numbers are inside it."
                    else "The middle of your serves, and how much they vary. A small ± is a habit; a large one is something you do differently each time.",
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
            before?.let { b ->
                if (changes.isNotEmpty()) item {
                    Text("Compared with ${Words.date(b.recordedAt)}, the last one filmed ${Words.angle(b.setup.angle).lowercase()}. " +
                        "Only fair if the phone stood in the same place, at the same height. A move smaller than the margin of error counts as the same.",
                        style = MaterialTheme.typography.bodyMedium)
                } else if (s.metrics.isNotEmpty()) item {
                    Text("Not compared with ${Words.date(b.recordedAt)}: that takes ${History.MIN_SERVES} serves in each.",
                        style = MaterialTheme.typography.bodyMedium)
                }
            }
            items(s.metrics, key = { it.id }) { UsualRow(it, changes[it.id]) }
            if (s.rejected.isNotEmpty()) item { NotCounted(s) }
        }
    }
    if (asking) AlertDialog(
        onDismissRequest = { asking = false },
        title = { Text("Delete this session?") },
        text = { Text("Its pictures and numbers go. The video itself stays in your gallery.") },
        confirmButton = { TextButton(onClick = { asking = false; onDelete() }) { Text("Delete") } },
        dismissButton = { TextButton(onClick = { asking = false }) { Text("Keep") } },
    )
    if (picking) AlertDialog(
        onDismissRequest = { picking = false },
        title = { Text("What are you working on?") },
        text = {
            fun pick(t: Trend.Topic?) { topic = t; prefs.edit().putString(TOPIC, t?.name).apply(); picking = false }
            Column(Modifier.verticalScroll(rememberScrollState())) {
                for (t in Trend.Topic.entries) Choice(Words.topic(t), Words.about(t), topic == t) { pick(t) }
                Choice("Let the app choose", "Whatever is furthest off its target in each session.", topic == null) { pick(null) }
            }
        },
        confirmButton = { TextButton(onClick = { picking = false }) { Text("Close") } },
    )
}

private const val TOPIC = "working_on"

private fun topic(prefs: SharedPreferences) = Trend.Topic.entries.firstOrNull { it.name == prefs.getString(TOPIC, null) }

/** What the player said they are working on, or null. */
internal fun topic(context: Context): Trend.Topic? = topic(prefs(context))

/** What the player is working on, at the top of every session until they change it. [earlier] is null while it is being read. */
@Composable
private fun WorkingOnCard(s: Session, earlier: List<Session>?, topic: Trend.Topic, changes: Map<String, History.Change>, onPick: () -> Unit) {
    val id = topic.id(s.setup.angle)
    val r = remember(s, earlier, topic) { earlier?.let { e -> Trend.of(topic, (e + s).map { x -> x.key to x.metrics.map { it.toRow() } }, s.key) } }
    val here = r?.points?.lastOrNull()?.takeIf { it.key.id == s.id }
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Working on: ${Words.topic(topic).lowercase()}", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                TextButton(onClick = onPick) { Text("Change") }
            }
            if (id == null) Text(Words.NOT_FROM_BEHIND)
            if (id == null || r == null) return@Column
            if (here == null) Text(Words.noNumber(topic))
            else {
                Row(verticalAlignment = Alignment.Bottom) {
                    Text(Words.name(id), Modifier.weight(1f))
                    Text(Words.value(id, here.row.median), style = MaterialTheme.typography.titleLarge)
                    Text("  " + Words.spread(id, here.row.iqr), style = MaterialTheme.typography.bodyMedium)
                }
                Text(Words.trend(id, r), fontWeight = FontWeight.SemiBold)
            }
            if (r.points.size > 1) {
                TrendChart(id, r, s.id)
                changes[id]?.let { Text(Words.lastTime(it) + ".", style = MaterialTheme.typography.bodyMedium) }
                Text("Only fair if the phone stood in the same place, at the same height, each time.", style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}

/** One dot a session, evenly spaced. This session's is told apart by being full and larger, not by its colour. */
@Composable
private fun TrendChart(id: String, r: Trend.Result, now: String) {
    val ink = MaterialTheme.colorScheme.onSurface
    val faint = MaterialTheme.colorScheme.onSurfaceVariant
    val (top, bottom) = Words.ends(id)
    val said = Words.chart(id, r)
    Column(Modifier.clearAndSetSemantics { contentDescription = said }) {
        Text(top, style = MaterialTheme.typography.bodySmall, color = faint)
        Canvas(Modifier.fillMaxWidth().height(110.dp).padding(horizontal = 8.dp, vertical = 4.dp)) {
            val rows = r.points.map { it.row }
            val low = rows.minOf { it.median - it.margin }
            val high = rows.maxOf { it.median + it.margin }
            fun at(i: Int, v: Double) = Offset(size.width * i / rows.lastIndex, size.height * (if (high > low) (high - v) / (high - low) else 0.5).toFloat())
            r.points.forEachIndexed { i, p ->
                val dot = at(i, p.row.median)
                val radius = (if (p.key.id == now) 6 else 4).dp.toPx()
                val m = p.row.margin
                // In two halves that stop at the dot, so that a hollow one stays hollow.
                for ((end, side) in listOf(at(i, p.row.median + m) to -1, at(i, p.row.median - m) to 1)) {
                    if (abs(end.y - dot.y) > radius) drawLine(faint, dot + Offset(0f, side * radius), end, 1.dp.toPx())
                }
                if (p.key.id == now) drawCircle(ink, radius, dot) else drawCircle(ink, radius, dot, style = Stroke(2.dp.toPx()))
            }
        }
        Text(bottom, style = MaterialTheme.typography.bodySmall, color = faint)
        Row(Modifier.padding(top = 4.dp)) {
            for ((p, side) in listOf(r.points.first() to TextAlign.Start, r.points.last() to TextAlign.End)) {
                Text("${Words.day(p.key.recordedAt)}\n${Words.value(id, p.row.median)}", Modifier.weight(1f), textAlign = side,
                    style = MaterialTheme.typography.bodySmall)
            }
        }
        Text((if (r.points.last().key.id == now) "The full dot is this session. " else "") + "The line through a dot is its margin of error.",
            style = MaterialTheme.typography.bodySmall, color = faint)
    }
}

/** One thing to work on, because two are none: the rest is a line. */
@Composable
private fun PracticeCard(s: Session, before: Session?, topic: Trend.Topic?, onServe: (Int, String) -> Unit, onPick: () -> Unit) {
    val r = remember(s, before) {
        Practice.report(s.metrics.map { it.toRow() }, before?.comparable(s), s.setup.angle, s.fps, before?.fps ?: s.fps)
    }
    val first = r.practise.firstOrNull()
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            // With something of the player's own above, this is only what else shows.
            Text(if (topic == null) "What to practise" else "What the app would pick", style = MaterialTheme.typography.titleMedium)
            if (first == null) Text(Words.nothingToPractise(s.counted.size, r))
            else {
                val d = Words.drill(first)
                Text(d.title, style = MaterialTheme.typography.titleLarge)
                Text(d.why)
                Words.since(first.since)?.let { Text(it, fontWeight = FontWeight.SemiBold) }
                Text(d.how)
                Practice.typical(s.counted.map { it.values }, first.id)?.let { i ->
                    TextButton(onClick = { onServe(s.counted[i].number, first.moment) }, contentPadding = PaddingValues(0.dp)) { Text("See it on a usual serve") }
                }
                if (r.practise.size > 1) Text("After that: " + r.practise.drop(1).joinToString(", ") { Words.drill(it).title.replaceFirstChar(Char::lowercase) } + ".",
                    style = MaterialTheme.typography.bodyMedium)
            }
            // The first one already says how it moved.
            for ((ids, word) in listOf(r.better to "Better since last time", r.worse to "Slipped since last time")) {
                val rest = ids.filter { it != first?.id }
                if (rest.isNotEmpty()) Text("$word: ${rest.joinToString(", ") { Words.name(it).replaceFirstChar(Char::lowercase) }}.", style = MaterialTheme.typography.bodyMedium)
            }
            if (r.unjudged.isNotEmpty()) Text("Not judged at ${s.fps.roundToInt()} frames a second: " +
                r.unjudged.joinToString(", ") { Words.name(it).replaceFirstChar(Char::lowercase) } + ".", style = MaterialTheme.typography.bodySmall)
            if (topic == null) TextButton(onClick = onPick, contentPadding = PaddingValues(0.dp)) { Text("Working on something else? Pick it") }
        }
    }
}

private fun position(s: Session, v: Serve) = s.serves.indexOf(v) + 1

@Composable
private fun UsualRow(r: MetricRow, change: History.Change?) = Column {
    Row(verticalAlignment = Alignment.Bottom) {
        Text(Words.name(r.id), Modifier.weight(1f))
        Text(Words.value(r.id, r.median), fontWeight = FontWeight.SemiBold)
        Text("  " + Words.spread(r.id, r.iqr), style = MaterialTheme.typography.bodyMedium)
    }
    Text(Words.hint(r.id), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    if (change != null) Text(
        if (change.clear) "Was ${Words.value(r.id, change.before)}" else Words.lastTime(change),
        style = MaterialTheme.typography.bodySmall,
        fontWeight = if (change.clear) FontWeight.SemiBold else FontWeight.Normal,
        color = if (change.clear) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
    )
    HorizontalDivider(Modifier.padding(top = 8.dp))
}

@Composable
private fun NotCounted(s: Session) {
    var open by rememberSaveable { mutableStateOf(false) }
    Column {
        TextButton(onClick = { open = !open }, contentPadding = PaddingValues(0.dp)) {
            Text("${s.rejected.size} other sound${if (s.rejected.size == 1) "" else "s"} not counted as serves" + if (open) "" else ": see why")
        }
        if (open) for ((t, why) in s.rejected) Text("${Words.clock(t)}: ${Words.rejection(why)}", style = MaterialTheme.typography.bodySmall)
    }
}

@Composable
fun ServeScreen(store: SessionStore, s: Session, number: Int, first: String, onServe: (Int) -> Unit, onOut: (Set<Int>) -> Unit, onBack: () -> Unit) {
    val v = s.serves.firstOrNull { it.number == number } ?: return onBack()
    val at = s.serves.indexOf(v)
    val moments = Words.checkpoints(s.setup.angle).filter { it in v.frames }
    // The moment is kept from serve to serve, so stepping through them compares like with like.
    var moment by rememberSaveable { mutableStateOf(first) }
    var frame by rememberSaveable(number, moment) { mutableStateOf(v.frames[moment] ?: v.strip.first()) }
    var lines by rememberSaveable { mutableStateOf(true) }
    val here = moments.firstOrNull { v.frames[it] == frame }
    // Half the screen, so the first numbers show under the picture they belong to.
    val tallest = (LocalConfiguration.current.screenHeightDp / 2).dp

    Page("Serve ${at + 1} of ${s.serves.size}", onBack, actions = {
        TextButton(enabled = at > 0, onClick = { onServe(s.serves[at - 1].number) }) { Text("Previous") }
        TextButton(enabled = at < s.serves.lastIndex, onClick = { onServe(s.serves[at + 1].number) }) { Text("Next") }
    }) { pad ->
        // The moments stay put while the rest scrolls: the numbers of one are read, then the next is tapped.
        Column(Modifier.padding(pad)) {
        Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for (m in moments) FilterChip(selected = here == m, onClick = { moment = m; frame = v.frames.getValue(m) },
                label = { Text(Words.CHECKPOINT.getValue(m)) })
        }
        Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            val overlay = remember(v, frame) { v.points[frame]?.let { Overlay(it, v.cropW, v.cropH, s.setup.rightHanded) } }
            val target = if (lines && here != null) overlay?.target(here) else null
            Box(Modifier.align(Alignment.CenterHorizontally)) {
                StillImage(store.still(s.id, v.number, frame), Modifier.heightIn(max = tallest).aspectRatio(v.cropW.toFloat() / v.cropH, matchHeightConstraintsFirst = true)) {
                    if (lines && overlay != null) {
                        draw(overlay.skeleton(), v.cropW)
                        if (here != null) draw(overlay.measure(here), v.cropW)
                        target?.let { draw(it.marks, v.cropW) }
                    }
                }
            }
            val i = v.strip.indexOf(frame).coerceAtLeast(0)
            Slider(value = i.toFloat(), onValueChange = { frame = v.strip[it.roundToInt().coerceIn(v.strip.indices)] },
                valueRange = 0f..maxOf(1, v.strip.lastIndex).toFloat())
            Row(verticalAlignment = Alignment.CenterVertically) {
                val fromContact = (frame - v.frames.getValue("contact")) / s.fps
                Text(Words.fromContact(fromContact, s.fps), Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                FilterChip(selected = lines, onClick = { lines = !lines }, label = { Text("Lines") })
            }
            target?.let {
                Card(colors = CardDefaults.cardColors(MaterialTheme.colorScheme.secondaryContainer), modifier = Modifier.fillMaxWidth()) {
                    Text("The arrow points to the target: ${it.text.replaceFirstChar(Char::lowercase)}.", Modifier.padding(12.dp))
                }
            }
            if (here != null) Values(s, v, here)
            val isOut = v.number in s.out
            if (isOut) Text("This one is not counted in your usual serve.", style = MaterialTheme.typography.bodyMedium)
            TextButton(onClick = { onOut(if (isOut) s.out - v.number else s.out + v.number) }) {
                Text(if (isOut) "Count this serve" else "Don't count this one")
            }
            Spacer(Modifier.height(24.dp))
        }
        }
    }
}

/** This serve's numbers for the moment on show, beside the session's usual ones. */
@Composable
private fun Values(s: Session, v: Serve, moment: String) {
    val angle = s.setup.angle
    val ids = Words.VALUES.getValue(moment).filter { id -> id in v.values && Metrics.LABELS.first { it.id == id }.angles.contains(angle) }
    if (ids.isEmpty()) return
    val usual = s.metrics.associateBy { it.id }
    // Two lines rather than three columns: on a narrow phone the columns left the names one word wide.
    for (id in ids) Column(Modifier.padding(top = 4.dp)) {
        Row {
            Text(Words.name(id), Modifier.weight(1f))
            Text(Words.value(id, v.values.getValue(id)), fontWeight = FontWeight.SemiBold)
            s.margins[id]?.takeIf { it > 0 }?.let { Text("  " + Words.margin(id, it), style = MaterialTheme.typography.bodyMedium) }
        }
        Row {
            Text(Words.hint(id), Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            usual[id]?.let { Text("usually ${Words.value(id, it.median)}", style = MaterialTheme.typography.bodySmall) }
        }
    }
    if (ids.any { (s.margins[it] ?: 0.0) > 0 }) Text("± is how far the same pictures can read another time.",
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

/** A saved picture, with whatever [marks] draws on it in the picture's own pixels. */
@Composable
fun StillImage(file: File, modifier: Modifier = Modifier, marks: (DrawScope.() -> Unit)? = null) {
    val bitmap by produceState<ImageBitmap?>(null, file) {
        value = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(file.path)?.asImageBitmap() }
    }
    val shape = RoundedCornerShape(8.dp)
    val b = bitmap
    if (b == null) Box(modifier.aspectRatio(0.75f, matchHeightConstraintsFirst = true).clip(shape).background(Color.Gray.copy(alpha = 0.2f)))
    else Box(modifier.aspectRatio(b.width.toFloat() / b.height, matchHeightConstraintsFirst = true).clip(shape)) {
        Image(b, contentDescription = null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
        if (marks != null) Canvas(Modifier.fillMaxSize()) { marks() }
    }
}

internal fun DrawScope.draw(marks: List<Mark>, cropW: Int) {
    val k = size.width / cropW
    val stroke = 2.dp.toPx()
    for (m in marks) when (m) {
        is Mark.Ring -> drawCircle(m.ink.colour(), m.r * k, Offset(m.x * k, m.y * k),
            style = if (m.filled) androidx.compose.ui.graphics.drawscope.Fill else Stroke(stroke))
        is Mark.Line -> {
            val a = Offset(m.x1 * k, m.y1 * k)
            val b = Offset(m.x2 * k, m.y2 * k)
            drawLine(m.ink.colour(), a, b, stroke, StrokeCap.Round)
            if (m.arrow) {
                val back = atan2(a.y - b.y, a.x - b.x)
                for (turn in listOf(-0.5f, 0.5f)) drawLine(m.ink.colour(), b,
                    b + Offset(cos(back + turn), sin(back + turn)) * 8.dp.toPx(), stroke, StrokeCap.Round)
            }
        }
    }
}
