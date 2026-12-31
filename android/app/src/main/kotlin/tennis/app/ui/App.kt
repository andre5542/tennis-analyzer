package tennis.app.ui

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.withStarted
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import tennis.app.R
import tennis.app.capture.CaptureScreen
import tennis.app.pipeline.Jobs
import tennis.app.store.Session
import tennis.app.store.Setup
import tennis.engine.pose.Stature
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/** Which screen is up: a list, a session, one serve of it, or it beside an earlier one. Kept across rotation as plain strings. */
@Composable
fun App(incoming: Uri?, onPick: () -> Unit, onTaken: (started: Boolean) -> Unit) {
    val context = LocalContext.current
    val store = remember { Jobs.store(context) }
    var open by rememberSaveable { mutableStateOf<String?>(null) }
    var serve by rememberSaveable { mutableStateOf<Int?>(null) }
    var moment by rememberSaveable { mutableStateOf("contact") }
    var comparing by rememberSaveable { mutableStateOf(false) }
    var version by remember { mutableStateOf(0) }          // bumped when the list on disk changes
    // Filming: "" while the camera's place is being chosen, then the angle.
    var filming by rememberSaveable { mutableStateOf<String?>(null) }
    val job = Jobs.state

    // A finished analysis opens itself: it is what the player was waiting for. Not before the app is
    // on screen, though: this also runs with the phone in the bag, and it took down the notice that
    // says the serves are ready before anyone had seen it.
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    LaunchedEffect(job) {
        if (job is Jobs.State.Done) lifecycle.withStarted {
            version++; open = job.sessionId; serve = null; comparing = false; Jobs.dismiss(context)
        }
    }

    val session by produceState<Session?>(null, open, version) {
        value = open?.let { id -> withContext(Dispatchers.IO) { store.load(id) } }
    }
    val current = session?.takeIf { it.id == open }

    when {
        incoming != null -> {
            BackHandler { onTaken(false) }
            SetupScreen(incoming, behind = job is Jobs.State.Running, onCancel = { onTaken(false) }) { request ->
                Jobs.start(context, request)
                open = null
                onTaken(true)
            }
        }
        filming == "" -> {
            BackHandler { filming = null }
            SetupScreen(null, behind = false, onCancel = { filming = null }) { filming = it.setup.angle }
        }
        filming != null -> CaptureScreen(remembered(context, filming!!), onBack = { filming = "" }) { uri, startedAt ->
            Jobs.start(context, Jobs.Request(uri, context.getString(R.string.filmed_here), startedAt, stamp(startedAt),
                remembered(context, filming!!)))
            filming = null
            open = null
            onTaken(true)
        }
        current != null && serve != null -> {
            BackHandler { serve = null }
            ServeScreen(store, current, serve!!, moment, onServe = { serve = it },
                onOut = { store.setOut(current, it); version++ }, onBack = { serve = null })
        }
        current != null && comparing -> {
            BackHandler { comparing = false }
            CompareScreen(store, current, onBack = { comparing = false })
        }
        current != null -> {
            BackHandler { open = null }
            SessionScreen(store, current, onServe = { n, at -> serve = n; moment = at }, onCompare = { comparing = true }, onBack = { open = null }, onDelete = {
                store.delete(current.id)
                open = null
                version++
            })
        }
        else -> HomeScreen(version, job, onPick, onFilm = { filming = "" }, onOpen = { open = it; serve = null })
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Page(title: String, onBack: (() -> Unit)? = null, actions: @Composable () -> Unit = {},
         content: @Composable (PaddingValues) -> Unit) = Scaffold(
    topBar = {
        TopAppBar(
            // Shrinks before it is cut: "Serve 1 of" was all a narrow phone showed beside two buttons.
            title = { Text(title, maxLines = 1, autoSize = TextAutoSize.StepBased(minFontSize = 14.sp, maxFontSize = 22.sp)) },
            navigationIcon = { if (onBack != null) TextButton(onClick = onBack) { Text("Back") } },
            actions = { actions() },
        )
    },
    content = content,
)

@Composable
private fun HomeScreen(version: Int, job: Jobs.State, onPick: () -> Unit, onFilm: () -> Unit, onOpen: (String) -> Unit) {
    val context = LocalContext.current
    val store = Jobs.store(context)
    val sessions by produceState<List<Session>?>(null, version, Jobs.finished) { value = withContext(Dispatchers.IO) { store.list() } }
    Page("Tennis Analysis") { pad ->
        LazyColumn(
            Modifier.fillMaxSize().padding(pad), contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (job is Jobs.State.Running) item { RunningCard(job) }
            items(Jobs.waiting) { WaitingCard(it) }
            items(Jobs.failed) { f -> FailedCard(f) { Jobs.failed.remove(f) } }
            if (job is Jobs.State.Failed) item { FailedCard(job) { Jobs.dismiss(context) } }
            item {
                Button(onClick = onFilm, Modifier.fillMaxWidth()) { Text("Film a session") }
                OutlinedButton(onClick = onPick, Modifier.fillMaxWidth()) { Text("Analyse a video") }
            }
            val list = sessions
            if (list != null && list.isEmpty() && job !is Jobs.State.Running) item { HowToFilm() }
            items(list.orEmpty(), key = { it.id }) { SessionCard(it) { onOpen(it.id) } }
        }
    }
}

@Composable
private fun HowToFilm() = Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
    Text("Before you film", style = MaterialTheme.typography.titleMedium)
    for (line in listOf(
        "Stand the phone upright and still at chest height, on the same marked spot each time. A different height gives different numbers.",
        "Film from the side, level with the baseline, or from straight behind where you stand.",
        "Put your feet just above the bottom edge. The space over your head is for the toss, and it needs about your own height again.",
        "Keep the sound on: the ball strike is how each serve is found. Use 60 frames a second if you can.",
        "Serve a whole basket in one video. Everything stays on this phone.",
    )) Row { Text("•  "); Text(line) }
}

@Composable
private fun RunningCard(job: Jobs.State.Running) = Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(job.title, style = MaterialTheme.typography.titleMedium, maxLines = 1)
        Text(job.stage.label)
        LinearProgressIndicator(progress = { job.progress }, Modifier.fillMaxWidth())
        if (job.resumed) Text("The phone stopped this one. It has picked up where it was.", style = MaterialTheme.typography.bodySmall)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("You can leave the app; it keeps going.", Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
            TextButton(onClick = Jobs::cancel) { Text("Stop") }
        }
    }
}

@Composable
private fun WaitingCard(r: Jobs.Request) = Card(Modifier.fillMaxWidth()) {
    val context = LocalContext.current
    Row(Modifier.padding(start = 16.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("Next: ${r.title}, ${Words.angle(r.setup.angle).lowercase()}", Modifier.weight(1f), maxLines = 2)
        TextButton(onClick = { Jobs.drop(context, r) }) { Text("Remove") }
    }
}

@Composable
private fun FailedCard(job: Jobs.State.Failed, onOk: () -> Unit) = Card(
    Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(MaterialTheme.colorScheme.errorContainer),
) {
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(job.title, style = MaterialTheme.typography.titleMedium, maxLines = 1)
        Text(job.message)
        for ((t, why) in job.rejected.take(6)) Text("${Words.clock(t)}: ${Words.rejection(why)}", style = MaterialTheme.typography.bodySmall)
        TextButton(onClick = onOk) { Text("OK") }
    }
}

@Composable
private fun SessionCard(s: Session, onClick: () -> Unit) = Card(Modifier.fillMaxWidth().clickable(onClick = onClick)) {
    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        s.serves.firstOrNull()?.let { v ->
            v.frames["contact"]?.let { StillImage(Jobs.store(LocalContext.current).still(s.id, v.number, it), Modifier.height(88.dp)) }
        }
        Column {
            Text(Words.date(s.recordedAt), style = MaterialTheme.typography.titleMedium)
            Text("${Words.serves(s.counted.size)}, ${Words.angle(s.setup.angle).lowercase()}")
        }
    }
}

private const val RIGHT_HANDED = "right_handed"
private const val HEIGHT = "height"

/** What the last setup screen was told, for a session filmed at [angle]. */
private fun remembered(context: Context, angle: String) = prefs(context).let {
    Setup(angle, it.getBoolean(RIGHT_HANDED, true), Stature.parse(it.getString(HEIGHT, "")!!))
}

internal fun prefs(context: Context) = context.getSharedPreferences("setup", Context.MODE_PRIVATE)

/** The day and time in a session's folder name, on this phone's clock. */
private fun stamp(at: Long) = SimpleDateFormat("yyyyMMdd_HHmm", Locale.ROOT).format(Date(at))

/** What the file says about itself, for the title and the session's date. */
private class About(val name: String, val recordedAt: Long)

private fun about(context: Context, uri: Uri): About {
    val name = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null }
    }.getOrNull() ?: uri.lastPathSegment ?: "Video"
    // Phones stamp the moment recording STOPPED, in UTC; the desktop's ingest.py takes the length off too.
    val at = runCatching {
        MediaMetadataRetriever().use { m ->
            m.setDataSource(context, uri)
            val date = m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DATE)!!
            val ms = m.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0
            val f = SimpleDateFormat("yyyyMMdd'T'HHmmss", Locale.ROOT).apply { timeZone = TimeZone.getTimeZone("UTC") }
            (f.parse(date.take(15))!!.time - ms).takeIf { it > YEAR_2000 }
        }
    }.getOrNull() ?: System.currentTimeMillis()
    return About(name, at)
}

/** Files made by editors carry a date of 1904 or 1970, which is no date. */
private const val YEAR_2000 = 946_684_800_000L

@Composable
private fun SetupScreen(uri: Uri?, behind: Boolean, onCancel: () -> Unit, onStart: (Jobs.Request) -> Unit) {
    val context = LocalContext.current
    val prefs = remember { prefs(context) }
    val info by produceState<About?>(null, uri) { value = uri?.let { withContext(Dispatchers.IO) { about(context, it) } } }
    // The hand rarely changes, so it is remembered. The angle is asked every time: a wrong one
    // makes every number wrong without looking it.
    var right by rememberSaveable { mutableStateOf(prefs.getBoolean(RIGHT_HANDED, true)) }
    var height by rememberSaveable { mutableStateOf(prefs.getString(HEIGHT, "")!!) }
    var angle by rememberSaveable { mutableStateOf<String?>(null) }
    Page("New session", onBack = onCancel) { pad ->
        Column(Modifier.padding(pad).padding(16.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            info?.let {
                Text(it.name, style = MaterialTheme.typography.titleMedium, maxLines = 1)
                Text(Words.date(it.recordedAt), style = MaterialTheme.typography.bodyMedium)
            }
            Spacer(Modifier.height(8.dp))
            Text(if (uri == null) "Where will the phone stand?" else "Where was the camera?", style = MaterialTheme.typography.titleMedium)
            Choice("From the side", "Level with the baseline. Shows the arm, the knees and the lean.", angle == "side") { angle = "side" }
            Choice("From behind", "Behind the server. Shows left and right, not the lean.", angle == "rear") { angle = "rear" }
            Spacer(Modifier.height(8.dp))
            Text("Which hand holds the racket?", style = MaterialTheme.typography.titleMedium)
            Choice("Right", null, right) { right = true }
            Choice("Left", null, !right) { right = false }
            Spacer(Modifier.height(8.dp))
            Text("How tall is the player?", style = MaterialTheme.typography.titleMedium)
            val wrong = height.isNotBlank() && Stature.parse(height) == null
            OutlinedTextField(height, { height = it }, Modifier.fillMaxWidth(), singleLine = true, isError = wrong,
                label = { Text("Height in cm, if you like") },
                supportingText = { Text(if (wrong) "Between 100 and 230 cm, or leave it empty." else "It checks the size of a metre taken from your toss. It stays on this phone.") },
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal))
            val a = angle
            val i = info
            Button(enabled = a != null && !wrong && (i != null || uri == null), modifier = Modifier.fillMaxWidth(), onClick = {
                prefs.edit().putBoolean(RIGHT_HANDED, right).putString(HEIGHT, height.trim()).apply()
                onStart(Jobs.Request(uri ?: Uri.EMPTY, i?.name.orEmpty(), i?.recordedAt ?: 0, stamp(i?.recordedAt ?: 0), Setup(a!!, right, Stature.parse(height))))
            }) { Text(if (uri == null) "Open the camera" else "Find my serves") }
            if (behind) Text("It starts when the video before it is done.", style = MaterialTheme.typography.bodySmall)
            if (a == null) Text("Choose where the camera ${if (uri == null) "stands" else "was"} first.", style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
internal fun Choice(label: String, detail: String?, selected: Boolean, onClick: () -> Unit) = Row(
    Modifier.fillMaxWidth().selectable(selected, role = Role.RadioButton, onClick = onClick).padding(vertical = 6.dp),
    verticalAlignment = Alignment.CenterVertically,
) {
    RadioButton(selected, onClick = null)
    Column(Modifier.padding(start = 12.dp)) {
        Text(label, fontWeight = FontWeight.Medium)
        if (detail != null) Text(detail, style = MaterialTheme.typography.bodySmall)
    }
}
