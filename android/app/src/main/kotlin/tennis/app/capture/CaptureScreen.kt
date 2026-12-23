package tennis.app.capture

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import tennis.app.pipeline.Jobs
import tennis.app.store.Setup
import tennis.app.ui.Page
import tennis.app.ui.Words
import tennis.engine.capture.Framing
import tennis.engine.capture.Framing.Advice
import tennis.engine.pose.Landmark
import kotlin.math.hypot

/** Without the sound no serve is found, so the microphone is not a nicety. */
private val NEEDED = listOfNotNull(
    Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO,
    Manifest.permission.WRITE_EXTERNAL_STORAGE.takeIf { Build.VERSION.SDK_INT < 29 },
)

private fun allowed(context: Context) =
    NEEDED.all { ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED }

@Composable
fun CaptureScreen(setup: Setup, onBack: () -> Unit, onFilmed: (Uri, Long) -> Unit) {
    val context = LocalContext.current
    var ok by remember { mutableStateOf(allowed(context)) }
    var refused by remember { mutableStateOf(false) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        ok = allowed(context)
        refused = !ok
    }
    LaunchedEffect(Unit) { if (!ok) ask.launch(NEEDED.toTypedArray()) }
    if (ok) Filming(setup, onBack, onFilmed)
    else Page("Film a session", onBack) { pad ->
        BackHandler(onBack = onBack)
        Column(Modifier.padding(pad).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Filming needs the camera and the microphone. Each serve is found by the sound of the ball.")
            Button(onClick = {
                // After two refusals Android stops showing the question, and only its settings can change the answer.
                if (refused) context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)))
                else ask.launch(NEEDED.toTypedArray())
            }) { Text(if (refused) "Open settings" else "Allow") }
            if (refused) TextButton(onClick = { ok = allowed(context) }) { Text("I've allowed them") }
        }
    }
}

@Composable
private fun Filming(setup: Setup, onBack: () -> Unit, onFilmed: (Uri, Long) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val screen = LocalView.current
    val finder = remember { PreviewView(context) }
    val camera = remember {
        val preview = Preview.Builder()
            .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(Camera.WIDE).build()).build()
        preview.surfaceProvider = finder.surfaceProvider
        Camera(context, owner, setup.angle, preview)
    }
    DisposableEffect(Unit) {
        // Upright and awake: turning the screen would restart the camera, and a basket outlasts the screen timeout.
        val activity = context as? Activity
        val before = activity?.requestedOrientation
        activity?.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        screen.keepScreenOn = true
        Jobs.hold = true
        onDispose {
            screen.keepScreenOn = false
            Jobs.hold = false
            if (before != null) activity?.requestedOrientation = before
            camera.close()
        }
    }
    val before by produceState<FloatArray?>(null) { value = withContext(Dispatchers.IO) { Jobs.store(context).lastStance(setup) } }
    val phase = camera.phase
    // Runs only with the screen on show, which is when Android lets the analysis start.
    LaunchedEffect(phase) { if (phase == Camera.Phase.SAVED) onFilmed(camera.video!!, camera.startedAt) }
    BackHandler { if (phase == Camera.Phase.FILMING) camera.stop() else if (phase != Camera.Phase.SAVING) onBack() }

    Box(Modifier.fillMaxSize().background(Color.Black).statusBarsPadding().navigationBarsPadding()) {
        // To the top: what a tall screen has left over goes under the buttons, not the feet.
        Box(Modifier.align(Alignment.TopCenter).fillMaxWidth().aspectRatio(9f / 16f, matchHeightConstraintsFirst = false)) {
            AndroidView({ finder }, Modifier.fillMaxSize())
            if (phase == Camera.Phase.FRAMING) Canvas(Modifier.fillMaxSize()) {
                before?.let { outline(it) }
                guide(camera.view, camera.advice)
            }
        }
        Banner(camera, Modifier.align(Alignment.TopCenter))
        Controls(camera, before != null, onBack, Modifier.align(Alignment.BottomCenter))
    }
}

/** The one thing to do now, large enough to read from beside the tripod. */
@Composable
private fun Banner(camera: Camera, modifier: Modifier) {
    val good = camera.advice == Advice.GOOD
    val text = when (camera.phase) {
        Camera.Phase.FRAMING -> if (camera.blind) "This phone can't check the picture. Tap Film anyway." else camera.advice?.let(Words::advice) ?: "Opening the camera"
        Camera.Phase.FILMING -> "Filming  %d:%02d".format(camera.seconds / 60, camera.seconds % 60)
        Camera.Phase.SAVING, Camera.Phase.SAVED -> "Saving the video"
        Camera.Phase.FAILED -> "The camera stopped. Go back and try again."
    }
    val colour = when {
        camera.phase == Camera.Phase.FAILED -> Color(0xFF9B1C1C)
        camera.phase != Camera.Phase.FRAMING || good -> Color(0xFF1B5E3B)
        else -> Color(0xFF7A4B00)
    }
    Column(modifier.fillMaxWidth().background(colour.copy(alpha = 0.88f)).padding(16.dp)) {
        Text(text, color = Color.White, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
        if (camera.phase == Camera.Phase.FRAMING && camera.armed)
            Text("Filming starts by itself once you're in place. The phone tells you out loud.", color = Color.White)
    }
}

@Composable
private fun Controls(camera: Camera, outlined: Boolean, onBack: () -> Unit, modifier: Modifier) = Column(
    modifier.fillMaxWidth().background(Color.Black.copy(alpha = 0.55f)).padding(12.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
) {
    val plain = ButtonDefaults.textButtonColors(contentColor = Color.White)
    when (camera.phase) {
        Camera.Phase.FRAMING -> {
            if (outlined) Text("White outline: where you stood last time.", color = Color.White,
                textAlign = TextAlign.Center, style = MaterialTheme.typography.bodySmall)
            if (camera.armed) Button(onClick = { camera.arm(false) }, Modifier.fillMaxWidth()) { Text("Wait, not yet") }
            else Button(onClick = { camera.arm(true) }, Modifier.fillMaxWidth()) { Text("Start when I'm in place") }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                TextButton(onClick = onBack, colors = plain) { Text("Back") }
                TextButton(onClick = camera::film, colors = plain) { Text("Film anyway") }
            }
        }
        Camera.Phase.FILMING -> {
            Text("Serve your whole basket, then come back and stop.", color = Color.White, textAlign = TextAlign.Center)
            Button(onClick = camera::stop, Modifier.fillMaxWidth().padding(top = 8.dp)) { Text("Stop") }
        }
        Camera.Phase.FAILED -> TextButton(onClick = onBack, colors = plain) { Text("Back") }
        else -> {}
    }
}

/** Where the feet belong, and, once a player is seen, the height their serve will take up. */
private fun DrawScope.guide(v: Framing.View, advice: Advice?) {
    val dash = PathEffect.dashPathEffect(floatArrayOf(14.dp.toPx(), 9.dp.toPx()))
    fun line(share: Double, colour: Color, dashed: Boolean) {
        val y = (share * size.height).toFloat()
        drawLine(colour, Offset(0f, y), Offset(size.width, y), 3.dp.toPx(), pathEffect = if (dashed) dash else null)
    }
    line(Framing.FEET_TARGET, Color(0xFFFFBE28), dashed = true)
    if (!v.feet.isFinite()) return
    val colour = if (advice == Advice.GOOD) Color(0xFF8CFF78) else Color(0xFFFF6B6B)
    val top = (v.tossTop.coerceAtLeast(0.0) * size.height).toFloat()
    drawRect(colour.copy(alpha = 0.16f), Offset(0f, top), Size(size.width, (v.feet * size.height).toFloat() - top))
    line(v.feet, colour, dashed = false)
    line(v.tossTop.coerceAtLeast(0.0), colour, dashed = true)
}

private val BONES = with(Landmark) {
    listOf(L_SHOULDER to R_SHOULDER, L_HIP to R_HIP, L_SHOULDER to L_HIP, R_SHOULDER to R_HIP,
        L_HIP to L_KNEE, L_KNEE to L_ANKLE, R_HIP to R_KNEE, R_KNEE to R_ANKLE)
}

/** Where the player stood last time: head, trunk and legs, dark under white so it shows on sky and on clay. */
private fun DrawScope.outline(p: FloatArray) {
    fun at(j: Int) = Offset(p[2 * j] * size.width, p[2 * j + 1] * size.height).takeIf { it.x.isFinite() && it.y.isFinite() }
    val nose = at(Landmark.NOSE)
    val neck = at(Landmark.L_SHOULDER)?.let { l -> at(Landmark.R_SHOULDER)?.let { r -> (l + r) / 2f } }
    for ((colour, wide) in listOf(Color.Black.copy(alpha = 0.6f) to 5.dp.toPx(), Color.White to 2.5.dp.toPx())) {
        for ((a, b) in BONES) drawLine(colour, at(a) ?: continue, at(b) ?: continue, wide, StrokeCap.Round)
        if (nose != null && neck != null)
            drawCircle(colour, 0.55f * hypot(nose.x - neck.x, nose.y - neck.y), nose, style = Stroke(wide))
    }
}
