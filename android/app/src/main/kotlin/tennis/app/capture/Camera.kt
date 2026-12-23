package tennis.app.capture

import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.util.Range
import android.util.Size
import androidx.annotation.VisibleForTesting
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import tennis.app.ml.PoseRunner
import tennis.app.ui.Words
import tennis.engine.capture.Framing
import tennis.engine.capture.FramingWatch
import tennis.engine.capture.Level
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors

/**
 * The phone as the camera of a session, in two halves that never overlap: watch the framing, then
 * film.
 */
class Camera(private val context: Context, private val owner: LifecycleOwner, private val angle: String,
             private val preview: Preview) : SensorEventListener, AutoCloseable {
    enum class Phase { FRAMING, FILMING, SAVING, SAVED, FAILED }

    var phase by mutableStateOf(Phase.FRAMING); private set
    /** The player asked to film: it starts by itself once the picture is right. */
    var armed by mutableStateOf(false); private set
    var view by mutableStateOf(Framing.View(Framing.Advice.NOBODY)); private set
    /** What to do about the framing; null until the first picture has been looked at. */
    var advice by mutableStateOf<Framing.Advice?>(null); private set
    /** The framing cannot be checked on this phone. */
    var blind by mutableStateOf(false); private set
    var seconds by mutableStateOf(0); private set
    var video: Uri? = null; private set
    var startedAt = 0L; private set

    private val main = ContextCompat.getMainExecutor(context)
    private val worker = Executors.newSingleThreadExecutor()
    private val sensors = context.getSystemService(SensorManager::class.java)
    private val level = Level()
    private val watch = FramingWatch()
    private val voice = Voice(context)
    private var spoken: Framing.Advice? = null
    private var spokenAt = 0L
    private var starting = false
    private var provider: ProcessCameraProvider? = null
    private var recording: Recording? = null
    private var closed = false

    // Only touched on [worker].
    private var eye: FramingEye? = null
    private var lookedAt = 0L

    init {
        sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_UI) }
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (closed) return@addListener
            guarded { provider = future.get(); bindFraming() }
        }, main)
    }

    private fun guarded(work: () -> Unit) {
        try { work() } catch (e: Exception) {
            Log.e(TAG, "camera failed", e)
            phase = Phase.FAILED
        }
    }

    private fun bindFraming() {
        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(WIDE)
                .setResolutionStrategy(ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()
        analysis.setAnalyzer(worker, ::watchFrame)
        provider?.run { unbindAll(); bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis) }
    }

    private fun watchFrame(image: ImageProxy) = image.use {
        val now = SystemClock.elapsedRealtime()
        if (now - lookedAt < LOOK_EVERY_MS) return@use
        lookedAt = now
        val seen = try {
            val e = eye ?: FramingEye(PoseRunner(context), angle, FILMED_HEIGHT).also { eye = it }
            pretend ?: e.look(upright(image), now)
        } catch (x: Exception) {
            // Without the model there is still a camera: the player can film anyway.
            Log.e(TAG, "framing check failed", x)
            main.execute { blind = true }
            return@use
        }
        main.execute {
            if (phase != Phase.FRAMING) return@execute
            view = seen
            watch.add(seen.advice, level, now)
            if (advice == null) Log.i(TAG, "first look: ${seen.advice}")
            advice = watch.advice
            if (armed) guide(now)
        }
    }

    /** Talks an armed player into place, then films. Silent before that: whoever is beside the phone can read. */
    private fun guide(now: Long) {
        if (starting) return
        if (watch.ready) {
            starting = true
            voice.sayThen("That's right. Serve when you're ready.") { film() }
            return
        }
        val a = watch.advice
        if (a != Framing.Advice.GOOD && (a != spoken || now - spokenAt > SAY_AGAIN_MS)) {
            spoken = a
            spokenAt = now
            voice.say(Words.advice(a))
        }
    }

    private fun upright(image: ImageProxy): Bitmap {
        val b = image.toBitmap()
        val turn = image.imageInfo.rotationDegrees
        return if (turn == 0) b else Bitmap.createBitmap(b, 0, 0, b.width, b.height, Matrix().apply { postRotate(turn.toFloat()) }, true)
    }

    fun arm(on: Boolean) {
        armed = on
        starting = false
        spoken = null
        if (!on) voice.hush()
    }

    @SuppressLint("MissingPermission")          // the screen asks for both before it makes a Camera
    fun film() {
        val p = provider ?: return
        if (phase != Phase.FRAMING) return
        armed = false
        voice.hush()
        phase = Phase.FILMING
        guarded {
            val recorder = Recorder.Builder().setQualitySelector(QualitySelector.fromOrderedList(
                listOf(Quality.FHD, Quality.HD), FallbackStrategy.lowerQualityOrHigherThan(Quality.HD))).build()
            val capture = VideoCapture.Builder(recorder)
            // Asked for only where the camera lists it. The swing is over in half a second, and 30
            // frames a second halves what is seen of it.
            val rates = p.getCameraInfo(CameraSelector.DEFAULT_BACK_CAMERA).supportedFrameRateRanges
            if (Range(60, 60) in rates) capture.setTargetFrameRate(Range(60, 60))
            val video = capture.build()
            p.unbindAll()
            p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, video)
            startedAt = System.currentTimeMillis()
            Log.i(TAG, "filming, 60 fps ${if (Range(60, 60) in rates) "asked for" else "not offered: $rates"}")
            recording = recorder.prepareRecording(context, output(startedAt)).withAudioEnabled().start(main, ::heard)
        }
    }

    /** In the gallery like any other video, named by its start in UTC, which is how the desktop's ingest.py reads a phone's file. */
    private fun output(at: Long): MediaStoreOutputOptions {
        val name = SimpleDateFormat("'Serves_'yyyyMMdd_HHmmss", Locale.ROOT).apply { timeZone = TimeZone.getTimeZone("UTC") }.format(Date(at))
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "$name.mp4")
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= 29) put(MediaStore.MediaColumns.RELATIVE_PATH, "Movies/Tennis")
        }
        return MediaStoreOutputOptions.Builder(context.contentResolver, MediaStore.Video.Media.EXTERNAL_CONTENT_URI)
            .setContentValues(values).build()
    }

    private fun heard(event: VideoRecordEvent) {
        when (event) {
            is VideoRecordEvent.Status -> seconds = (event.recordingStats.recordedDurationNanos / 1_000_000_000).toInt()
            is VideoRecordEvent.Finalize -> {
                recording = null
                // A full disk or a phone call ends the video early, and what was filmed is still good.
                val usable = event.error in KEPT && event.outputResults.outputUri != Uri.EMPTY
                if (event.hasError()) Log.w(TAG, "recording ended with error ${event.error}", event.cause)
                video = event.outputResults.outputUri.takeIf { usable }
                phase = if (usable) Phase.SAVED else Phase.FAILED
            }
            else -> {}
        }
    }

    fun stop() {
        if (phase != Phase.FILMING) return
        phase = Phase.SAVING
        recording?.stop() ?: run { phase = Phase.FAILED }
    }

    override fun onSensorChanged(e: SensorEvent) = level.add(e.values[0].toDouble(), e.values[1].toDouble(), e.values[2].toDouble())
    override fun onAccuracyChanged(s: Sensor?, accuracy: Int) {}

    override fun close() {
        closed = true
        sensors.unregisterListener(this)
        recording?.stop()
        provider?.unbindAll()
        voice.close()
        worker.execute { eye?.close() }
        worker.shutdown()
    }

    companion object {
        private const val TAG = "Camera"
        /** What the camera sees, for a test: an emulator's camera has no player to talk into place. */
        @VisibleForTesting @Volatile var pretend: Framing.View? = null
        /** Full HD held upright, which is what [film] asks for first. */
        const val FILMED_HEIGHT = 1920
        /** Several looks a second is plenty for someone walking into place, and leaves the phone cool. */
        private const val LOOK_EVERY_MS = 200L
        /** Often enough to walk back and forth by, not so often that it nags. */
        private const val SAY_AGAIN_MS = 8000L
        val WIDE: AspectRatioStrategy = AspectRatioStrategy(AspectRatio.RATIO_16_9, AspectRatioStrategy.FALLBACK_RULE_AUTO)
        private val KEPT = setOf(
            VideoRecordEvent.Finalize.ERROR_NONE, VideoRecordEvent.Finalize.ERROR_SOURCE_INACTIVE,
            VideoRecordEvent.Finalize.ERROR_INSUFFICIENT_STORAGE, VideoRecordEvent.Finalize.ERROR_FILE_SIZE_LIMIT_REACHED,
        )
    }
}
