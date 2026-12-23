package tennis.app.pipeline

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import tennis.app.MainActivity
import tennis.app.R
import tennis.app.store.SessionStore
import tennis.app.store.Setup
import java.io.File
import kotlin.concurrent.thread

/** The one analysis that can be running and those behind it, as the screens see them. */
object Jobs {
    class Request(val uri: Uri, val title: String, val recordedAt: Long, val stamp: String, val setup: Setup)

    sealed interface State {
        data object Idle : State
        data class Running(val title: String, val stage: Analysis.Stage, val progress: Float) : State
        data class Done(val sessionId: String) : State
        data class Failed(val title: String, val message: String, val rejected: List<Pair<Double, String>>) : State
    }

    var state: State by mutableStateOf(State.Idle)
        internal set

    /** Videos waiting their turn, first in first out. A side view and a rear view come home together. */
    val waiting = mutableStateListOf<Request>()

    /** The ones that failed with another behind them; [state] had to move on. */
    val failed = mutableStateListOf<State.Failed>()

    /** How many have finished, for a list on show to notice a new session. */
    var finished by mutableStateOf(0)
        internal set

    /**
     * Set while the camera is open: the rear view is filmed right after the side view, with the
     * side view's analysis under way, and the camera needs the phone more.
     */
    @Volatile var hold = false

    @Volatile internal var next: Request? = null
    @Volatile internal var cancel = false

    fun store(context: Context) = SessionStore(File(context.filesDir, "sessions").apply { mkdirs() })

    fun start(context: Context, request: Request) {
        if (state is State.Running) { waiting.add(request); return }
        launch(context, request)
    }

    private fun launch(context: Context, request: Request) {
        cancel = false
        next = request
        state = State.Running(request.title, Analysis.Stage.OPEN, 0f)
        ContextCompat.startForegroundService(context, Intent(context, AnalyseService::class.java))
    }

    fun cancel() { cancel = true }

    /** The result was seen; back to nothing running, and no notice left about it. */
    fun dismiss(context: Context) {
        if (state !is State.Running) state = State.Idle
        context.getSystemService(NotificationManager::class.java).cancel(AnalyseService.NOTE_READY)
    }
}

/**
 * Keeps an analysis going with the screen off. It takes minutes on a real session, and a player
 * who has just filmed one puts the phone back in the bag.
 */
class AnalyseService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val request = Jobs.next
        val type = when {
            Build.VERSION.SDK_INT >= 35 -> ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
            Build.VERSION.SDK_INT >= 29 -> ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            else -> 0
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_analysis), NotificationManager.IMPORTANCE_LOW))
        ServiceCompat.startForeground(this, NOTE, note("Starting", 0f), type)
        if (request == null) { stopSelf(); return START_NOT_STICKY }
        Jobs.next = null
        analyse(request)
        return START_NOT_STICKY
    }

    private fun analyse(request: Jobs.Request) {
        val main = Handler(mainLooper)
        thread(name = "analysis") {
            val end = run(request)
            main.post { ended(end) }
        }
    }

    /** On the main thread, where videos are also added, so none can slip in behind the last one. */
    private fun ended(end: Jobs.State) {
        val manager = getSystemService(NotificationManager::class.java)
        Jobs.finished++
        val following = Jobs.waiting.removeFirstOrNull()
        if (following == null) ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        // Before the screens hear of it: one that is open takes the notice down again.
        tell(manager, end)
        if (following == null) {
            Jobs.state = end
            stopSelf()
        } else {
            if (end is Jobs.State.Failed) Jobs.failed.add(end)
            Jobs.cancel = false
            Jobs.state = Jobs.State.Running(following.title, Analysis.Stage.OPEN, 0f)
            analyse(following)
        }
    }

    private fun run(request: Jobs.Request): Jobs.State {
        val manager = getSystemService(NotificationManager::class.java)
        val store = Jobs.store(this)
        val id = store.newId(request.setup.angle, request.stamp)
        var shown = 0L
        return try {
            Analysis(this, store).run(request.uri, id, request.title, request.recordedAt, request.setup,
                cancelled = {
                    while (Jobs.hold && !Jobs.cancel) Thread.sleep(200)
                    Jobs.cancel
                }) { stage, p ->
                Jobs.state = Jobs.State.Running(request.title, stage, p)
                val now = System.currentTimeMillis()
                if (now - shown > 1000) { shown = now; manager.notify(NOTE, note(stage.label, p)) }
            }
            Jobs.State.Done(id)
        } catch (e: Analysis.Cancelled) {
            store.delete(id)
            Jobs.State.Idle
        } catch (e: Analysis.NothingFound) {
            store.delete(id)
            Jobs.State.Failed(request.title, e.message!!, e.rejected)
        } catch (e: Throwable) {
            // Everything a codec, a model or a full disk can throw ends here, as words.
            Log.e("AnalyseService", "analysis failed", e)
            store.delete(id)
            Jobs.State.Failed(request.title, e.message ?: "This video could not be read.", emptyList())
        }
    }

    /** The system's daily allowance for this kind of work ran out (Android 15 and later). */
    override fun onTimeout(startId: Int, fgsType: Int) { Jobs.waiting.clear(); Jobs.cancel() }

    /** The phone is likely in the bag by now, so the end is said out loud. Tapping opens the result. */
    private fun tell(manager: NotificationManager, state: Jobs.State) {
        val (title, text) = when (state) {
            is Jobs.State.Done -> getString(R.string.ready_title) to getString(R.string.ready_text)
            is Jobs.State.Failed -> getString(R.string.failed_title) to state.message
            else -> return
        }
        manager.createNotificationChannel(
            NotificationChannel(READY, getString(R.string.channel_ready), NotificationManager.IMPORTANCE_DEFAULT))
        manager.notify(NOTE_READY, Notification.Builder(this, READY).setSmallIcon(R.drawable.ic_ball)
            .setContentTitle(title).setContentText(text).setAutoCancel(true).setContentIntent(openApp()).build())
    }

    private fun openApp() =
        PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)

    private fun note(text: String, p: Float): Notification = Notification.Builder(this, CHANNEL)
        .setSmallIcon(R.drawable.ic_ball)
        .setContentTitle(getString(R.string.app_name))
        .setContentText(text)
        .setProgress(100, (p * 100).toInt(), p <= 0f)
        .setOngoing(true)
        .setContentIntent(openApp())
        .build()

    companion object {
        internal const val NOTE_READY = 2
        private const val CHANNEL = "analysis"
        private const val READY = "ready"
        private const val NOTE = 1
    }
}
