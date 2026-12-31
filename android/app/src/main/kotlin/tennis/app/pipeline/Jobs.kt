package tennis.app.pipeline

import android.app.ForegroundServiceStartNotAllowedException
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
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import kotlin.concurrent.thread

/**
 * The one analysis that can be running and those behind it, as the screens see them.
 *
 * What was asked for and is not finished is also on disk, because the phone may stop the app at any
 * moment: [carryOn] and the service's own restart take it up from there. All of this is for the
 * main thread.
 */
object Jobs {
    /** [id] is the session's folder, once it has one; [tries], how often it was started since it last got anywhere. */
    class Request(val uri: Uri, val title: String, val recordedAt: Long, val stamp: String, val setup: Setup,
                  internal var id: String? = null, internal var tries: Int = 0) {
        internal fun toJson(): JSONObject = setup.into(JSONObject().put("uri", uri.toString()).put("title", title)
            .put("recorded_at", recordedAt).put("stamp", stamp).putOpt("id", id).put("tries", tries))

        internal companion object {
            fun from(o: JSONObject) = Request(Uri.parse(o.getString("uri")), o.getString("title"), o.getLong("recorded_at"),
                o.getString("stamp"), Setup.from(o), o.optString("id").ifEmpty { null }, o.getInt("tries"))
        }
    }

    sealed interface State {
        data object Idle : State
        data class Running(val title: String, val stage: Analysis.Stage, val progress: Float, val resumed: Boolean = false) : State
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
    /** Set with [cancel] when it is the system that wants it stopped: nothing is thrown away then. */
    @Volatile internal var pause = false
    private var current: Request? = null

    fun store(context: Context) = SessionStore(File(context.filesDir, "sessions").apply { mkdirs() })

    /** Where the queue is, and the work of analyses that were stopped. */
    fun work(context: Context) = File(context.filesDir, "work")
    private fun queue(context: Context) = File(work(context), "queue.json")

    fun start(context: Context, request: Request) {
        // Anything put off goes first, or this one would be written over it.
        carryOn(context)
        if (state is State.Running) { waiting.add(request); keep(context); return }
        launch(context, request)
    }

    /** Goes on with what an earlier life of the app left unfinished, if anything. */
    fun carryOn(context: Context) {
        val request = takeUp(context) ?: return
        context.getSystemService(NotificationManager::class.java).cancel(AnalyseService.NOTE_READY)
        launch(context, request)
    }

    /** The one to go on with, those behind it waiting again; null when nothing was left or one is running. */
    internal fun takeUp(context: Context): Request? {
        if (state is State.Running) return null
        val left = left(context)
        if (left.isEmpty()) return null
        (state as? State.Failed)?.let(failed::add)
        waiting.clear()
        waiting.addAll(left.drop(1))
        return left.first().also(::begin)
    }

    private fun launch(context: Context, request: Request) {
        begin(request)
        keep(context)
        next = request
        try {
            ContextCompat.startForegroundService(context, Intent(context, AnalyseService::class.java))
        } catch (e: IllegalStateException) {
            // Not allowed just now. It is on disk, and the next time the app is opened it goes on.
            Log.w("Jobs", "cannot start", e)
            putOff()
        }
    }

    internal fun begin(request: Request) {
        cancel = false
        pause = false
        current = request
        state = State.Running(request.title, Analysis.Stage.OPEN, 0f)
    }

    /** The one running is over, for good: on to the next, which this returns. */
    internal fun over(context: Context): Request? {
        current = waiting.removeFirstOrNull()
        keep(context)
        return current
    }

    /** Stopped, but not over: what is on disk stays. */
    internal fun putOff() {
        next = null
        current = null
        waiting.clear()
        state = State.Idle
    }

    fun drop(context: Context, request: Request) { waiting.remove(request); keep(context) }

    internal fun keep(context: Context) {
        val file = queue(context)
        val all = listOfNotNull(current) + waiting
        if (all.isEmpty()) { file.delete(); return }
        try {
            file.parentFile!!.mkdirs()
            val part = File(file.path + ".part")
            part.writeText(JSONArray(all.map { it.toJson() }).toString())
            part.renameTo(file)
        } catch (e: IOException) {
            // A full disk: it can still be analysed, only not gone on with.
            Log.w("Jobs", "queue not saved", e)
        }
    }

    /** What is on disk, the one that was running first. One that cannot be read is no queue. */
    internal fun left(context: Context): List<Request> = runCatching {
        JSONArray(queue(context).readText()).let { a -> List(a.length()) { Request.from(a.getJSONObject(it)) } }
    }.getOrDefault(emptyList())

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
 *
 * If the system stops the app all the same, it starts this again when it can, and the analysis goes
 * on from the last piece it had finished.
 */
class AnalyseService : Service() {
    private var working = false

    override fun onBind(intent: Intent?): IBinder? = null

    /** With no [intent] it is the system, starting this again after having stopped the app. */
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val type = when {
            Build.VERSION.SDK_INT >= 35 -> ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING
            Build.VERSION.SDK_INT >= 29 -> ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            else -> 0
        }
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_analysis), NotificationManager.IMPORTANCE_LOW))
        try {
            // Not ServiceCompat's: it drops the types it does not know, media processing among them
            // (core 1.19.0), and Android 14 and later refuse a service that is left with none.
            if (Build.VERSION.SDK_INT >= 29) startForeground(NOTE, note("Starting", 0f), type)
            else startForeground(NOTE, note("Starting", 0f))
        } catch (e: IllegalStateException) {
            Log.w("AnalyseService", "not allowed to go on", e)
            if (!working) {
                if (Jobs.left(this).isNotEmpty()) {
                    // The system may refuse this to an app that is not on screen, or that has had its
                    // day's worth, and opening the app helps. Any other refusal comes back each time.
                    if (Build.VERSION.SDK_INT < 31 || e is ForegroundServiceStartNotAllowedException) paused(manager)
                    else say(manager, getString(R.string.refused_title), getString(R.string.refused_text, e.javaClass.simpleName))
                }
                Jobs.putOff()
                stopSelf()
            }
            return START_NOT_STICKY
        }
        if (working) return START_STICKY
        val request = Jobs.next ?: Jobs.takeUp(this)
        Jobs.next = null
        if (request == null) { stopSelf(); return START_NOT_STICKY }
        analyse(request)
        return START_STICKY
    }

    private fun analyse(request: Jobs.Request) {
        working = true
        val store = Jobs.store(this)
        val again = request.id != null
        val id = request.id ?: store.newId(request.setup.angle, request.stamp).also { request.id = it }
        request.tries++
        Jobs.keep(this)
        Log.i("AnalyseService", "${request.title}: try ${request.tries} since it got anywhere")
        val main = Handler(mainLooper)
        thread(name = "analysis") {
            val end = run(request, id, store, again) { main.post { if (request.tries > 0) { request.tries = 0; Jobs.keep(this) } } }
            main.post { ended(end) }
        }
    }

    /** On the main thread, where videos are also added, so none can slip in behind the last one. */
    private fun ended(end: Jobs.State?) {
        val manager = getSystemService(NotificationManager::class.java)
        working = false
        if (end == null) {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
            paused(manager)
            Jobs.putOff()
            stopSelf()
            return
        }
        Jobs.finished++
        val following = Jobs.over(this).takeUnless { Jobs.pause }
        if (following == null) ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        // Before the screens hear of it: one that is open takes the notice down again.
        tell(manager, end)
        if (following == null) {
            if (Jobs.left(this).isNotEmpty()) { Jobs.putOff(); paused(manager) }
            Jobs.state = end
            stopSelf()
        } else {
            if (end is Jobs.State.Failed) Jobs.failed.add(end)
            Jobs.begin(following)
            analyse(following)
        }
    }

    /** Null when the system stopped it, and it is to go on later. */
    private fun run(request: Jobs.Request, id: String, store: SessionStore, again: Boolean, saved: () -> Unit): Jobs.State? {
        if (again) {
            // Stopped in the moment between the last picture and the screens.
            if (store.load(id) != null) return Jobs.State.Done(id)
            store.delete(id)
            // A video that brings the app down each time must not do it every time the app is opened.
            if (request.tries > MAX_TRIES) return Jobs.State.Failed(request.title,
                "The phone stopped this analysis $MAX_TRIES times at the same place. Close other apps, then choose the video again: what was done is kept for a week.", emptyList())
            // A video that was shared here is only lent, and a stop can end the loan.
            if (runCatching { contentResolver.openAssetFileDescriptor(request.uri, "r")!!.close() }.isFailure) return Jobs.State.Failed(request.title,
                "The phone stopped this analysis, and the video can no longer be opened from here. Choose it again and it goes on from where it was.", emptyList())
        }
        // The phone can also stop only the decoder, which runs outside the app: killed for memory, or
        // taken for the camera. The app lives on, so it goes on from the last piece by itself.
        var lost = 0
        while (true) try {
            return attempt(request, id, store, lost > 0) { lost = 0; saved() }
        } catch (e: DecoderLost) {
            Log.w("AnalyseService", "decoder lost, ${++lost} in a row", e.cause)
            store.delete(id)
            if (lost == MAX_TRIES) return Jobs.State.Failed(request.title,
                "The phone's video decoder stopped $MAX_TRIES times at the same place. Close other apps, then choose the video again: what was done is kept for a week.", emptyList())
            Thread.sleep(DECODER_BACK_MS)
        }
    }

    private class DecoderLost(cause: Exception) : Exception(cause)

    private fun attempt(request: Jobs.Request, id: String, store: SessionStore, retry: Boolean, saved: () -> Unit): Jobs.State? {
        val manager = getSystemService(NotificationManager::class.java)
        var shown = 0L
        val analysis = Analysis(this, store, Jobs.work(this), saved)
        return try {
            analysis.run(request.uri, id, request.title, request.recordedAt, request.setup,
                cancelled = {
                    while (Jobs.hold && !Jobs.cancel) Thread.sleep(200)
                    Jobs.cancel
                }) { stage, p ->
                Jobs.state = Jobs.State.Running(request.title, stage, p, analysis.resumed)
                val now = System.currentTimeMillis()
                if (now - shown > 1000) { shown = now; manager.notify(NOTE, note(stage.label, p)) }
            }
            Jobs.State.Done(id)
        } catch (e: Analysis.Cancelled) {
            store.delete(id)
            if (Jobs.pause) return null
            analysis.forget()
            Jobs.State.Idle
        } catch (e: Analysis.NothingFound) {
            store.delete(id)
            analysis.forget()
            Jobs.State.Failed(request.title, e.message!!, e.rejected)
        } catch (e: IllegalStateException) {
            // What MediaCodec throws when the decoder behind it is gone, often without a word.
            throw DecoderLost(e)
        } catch (e: IOException) {
            // No decoder to be had is the same thing right after losing one; at first, it is this video.
            if (retry) throw DecoderLost(e)
            unreadable(request, id, store, e)
        } catch (e: Throwable) {
            // Everything else a model or a full disk can throw ends here, as words.
            unreadable(request, id, store, e)
        }
    }

    private fun unreadable(request: Jobs.Request, id: String, store: SessionStore, e: Throwable): Jobs.State {
        Log.e("AnalyseService", "analysis failed", e)
        store.delete(id)
        return Jobs.State.Failed(request.title, e.message?.ifBlank { null } ?: "This video could not be read.", emptyList())
    }

    /** The system's daily allowance for this kind of work ran out (Android 15 and later). Opening the app gives a new one. */
    override fun onTimeout(startId: Int, fgsType: Int) { Jobs.pause = true; Jobs.cancel() }

    private fun paused(manager: NotificationManager) = say(manager, getString(R.string.paused_title), getString(R.string.paused_text))

    /** The phone is likely in the bag by now, so the end is said out loud. Tapping opens the result. */
    private fun tell(manager: NotificationManager, state: Jobs.State) {
        val (title, text) = when (state) {
            is Jobs.State.Done -> getString(R.string.ready_title) to getString(R.string.ready_text)
            is Jobs.State.Failed -> getString(R.string.failed_title) to state.message
            else -> return
        }
        say(manager, title, text)
    }

    private fun say(manager: NotificationManager, title: String, text: String) {
        manager.createNotificationChannel(
            NotificationChannel(READY, getString(R.string.channel_ready), NotificationManager.IMPORTANCE_DEFAULT))
        manager.notify(NOTE_READY, Notification.Builder(this, READY).setSmallIcon(R.drawable.ic_ball)
            .setContentTitle(title).setContentText(text).setStyle(Notification.BigTextStyle().bigText(text)).setAutoCancel(true).setContentIntent(openApp()).build())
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
        /** Starts in a row with not one piece finished. A piece is one serve, so the phone had time enough. */
        internal const val MAX_TRIES = 3
        /** The system starts its decoder again within a second or two. */
        private const val DECODER_BACK_MS = 3000L
        private const val CHANNEL = "analysis"
        private const val READY = "ready"
        private const val NOTE = 1
    }
}
