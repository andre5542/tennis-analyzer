package tennis.app.capture

import android.content.Context
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import androidx.core.content.ContextCompat
import java.util.Locale

/**
 * Says the framing out loud. The camera that sees the player is on the back of the phone, so the
 * screen faces away from them, and they are ten steps from it. The phone's own speech engine does
 * it; without one there is a beep when filming starts.
 */
class Voice(private val context: Context) : AutoCloseable {
    private val main = ContextCompat.getMainExecutor(context)
    private var ready = false
    private var closed = false
    private var after: (() -> Unit)? = null
    private var said = 0
    private val speech: TextToSpeech = TextToSpeech(context) { status -> main.execute { began(status) } }

    private fun began(status: Int) {
        if (closed) return
        // The app's words are English whatever the phone's language is.
        ready = status == TextToSpeech.SUCCESS && speech.setLanguage(Locale.US) >= TextToSpeech.LANG_AVAILABLE
        Log.i(TAG, "speech ${if (ready) "ready" else "not available ($status)"}")
        speech.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String?) {}
            override fun onDone(id: String?) = main.execute { ended(id) }
            @Deprecated("the one-argument form is abstract") override fun onError(id: String?) = main.execute { ended(id) }
            override fun onStop(id: String?, interrupted: Boolean) = main.execute { ended(id) }
        })
    }

    private fun ended(id: String?) {
        if (id != said.toString()) return
        val then = after
        after = null
        then?.invoke()
    }

    /** Drops whatever was being said: only the newest advice is true. */
    fun say(text: String) { after = null; speak(text) }

    /**
     * Says [text], then runs [then] once it is quiet again, so the voice is not in the video that
     * [then] starts: serves are found by sound.
     */
    fun sayThen(text: String, then: () -> Unit) {
        if (!ready) {
            runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 90).startTone(ToneGenerator.TONE_PROP_BEEP2, BEEP_MS) }
            after = null
            android.os.Handler(context.mainLooper).postDelayed({ if (!closed) then() }, 2L * BEEP_MS)
            return
        }
        speak(text)
        after = then
        // An engine that never reports back must not keep the camera from starting.
        val mine = said
        android.os.Handler(context.mainLooper).postDelayed({ if (!closed && after != null && mine == said) ended(mine.toString()) }, GIVE_UP_MS)
    }

    private fun speak(text: String) {
        if (!ready) return
        said++
        speech.speak(text, TextToSpeech.QUEUE_FLUSH, Bundle(), said.toString())
    }

    /** Stops talking and forgets what was to follow. */
    fun hush() { after = null; said++; if (ready) speech.stop() }

    override fun close() { closed = true; after = null; speech.shutdown() }

    private companion object {
        const val TAG = "Voice"
        const val BEEP_MS = 400
        const val GIVE_UP_MS = 6000L
    }
}
