package tennis.app

import android.Manifest
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.IntentCompat
import androidx.core.os.BundleCompat
import tennis.app.pipeline.Jobs
import tennis.app.ui.App
import tennis.app.ui.TennisTheme

class MainActivity : ComponentActivity() {
    /** A video waiting for its angle and hand to be given. */
    private var incoming: Uri? by mutableStateOf(null)

    private val pick = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            // Kept so the analysis can still read it if the app is swept away and comes back.
            runCatching { contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
            incoming = uri
        }
    }
    private val askToNotify = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Turning the phone makes a new activity: without this the video just shared was gone.
        if (savedInstanceState == null) take(intent)
        else incoming = BundleCompat.getParcelable(savedInstanceState, INCOMING, Uri::class.java)
        setContent {
            TennisTheme {
                App(
                    incoming = incoming,
                    onPick = { pick.launch(arrayOf("video/*")) },
                    onTaken = { started ->
                        incoming = null
                        if (started && Build.VERSION.SDK_INT >= 33) askToNotify.launch(Manifest.permission.POST_NOTIFICATIONS)
                    },
                )
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putParcelable(INCOMING, incoming)
    }

    override fun onResume() {
        super.onResume()
        // An analysis the phone stopped goes on when the player is back, if it could not before.
        Jobs.carryOn(this)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        take(intent)
    }

    private fun take(intent: Intent) {
        if (intent.action == Intent.ACTION_SEND)
            incoming = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
    }

    private companion object {
        const val INCOMING = "incoming"
    }
}
