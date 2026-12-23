package tennis.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import tennis.engine.overlay.Ink

private val Light = lightColorScheme(
    primary = Color(0xFF1B5E3B), onPrimary = Color.White,
    primaryContainer = Color(0xFFCFE8D8), onPrimaryContainer = Color(0xFF062113),
    secondaryContainer = Color(0xFFE6EFC2), onSecondaryContainer = Color(0xFF1A1F00),
    background = Color(0xFFF8FAF6), surface = Color(0xFFF8FAF6),
)
private val Dark = darkColorScheme(
    primary = Color(0xFF8FD6AC), onPrimary = Color(0xFF00391F),
    primaryContainer = Color(0xFF1B5E3B), onPrimaryContainer = Color(0xFFCFE8D8),
    secondaryContainer = Color(0xFF3B4413), onSecondaryContainer = Color(0xFFE6EFC2),
    background = Color(0xFF101411), surface = Color(0xFF101411),
)

@Composable
fun TennisTheme(content: @Composable () -> Unit) =
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, content = content)

/** Drawn over footage, so the same in light and dark. */
fun Ink.colour(): Color = when (this) {
    Ink.SKELETON -> Color(0xFFFFC85A)
    Ink.MEASURE -> Color(0xFF5AA0FF)
    Ink.REFERENCE -> Color(0xFF8CFF78)
    Ink.TARGET -> Color(0xFFFF6B6B)
}
