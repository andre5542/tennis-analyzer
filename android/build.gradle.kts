// No org.jetbrains.kotlin.android: AGP 9.0+ bundles Kotlin support natively
// for android.* modules -- see the comment in app/build.gradle.kts.
plugins {
    id("com.android.application") version "9.3.2" apply false
    id("org.jetbrains.kotlin.jvm") version "2.4.10" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.10" apply false
}
