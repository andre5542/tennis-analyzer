// No org.jetbrains.kotlin.android plugin: AGP 9.0+ bundles Kotlin support
// natively and applying the old companion plugin on top of it fails the build
// outright (https://kotl.in/gradle/agp-built-in-kotlin).
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "tennis.app"
    // Found by running the build, not assumed -- re-check before trusting this
    // number stays current.
    compileSdk = 37

    defaultConfig {
        applicationId = "tennis.app"
        // 28: MediaPipe tasks-vision 1.5.0 declares it, and a test's
        // MediaMetadataRetriever.getFramesAtIndex needs it too. Android 9 is the floor now.
        minSdk = 28
        targetSdk = 37
        // Android installs nothing over a higher number, so the release workflow counts up.
        // The release build leaves here unsigned: scripts/sign.sh, and SIGNING.md for why.
        versionCode = (findProperty("appVersionCode") as String?)?.toInt() ?: 1
        versionName = (findProperty("appVersionName") as String?) ?: "0.1"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    // The pose model ships as an asset and MediaPipe maps it straight out of
    // the APK, which needs it stored uncompressed.
    androidResources {
        noCompress += listOf("task", "tflite")
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // No kotlinOptions {} block: that was org.jetbrains.kotlin.android's
    // extension, removed along with the plugin above. AGP 9's built-in
    // Kotlin support derives jvmTarget from compileOptions.
}

dependencies {
    implementation(project(":engine"))

    implementation(platform("androidx.compose:compose-bom:2026.08.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.core:core-ktx:1.19.0")

    // Filming (ANDROID.md). Latest stable, November 2026.
    val camerax = "1.7.0"
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-video:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")

    // Pose. Latest release as resolved in CI.
    implementation("com.google.mediapipe:tasks-vision:1.5.0")

    androidTestImplementation("androidx.test:runner:1.8.0-alpha04")
    androidTestImplementation("androidx.test.ext:junit:1.4.0-alpha04")
}
