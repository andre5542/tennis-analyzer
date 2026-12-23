// Pure Kotlin/JVM module -- no android.* imports, no Android Gradle Plugin.
// Everything here must run and test on the JVM with no device, per
// ANDROID.md, Layout.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    testImplementation(kotlin("test-junit5"))
    testImplementation("org.junit.jupiter:junit-jupiter-engine:5.11.0")
}

tasks.test {
    useJUnitPlatform()
    // Print the assertion itself in CI, not just the test's name.
    testLogging {
        events("failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
