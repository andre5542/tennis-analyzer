pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "tennis-android"

// :engine is pure Kotlin/JVM, no android.* imports (ANDROID.md). :app is everything platform-bound.
include(":engine", ":app")
