#!/usr/bin/env bash
# Runs inside reactivecircus/android-emulator-runner: install the APKs built
# before the emulator started, run the instrumented tests, and pull what they
# wrote. Kept as a script because that action runs each line of an inline
# `script:` separately.
set -euo pipefail
cd "$(dirname "$0")/../android"
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
# The emulator's own launcher stops responding on a busy runner, and its dialog
# covered the app for three tests. Ours is still caught, below.
adb shell settings put global hide_error_dialogs 1
adb logcat -c || true
adb shell am instrument -w -e class tennis.app.ReadmeShots tennis.app.test/androidx.test.runner.AndroidJUnitRunner \
  | tee ../out/instrument.txt || true
adb logcat -d -s Analysis:* AnalysisTest:* AnalyseService:* CaptureTest:* Camera:* Voice:* AndroidRuntime:E TestRunner:E | tail -120
adb exec-out run-as tennis.app tar c -C files . > ../out/files.tar || true
tar xf ../out/files.tar -C ../out
ls ../out
if adb logcat -d | grep "ANR in tennis.app"; then exit 1; fi
grep -q "^OK (" ../out/instrument.txt
