#!/usr/bin/env bash
# Stops an analysis for real, four ways, and checks that it still ends the same as one left alone.
# Runs after emulator_pose.sh, on the same emulator: it compares with a session that left there.
set -euo pipefail
cd "$(dirname "$0")/.."
app=tennis.app
shots=../out/screens
mkdir -p $shots

in_app() { adb shell "run-as $app sh -c '$1'" | tr -d '\r'; }
pid() { adb shell pidof $app | tr -d '\r' || true; }
have() { [ -n "$(in_app "ls files/$1 2>/dev/null" || true)" ]; }
say() { echo "== $(date +%T) $*"; }
within() {      # seconds, then what must become true
  local end=$((SECONDS + $1)); shift
  until "$@"; do
    if [ $SECONDS -ge $end ]; then
      say "never: $*"; in_app "ls -lR files/work; cat files/work/queue.json" || true
      adb exec-out screencap -p > $shots/r-lost.png
      adb logcat -d -s Analysis:* AnalyseService:* Jobs:* AndroidRuntime:E ActivityManager:* | tail -80
      echo '== crash buffer'; adb logcat -d -b crash | tail -90
      exit 1
    fi
    sleep 0.5
  done
}
gone() { [ -z "$(pid)" ]; }
lost_decoder() { adb logcat -d -s AnalyseService:W | grep "decoder lost, 1 in a row" > /dev/null; }
other_than() { local p; p=$(pid); [ -n "$p" ] && [ "$p" != "$1" ]; }
open_app() { adb shell am start -W -n $app/.MainActivity > /dev/null; }

adb logcat -c || true
say "1. killed from inside, in the second serve"
adb shell am instrument -w -e part begin -e class $app.InterruptedTest $app.test/androidx.test.runner.AndroidJUnitRunner || true
within 20 gone
have "work/*/serve-001.bin" || { say "nothing was saved"; exit 1; }
if have "work/*/serve-002.bin"; then say "stopped too late"; exit 1; fi

say "the app is opened again: it goes on by itself"
open_app
within 120 have "work/*/serve-002.bin"
adb exec-out screencap -p > $shots/r-picked-up.png

say "2. only the video decoder is killed, in the third serve"
p=$(pid)
adb shell "su 0 sh -c 'ps -A -o PID,NAME | grep -E \"media.c2|media.swcodec\"'"
adb shell "su 0 sh -c 'kill -9 \$(ps -A -o PID,NAME | grep -E \"media.c2|media.swcodec\" | sed \"s/^ *//;s/ .*//\")'"
within 30 lost_decoder
sleep 10
[ "$(pid)" = "$p" ] || { say "the app went down with it"; exit 1; }
if have "work/*/serve-003.bin"; then say "stopped too late"; exit 1; fi

say "3. killed from outside, with the app off the screen"
adb shell input keyevent KEYCODE_HOME
sleep 3
p=$(pid)
in_app "kill -9 $p" || true
within 90 other_than "$p"
say "the system started it again by itself: $p, now $(pid)"
within 120 have "work/*/toss-001.bin"

say "4. force-stopped while following the ball, which the system does not undo"
adb shell am force-stop $app
sleep 5
gone || { say "still running"; exit 1; }
if have "sessions/*/session.json"; then say "stopped too late"; exit 1; fi

say "one saved serve is damaged, and one is another video's"
in_app "for d in files/work/*/; do printf damaged | dd of=\${d}serve-002.bin bs=1 seek=5000 conv=notrunc 2>/dev/null; cp files/other.bin \${d}serve-001.bin; done; ls -l files/work/*"
open_app
within 240 have "sessions/*/session.json"
sleep 4
adb exec-out screencap -p > $shots/r-finished.png

adb logcat -d -s Analysis:* AnalyseService:* Jobs:* AndroidRuntime:E | tail -60
adb logcat -d -s Analysis:I | grep -q ", 2 of no use" || { say "the damaged and the foreign piece were not both refused"; exit 1; }

say "and it is the same session as the one left alone"
adb shell am instrument -w -e part same -e class $app.InterruptedTest $app.test/androidx.test.runner.AndroidJUnitRunner | tee ../out/interrupt.txt
grep -q "^OK (" ../out/interrupt.txt
# A test that was skipped is "OK" too.
adb logcat -d -s InterruptedTest:I | tee ../out/same.txt
[ "$(grep -c "files the same" ../out/same.txt)" = 2 ]
