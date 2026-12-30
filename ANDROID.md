# The Android app

A native port of the serve pipeline that runs on the phone alone. Film a
session in the app or import a video; it finds the serves, keeps the checkpoint
frames and reports the numbers. Nothing is uploaded: the app asks for no
network permission to analyse a session.

## Layout

```
android/engine   pure Kotlin/JVM: signal processing, segmentation, checkpoints,
                 metrics, toss, session files. No android.* imports.
android/app      decode (MediaCodec), pose (MediaPipe), camera (CameraX),
                 screens (Compose), storage
android/scripts  model download, emulator checks, signing
```

`:engine` works in **seconds and normalised units, never frame counts**. Frame
numbers exist only at the edges, next to the timestamp they came from. Session
files are the desktop's (`serves.csv`, `checkpoints.csv`, `serve_metrics.csv`,
`metrics.csv`), so a phone session can be compared with a desktop run as a file.

## How a session is analysed

1. Impacts are found in the sound. Every cluster is a candidate: the desktop
   first ranks them with a whole-video motion scan, the phone does not, because
   pose rejects for itself.
2. Pose runs only on a window around each candidate.
3. Checkpoints (trophy, racket drop, contact, follow-through) and metrics follow
   the desktop's rules. A silent clip finds its serves from pose.
4. Each accepted serve is read again, a third time when the two readings
   disagree, and the most central one is kept. What they differ by is the margin
   shown beside each number. It adds about two thirds to the pose time.
5. The toss is tracked by colour and by motion, and gives the scale in metres. If
   the player typed their height, their body in the picture checks that scale and
   stands in for it when the toss gives none (`Stature.kt`).

Each metric knows which camera angles it means anything at (`Metrics.LABELS`),
and history only compares sessions filmed from the same angle and read by the
same version. A change is one bigger than both medians' margins of error.
What the player is working on is followed over all those sessions with a line
through their medians (`Trend.kt`), and says which way it went, not whether that is good.

## Checked against the desktop

The rule is that the port reproduces the desktop's numbers on the same input.

- **Without a device.** `fixtures.py` runs the Python code on synthetic input
  and writes the expected results as JSON; `./gradlew :engine:test` compares the
  Kotlin with them. `fixtures.py --check` fails when the Python has moved and
  the port has not followed. Regenerating the signal-processing files under
  another numpy changes last digits: commit only the file a change is for.
- **On an emulator.** The `android emulator` workflow analyses clips made from
  public stock footage in the app and with Python, and compares them
  (`pose_parity.py`, `clip_parity.py`). It costs 20 to 35 minutes, so it starts
  only when a pull request gets the label `emulator`.

Two differences are deliberate. The port has no racket detector, so it has no
racket-head metrics and finds the drop from elbow flexion. And it measures the
real torso, where the desktop's unit is smaller (see `CLAUDE.md`):
`Events.DESKTOP_TORSO` converts the thresholds.

## Not done yet

- Tried on an emulator only for speed and accuracy, not timed on a real phone.
  The GPU delegate cannot run there.
- An analysis the system stops has to be started again.
- At 25 or 30 fps contact falls between two pictures, and the arm opens by about
  30 degrees from one to the next there. No second reading fixes that. Film at 60.
- No coaching text. If it ever comes, it should send one serve's frames with the
  whole session's medians, and only when the player asks.

## Building it

JDK 17 and the Android SDK (the versions are in `android/app/build.gradle.kts`).

```bash
bash setup.sh                              # downloads the pose model
cd android
./gradlew :engine:test                     # no SDK needed
./gradlew :app:assembleDebug
./gradlew :app:installDebug                # a phone with USB debugging on
```

## Installing it, and its updates

Every change to `android/` on `main` publishes a Nightly, a pre-release on
GitHub. The `Promote release` workflow makes a Nightly the stable release. This
needs the signing key once (`android/SIGNING.md`). Without it, nothing is
published.

[Obtainium](https://github.com/ImranR98/Obtainium) installs the app and its
updates:

1. In Obtainium, tap **Add App** and paste
   `https://github.com/andre5542/tennis-analyzer`.
2. For Nightlies, turn on **Include prereleases**. Leave it off for stable only.
3. Tap **Add**, then **Install**.

A build with `-temporary-key` in its version cannot be updated. Uninstall it
before the first Nightly. That erases its saved sessions.
