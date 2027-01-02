# Notes for agents working on this repo

A local, CPU-only pipeline that turns 5–10 minute videos of serving a basket
of balls into per-serve checkpoint frames, metrics and an HTML report, and an
Android app that does the same on the phone.

Read `README.md` for how it works and `ANDROID.md` for the app. This file is
the things that are not obvious from the code.

## Commands

```bash
bash setup.sh                                   # uv + python 3.12 venv + model
.venv/bin/python ingest.py PXL_*.mp4 --angle side       # name and file footage
.venv/bin/python analyse.py data/VIDEO.mp4      # the whole pipeline
.venv/bin/python wall.py data/wall_*.mp4        # groundstrokes, not serves
.venv/bin/python index.py --open                # front page across sessions
.venv/bin/python checkcontact.py data/VIDEO.mp4 # is contact on the ball? (serves)
.venv/bin/python checkhit.py data/wall_*.mp4    # same question, groundstrokes
.venv/bin/python framing.py                     # is the camera aimed to hold the toss?
.venv/bin/python samples.py fetch               # public stock clips anyone can run on

.venv/bin/python test_pipeline.py               # synthetic; no video needed
.venv/bin/python test_report_js.py              # runs the report's JS in node
.venv/bin/python fixtures.py --check            # what the Kotlin port is checked against
cd android && ./gradlew :engine:test            # the port, on any JVM
```

All of them must pass before committing. None needs footage.

## Nothing personal in here

The repo is public. Videos, frames, session folders, per-player results and
notes about anyone's technique stay on the machine they came from; `.gitignore`
covers the usual names. Comments and tests say what was learned, never whose
serve or which day it came from. Tests use made-up numbers and session names.

## The one constraint that governs everything

**One camera gives two of three axes.** Side-on sees toss height and
forward/back; rear sees height and left/right. So:

- Never compare a metric across angles. `progress.py` refuses; `index.py`
  groups by angle and only ever diffs sessions at the same one.
- Ball speed is side-only, and even there it is the component across the image
  plane, which changes with where the player stands. `ballspeed.py` reports as
  a session-level verdict whether the ball was receding; it does not correct
  each serve, because the per-serve fit is too coarse for that.
- Racket head speed in torso lengths per second survives a change of spot better
  than ball speed does, at the same frame rate only.
- Racket drop and trophy are unreliable from the rear, because elbow flexion
  projects edge-on there. That is a projection limit, not a threshold to tune.
- **Camera height is a second axis** and bites the same way. A session shot from
  a different height is a different angle.

## Sessions are named in local time

`<angle>_<YYYYMMDD>_<HHMM>.mp4`, and `ingest.py` is the way to create one.
Phone filenames are UTC. The angle prefix is not decoration:
`videoio.VideoInfo.angle` reads it and it decides which measurements are even
meaningful.

## Traps

Segmentation and timing
- Ball bounces can bridge the quiet between two serves and be louder than the
  strike. `segment._split` suppresses non-maxima inside a cluster; a suppressed
  transient belongs to the peak that suppressed it, not the nearest one. Prefer
  adding candidates to re-timing them: pass 2 rejects extra ones.
- How long the sound trails the strike differs per video, and a wrong constant looks
  right: 2/30 s stood here for months, for a decoder delay the files never had, and
  put contact two pictures early on every one. `tennis/timing.py` (`Timing.kt`)
  reads it off the tossed ball and the video's serves vote on it. A hand-set
  `offset.txt` still wins. Read it through `events.clock_for()`, which takes the
  delay off before rounding to a frame.
- The deepest elbow fold is not the racket drop. It comes 0.16 to 0.28 s before
  contact, with the racket still up (`ServeEvents.fold`). The racket hangs lowest at
  0.12 to 0.16 s, near where the forearm does (`events.DROP_RANGE_S`).
- Peak wrist speed is not contact; it lands late. The wrist's highest point is
  not either; it lands early, the racket still lying back. Contact is the audio
  transient, or with no sound the straightest arm just after that highest
  point (`segment.CONTACT_AFTER_S`).
- A silent clip finds its serves from pose, and writes an offset of 0.

Pose
- Pose is not reproducible per serve: the tracker carries state across windows,
  so changing which windows run moves the others slightly. A threshold in that
  band will flip a borderline serve. Report the net, and do not retune a gate
  to win one back.
- So each accepted serve is read twice, three times when those disagree
  (`tennis/readings.py`), and its margin is saved. A change between sessions is
  one bigger than the two medians' margins (`stats.moved`), never a raw
  difference: with nothing changed, the older half-the-spread rule still called
  a change on two metrics in five at 5 serves and one in five at 10.
- The phone starts the tracker afresh for each serve (`PosePass.piece`), so that
  an analysis it stopped ends as it would have. What that saves is raw readings
  only (`SavedWork`): never save anything worked out from them. A new field in the
  app's `Setup` goes through `into` and `from`, or a stopped analysis loses it.
- The box pose works in has to hold the whole reach. `pose.ROI_PAD` was 1.35,
  which cut the hand off at contact, and the model guessed the arm 12 degrees
  too straight without a word. Look at the skeleton on the picture before
  calling a wobble noise. Landmarks from before are read again
  (`pose.current`), and nothing compares across the two boxes.
- The model's legs follow the shoulders. A player who turns with both feet down had
  the left leg taken for the right just after contact, and both drawn on top of each
  other on the way. `legs.mend` (`Legs.kt`) goes by the ground: two feet on it cannot
  both slide towards each other. A jump is a real turn and is left alone. Everything
  that reads pose for a serve has to go through it, and a leg it took out must not
  come back from `events._smooth` (`legs.without_lost`).
- From behind, pose runs MediaPipe's larger model (`pose.MODEL_OF_ANGLE`): the
  usual one follows the tossing arm when the racket arm passes behind the head.
  Nothing compares across the two models either. Two others were tried on the
  public clips and left out: RTMPose is as steady but needs another runtime on
  the phone, and Sports2D needs the player's height typed in. For the ball, WASB
  and GridTrackNet add nothing to a toss.
- `PoseTrack.torso_length` and `body_height()` are **not** true lengths:
  `pose._nanmean` averages a landmark's x with its own y. Thresholds in torsos
  were set on that unit. `TENNIS_TRUE_TORSO=1` turns the correct one on,
  `torso_audit.py` reports what would move. Off by default: turning it on moves
  every torso-normalised number, so it is the owner's call. The Kotlin port
  computes the real torso, and `fixtures.py` patches the desktop while it
  generates the events cases.
- The player's height in pixels is `stature.body_px`, the body added up along its
  segments. Nose to ankle, which is what `body_height()` tries to be, shrinks as
  soon as the knees bend.
- Ask whether a landmark was seen before using it
  (`events.MIN_CONTACT_VISIBILITY`).

Gates and constants
- A validity gate must not test the fault being diagnosed, and a gate
  calibrated on the sample it selects will confirm itself.
- Textbook criteria can fail exactly on the player who needs them. Define
  checkpoints from what is measurable.
- A threshold sampled at one frame moves when that frame moves. Ask over a
  window.
- Physical durations belong in seconds, but not every frame count is one:
  measure which model the data fits before converting.
- Racket head speed is a single-frame spike, so 30 and 60 fps are not
  comparable and no constant fixes that.
- An extremum at the edge of a track is not an extremum: a drop has to be seen
  coming back up.

The ball
- Motion and colour fail on different footage, so both run and the better
  measurement is kept. Anything else may only fill a gap (`ball.resolve`),
  because a detector that helps one session can hurt another.
- Motion is the difference with the picture before and with the one after, both.
  One of them alone shows a fast ball twice and put the toss 6 to 8 cm too low.
- A network trained on match footage (GridTrackNet) was tried for the toss: it
  beat the old motion detector and adds nothing to this one, for 6 s a serve.
- `toss.csv` contains rejected rows, with the reason in `rejected`. Filter
  before counting.
- Everything in metres is divided by `px_per_m`, which comes from the toss, or
  from the player's height when they gave one and the toss cannot be believed.
  Anything derived from it carries `ball.scale_verdict` into its file; a warning
  on the console only is not a warning.
- The ball and the body are not at the same distance from the lens. That parts
  the two rulers by 8% on public footage, up to 14%, and measuring the body more
  finely does not change it. From behind the ball is the farther one, always.

Files
- The report's JavaScript lives inside a Python f-string, so a `\n` in JS source
  is eaten by Python and blanks the page. `report.py:_check_js` guards it.
- "The file exists" is not a cache key. Compare against what it was made from
  (`analyse.DERIVED_FROM`, `report._stale`, `tennis/provenance.py`).
- `checkpoints.csv` has one row per still; `is_primary` marks the checkpoint
  itself. Match the frame number, never the position in the list.
- `videoio.probe` must honour the display matrix: a phone held upright stores a
  landscape picture plus a quarter-turn flag.
- `crop` in an ffmpeg chain needs a `scale` in front of it, or the crop is
  rounded to even sizes and a raw pipe slides (`pose._iter_window_crop`).
- `videoio.duplicate_factor` only finds retiming done by repeating frames.

Entry points
- `reference.py` and `wall.py` share definitions with the main pipeline but are
  their own entry points. When a checkpoint's definition changes, check each.
  Whatever writes a `summary.json` also rebuilds the front page.
- In `wall.py` pose finds the shots and audio only times them, since a rally
  has no quiet to cluster on.

## Showing a finding

Prefer an annotated real frame with the target drawn on it over a number or a
table: `overlay.draw_target` puts the joint, where it should be, and an arrow
between the two, in the player's own proportions. It returns the frame
untouched when there is nothing to say. Use a typical frame, not the best one.

## Conventions

- **No new dependencies** without a strong reason.
- Constants say why they have their value.
- Work adapted from another project is credited in `THIRD_PARTY.md`.
- GitHub Actions: run the tests locally first. The emulator only starts when
  asked for, with the label `emulator`.
- Nothing in the repo should require `data/`, `output/`, `cache/` or
  `reference/` to exist.

## Measure, do not assert

A plausible mechanism is not a finding. There is almost always a cheap check in
data already on disk: take it, look at the subgroup a rule actually fires on,
and not only at a session's median.
