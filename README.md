# Tennis serve analysis

Local CPU pipeline that turns a 5–10 minute video of serving a basket of balls
into per-serve checkpoint frames, contact sheets, and quantitative mechanics
metrics.

No GPU. An 8-minute video costs ~45 s for segmentation and ~7 min for pose.
Everything downstream re-runs in seconds from cache.

**The Android app is new.** It has analysed a video on one real phone. Nobody has
checked how right its numbers are there yet. See [the app](#android-app).

## What it looks like

The report opens one serve at a time. Your serve is on the left. A clip to
compare with is on the right, and one slider moves both.

![The report on a computer: two serves side by side at the trophy position, with the skeleton drawn on each](docs/pictures/serve-compared.jpg)

Each checkpoint shows what was measured. These are three of the four.

![Three checkpoints of one serve, in order: trophy, contact and follow-through, with the measured lines and angles](docs/pictures/checkpoints.jpg)

The front page has one row for each session. `n=1` means that the number comes
from one serve.

![The list of sessions filmed from the side, with six measures for each](docs/pictures/sessions.jpg)

The Android app, in an emulator:

![Four screens of the Android app, in order: a new session, what it says about the video, the contact point, and the numbers at trophy](docs/pictures/android-app.jpg)

The numbers are real results from two free clips by Antoni Shkraba on Pexels:
[4902139](https://www.pexels.com/video/a-tennis-player-practicing-his-serve-4902139/)
and
[4902145](https://www.pexels.com/video/a-tennis-layer-serving-the-ball-from-the-baseline-4902145/)
([Pexels License](https://www.pexels.com/license/)). Each clip has one serve at
25 fps. That is too little for ball speed, for toss height, or for a change
between sessions, so the pictures do not show them. On these clips, the racket
drop numbers also change from one run to the next.

## Setup

```bash
bash setup.sh          # uv + python 3.12 venv + deps + pose model
```

You need `ffmpeg` and `ffprobe` on the path first (`sudo apt install ffmpeg`,
or `brew install ffmpeg`); everything that opens a video goes through them.
`setup.sh` creates an isolated Python 3.12 environment via `uv` rather than
touching the system Python.

Then file your first video. `ingest.py` reads the recording time off the
phone's filename, checks the footage is usable and names it for you:

```bash
.venv/bin/python ingest.py ~/Downloads/PXL_*.mp4 --angle side --copy
```

It moves the files unless you say `--copy`. You can also name them yourself;
they live in `data/`, prefixed by camera angle:

```
data/side_<date>.mp4     filmed perpendicular to the baseline
data/rear_<date>.mp4     filmed from behind the server
```

The prefix is not cosmetic — it selects which checkpoints get extracted and
which measurements are geometrically valid (see *Camera geometry*).

### No footage of your own yet?

`samples.py` downloads freely licensed serve clips from stock sites (Pexels,
Mixkit) so the pipeline can be tried, and tested, without anyone's private
recordings:

```bash
.venv/bin/python samples.py list                  # known clips and whether vetted
.venv/bin/python samples.py fetch                 # vetted ones -> data/<angle>_sample-*.mp4
.venv/bin/python samples.py fetch --candidates    # everything -> data/samples-raw/
.venv/bin/python samples.py probe data/samples-raw/*.mp4
```

`probe` reads the camera angle off the pose (how edge-on the shoulders are,
and which way the player faces), counts overhead swings, checks the audio,
and writes a strip of frames to `output/samples/` to confirm it by eye. Stock
captions never say where the camera was, and the angle decides which numbers
mean anything. A clip only gets an `angle=` in `SAMPLES` once both agree.

The clips are never committed; their licences allow use, not redistribution.
The `sample footage` workflow fetches them in CI, runs `analyse.py` on the
vetted ones and keeps the reports as a build artifact.

## Usage

```bash
# per session
.venv/bin/python pass1.py   data/side_VIDEO.mp4   # find serves        ~45 s
.venv/bin/python pass2.py   data/side_VIDEO.mp4   # pose + frames      ~7 min
.venv/bin/python metrics.py data/side_VIDEO.mp4   # mechanics summary  instant
.venv/bin/python toss.py    data/side_VIDEO.mp4   # toss height/placement
.venv/bin/python ballspeed.py data/side_VIDEO.mp4 # outgoing ball speed (side only)
.venv/bin/python outcomes.py  data/side_VIDEO.mp4 # read the post-serve hand signals

# everything for one clip, in order, skipping cached stages
.venv/bin/python analyse.py data/VIDEO.mp4

# the front page: every session, and what changed between them
.venv/bin/python index.py --open                          # -> output/index.html

# or just the browsable report
.venv/bin/python report.py  data/VIDEO.mp4 --frames --lead 2.0  # -> report.html

# what to actually look at
.venv/bin/python review.py  data/VIDEO.mp4                     # list metrics
.venv/bin/python review.py  data/VIDEO.mp4 --metric trophy_elbow
.venv/bin/python progress.py                                   # across sessions
.venv/bin/python correlate.py data/VIDEO.mp4                   # what goes with a faster ball
.venv/bin/python correlate.py data/VIDEO.mp4 --against outcome # or with a serve that goes in
.venv/bin/python checkfootage.py test30.mp4 test240.mp4        # is this recording mode usable
.venv/bin/python checkcontact.py data/VIDEO.mp4                # is contact landing on the ball
.venv/bin/python slowmo.py  data/VIDEO.mp4 --serves 30 --crop

# tuning: instant, reads the pose cache
.venv/bin/python pass2.py data/VIDEO.mp4 --no-pose --height-factor 1.7
.venv/bin/python pass2.py data/VIDEO.mp4 --no-pose --reject 12,19
```

`output/index.html` is the way in. Tabs across the top: **Sessions** (one row
each, medians and IQRs, and the change since your previous session **at the
same angle**), **Tendencies** (which metrics are grooved habits and which are
inconsistent), then the notes — next session, filming, findings, ideas —
rendered from the Markdown files so there is one place to look. Angles are never
compared — see *Camera geometry* for why a trend line spanning both would show
a moved camera as a change in technique.

Output lands in `output/<video>/`:

```
serves.csv        every pass-1 detection with score
checkpoints.csv   every extracted frame, its checkpoint, crop box, peak speed
metrics.csv       mechanics summary (median / IQR / range, and `reading`, how far
                  one serve's number may sit from another reading of it)
readings.csv      every reading of every serve, and which was kept
serve_metrics.csv the same numbers per serve, for correlate.py and anything
                  later -- the page's own SERVES literal used to be scraped
toss.csv          per-serve toss apex height and placement
ballspeed.csv     outgoing ball speed per serve (side footage only)
outcomes.csv      fault / good / exceptional, or blank, from the post-serve
                  gesture; rows with `source` set to manual are yours and kept
labels.csv        blank template - fill in flat/slice/kick to regroup sheets
reject.txt        serve numbers that are not serves, one fact per session;
                  written by hand, read by every script, `#` starts a note
                  (see tennis/session.py). Unioned with --reject.
sheets/           contact sheets, one per checkpoint, paginated
frames/serveNNN/  full-resolution crops, ±2 frames per checkpoint
exports/          one zip per serve: frames, annotated frames, clip, README
strips/serveNNN/  dense frame sequence for scrubbing (report.py --frames);
                  starts 1.5 s before contact and is cropped tall enough to
                  keep the ball in frame at toss apex
report.html       sortable table of every serve, frame scrubber, slow-mo,
                  manual labelling with hotkeys, side-by-side comparison
summary.json      the session in machine-readable form, for index.py
```

Anything derived and cached carries the question "does this predate the code
that wrote it". `summary.json` holds a `provenance` block; `progress.py` and
`index.py` print an advisory listing sessions whose numbers are older than the
modules that produce them, and `analyse.py` re-runs a stage rather than
skipping it. Advisory, not a refusal — while a threshold is being worked on
every artefact is stale by that test and that is the correct reading. Use
`metrics.py --dry-run` or `--out` when sweeping one, so the number the front
page quotes is not left carrying an experiment.

`output/_reference/<name>/` holds each processed reference clip: checkpoint
stills, annotated copies, a dense `strip/`, and `reference.json` with the
checkpoints, the measured slowdown and the real capture rate.

## How it works

Three tiers, cheapest first. Pose is the expensive stage, so it never runs
over the whole video.

```
tier 1  audio transients over the full video        ~2 s    ~1300 candidates
tier 2  frame-diff motion energy at 1/6 resolution  ~45 s   gates to ~80
tier 3  MediaPipe pose, only in ±2.5 s windows      ~7 min
```

**Segmentation** (`tennis/segment.py`) clusters audio transients into serves,
then answers two separate questions with two separate signals:

- *Did a serve happen?* → overhead reach anywhere in the cluster
- *Which transient is contact?* → the sharpest onset in the cluster

These need different signals because **reach peaks at the toss apex**, not at
contact — the tossed ball is the highest moving object in frame, higher than
the racket. Reach detects serves but cannot time them.

**Checkpoints** (`tennis/events.py`) — see that module's docstring for why
each is defined as it is. The non-obvious one is trophy: across the whole
trophy phase the elbow angle falls *monotonically* (~179° at toss release to
~29° at the drop), so no extremum exists there and every peak-based definition
fails. Trophy is a threshold crossing with hysteresis — the arm must reach
full extension at release before the fold that follows counts.

**Cropping** (`tennis/crop.py`) sizes each box as a multiple of the player's
own pixel height, then renders to a fixed output, so footage shot from
different distances yields cells where the player is the same size. Spare
height goes 85% upward, because everything that overflows a serve crop is
above the player.

## Reference footage

`reference.py` turns a segment of coaching video into the same four
checkpoints, with the same overlays, so it can sit beside your own frames:

```bash
.venv/bin/python reference.py reference/coach.mp4 \
    --start 65.2 --end 69.1 --name coach_side_flat --angle side --type flat
```

It is a separate entry point rather than a flag because reference clips break
two assumptions the main pipeline depends on:

- **Usually already slow motion.** Audio no longer matches the picture, so
  contact comes from pose alone — but *not* from peak wrist speed, which lands
  late by an amount that depends on the camera: measured against the ball on
  the strings, 4 frames late from the side and 12 from behind, because from
  behind the reach at contact is mostly along the viewing axis and the fastest
  frame is the follow-through sweeping down instead. Contact is the highest
  point of the hitting wrist, which has no such bias.
- **Search windows are in seconds**, so retiming silently shrinks all of them:
  "1.3 s before contact" reaches back a fraction of that in real action. This
  showed up as rear clips having no trophy at all, the racket-drop search
  having hit its own window edge. `--window-scale` widens them.
- **Several camera angles in one file**, where the pipeline otherwise assumes
  one static camera throughout — hence the explicit time range.

Anything under `output/_reference/` whose `angle` matches is offered in the
report, preferring a matching serve type. Each clip also gets a dense frame
strip, so the report can scrub it side by side with your own serve.

**The slowdown is measured, not assumed** (`duplicate_factor`). This footage is
retimed by repeating frames rather than interpolating them, so the factor is
legible in the pixels: consecutive frames are either near-identical or plainly
different, with nothing in between. One compilation can be 2× on its side camera and 4×
on the rear — not the single global factor it looks like.

That matters, because **the raw frame counts are misleading in the direction
that flatters you**. Say the reference's trophy-to-contact spans 13 frames against
your 18, inviting the conclusion that the two are close, when one of them is
slowed down. Divide durations by the factor; peak speed is a per-frame
quantity and stays incomparable at any factor.

### Scrubbing frame by frame against a reference

The report's **compare against** control drives two things at once: the
checkpoint stills below, and a second pane beside the scrubber. Dragging the
scrubber moves both clips together.

They are lined up on *phase*, not on elapsed time:

```
referenceFrame = refAnchor + rate x (yourFrame - yourAnchor) + nudge
```

- **anchor** defaults to `contact` — the checkpoint measured most accurately in
  both views. Trophy and racket drop are weak from behind, where the fold
  happens along the camera's axis and barely shows in the image.
- **rate** is the ratio of the two trophy-to-contact spans, so the same moment
  of the motion appears in both panes. Your side of that ratio is the *session
  median*, not the individual serve's: per serve it swings widely against one
  fixed clip, which is trophy-detection noise rather than real tempo. Against
  your own serves the rate is 1 — same camera, so any tempo difference is real
  and worth seeing rather than warping away.
- **nudge**, `,` and `.`, shifts by a frame, and **reset** restores the
  automatic sync.

Both panes render at equal width, and the crops are already scale-normalised,
so the two players come out the same apparent size without further work.

**skeleton** (`o`) draws the pose over both panes. It is a canvas on top of
the image, not a second set of JPEGs: the landmarks ship with the page, twelve
joints per strip frame in the crop's own pixel coordinates, so the toggle is
free and costs no disk. `report.py --overlay` still bakes a skeleton into the
strip files instead — it predates this, and since it overwrites the plain
frame it cannot be switched off once run.

One trap if you touch this: ffmpeg rounds crop dimensions down to even numbers
for chroma subsampling, so a 491-wide crop box produces a 490-wide JPEG. The
canvas takes its size from the written file, not from the box.

Two things to check before trusting a reference:

- **Angle must match.** A front-view trophy against a side-view one compares
  projection, not technique.
- **Mirroring.** If the reference is shot from the opposite sideline the two
  are mirrored and joint-by-joint comparison is invalid without a flip. Check
  which side the tossing arm appears on in both.

## Camera geometry — read before shooting

One camera gives two of three axes. This is the single most important
constraint in the whole system.

| | side-on | rear |
|---|---|---|
| toss height | ✅ | ✅ |
| toss forward/back | ✅ | ✗ |
| toss left/right | ✗ | ✅ |
| ball at contact | in front or behind | left or right |
| knee bend | ✅ | ✗ |
| kick-serve flag | ✅ (indirect) | ✅ (direct) |
| trophy elbow height | ✅ | partial |
| racket drop depth | ✅ | ✗ |

**"Tossed behind the head" cannot be measured from behind** — it projects onto
the same point as a ball tossed straight up. Full toss location needs both
angles. They do not have to be the same serves; you are comparing
distributions.

### Recording checklist

The reasons and measurements behind these are in `FILMING.md`.

- **Tripod.** Frame differencing (tier 2) assumes a static camera.
- **Portrait, with your feet just above the bottom edge and your body under
  half the frame height.** The empty half above you is where the toss goes; a
  serve needs almost two of your body heights, and getting closer than that
  puts the toss out of the picture without making the joints any more
  accurate.
- **Chest height, and the same height every time.**
- **Rear camera goes directly behind where you stand**, not behind the centre
  mark, looking straight down the court. Off-axis placement converts lateral
  offset into a mix of lateral and depth and biases every left/right reading
  the same way.
- **Mark the tripod position.** Cross-session comparison needs stable framing.
- **Point the camera so the toss rises against sky, not trees** — see the
  toss-tracking note under *Known limits*.
- 120 fps if available — it is the only thing that makes pronation visible.
- Audio matters: contact timing comes from the sound, not the picture.
- **Floodlit night sessions measure the body but not the ball.** Long exposure
  smears the ball and the racket across a wide arc every frame. Body
  measurements hold up. So a night session is worth shooting for setup and
  contact position, and is nearly useless for toss, ball speed, and anything
  needing the ball.

  Two traps that come with it. The pose reports ~0.98 confidence on frames
  where the racket is a blur, so nothing flags the problem for you. And the
  racket-drop checkpoint is unreliable there: it goes by the forearm, and a
  blurred one is a guess.

## Known limits

- **30 fps cannot show contact exactly.** The strike falls between two pictures.
  The nearest one is marked, so it can be half a picture off. A window of frames
  is saved for each checkpoint for this reason.
- **Contact is timed from the sound of the strike, and the sound is late.** How
  late differs from video to video. The tossed ball gives the answer: it stops
  following its curve when the racket hits it. The serves of a video vote on one
  delay (`tennis/timing.py`). Some videos do not show the ball up to the strike.
  They get a usual delay of 10 ms, and contact can then be a picture or two off.
  To set it by hand, use `--audio-offset` or `offset.txt`, in frames.
- **Pronation needs 120 fps.** It completes in 30–50 ms; at 30 fps you get one
  motion-blurred frame inside that window. No processing recovers it.
- `racket_drop` comes from the racket itself on side footage — a COCO object
  detector finds it and `racket.refine_drop` takes the frame it is lowest at,
  which also gives *how deep* the drop went in torso lengths. For everything else
  (rear footage, 30 fps, a track too short to show the racket turning around) it
  is the moment the forearm hangs lowest, 0.08 to 0.22 s before contact. That
  cannot measure depth. The deepest elbow fold comes earlier, with the racket
  still up, and is measured where it is.
- **Racket-head speed needs 60 fps and is not comparable below it.** The peak
  is a single-frame spike, so halving the sample rate measures a two-frame
  average of it: decimated 60 fps tracks report 0.69× and real 30 fps sessions
  about half. `racket.MIN_SPEED_FPS` withholds it rather than reporting it low.
- Everything is 2D projection. Depth is invisible; angles are projected.
- **Ball detection is motion *and* colour**, run side by side on the same
  extracted frames, because they fail on different footage. Motion
  differencing is the original and is the only one that works under
  floodlights or an overcast sky, where the ball and the sky measure nearly the
  same colour. Colour is the only one that works from behind, where everything
  else down the court moves too. Whichever produces a valid arc is kept, motion
  first; `toss.csv` records which.
- **At night a third detector fills in.** It is the colour one with every blob
  that sits still left out (a ball in the fence, a lamp). Used on a whole
  session it helps some and hurts others, so it only adds: it fills a serve the
  other two lost, or takes over a session whose scale is not believable when
  its own is and it measures more tosses. Either way the track has to
  accelerate like a falling ball. `toss.py --no-fill` turns it off. `--bright`
  adds a detector for grey streaks on a black sky; it is off by default because
  it has been tried on very little night footage.
- **The legs are kept apart.** When you turn into the ball with both feet on the
  ground, the pose model takes one leg for the other and draws both in the
  middle on the way (`tennis/legs.py`). Feet on the ground cannot do that, so the
  legs are drawn where the feet stood. When the feet then leave and nobody can say
  where a leg was, that picture has none, and no number is read from it.
- **Every reading has a margin, and a change has to beat it.** The same pictures
  give slightly different landmarks when the pose tracker starts elsewhere, so
  each serve is read twice, and a third time when the two disagree; the reading
  nearest the others is kept. That adds about a third to the pose time. On a
  public side clip put through 24 framings and lightings it leaves the arm at
  contact good to 1 degree and the elbow at the drop to 2, one standard
  deviation. A session's median then has its own margin, from the spread and
  the number of serves, and `progress.py`, the front page and the app call a
  difference a change only when it is bigger than both sessions' margins
  together. Five serves see only large changes; forty see small ones.
- **A speed or height that cannot be believed says so where it is saved.** All
  metres come from one scale measured off the toss, and that scale is checked
  against your torso. When it fails, or a racket head reads over 198 km/h, the
  number stays and a `warning` goes beside it in `metrics.csv` (a column added
  only then), `toss.csv`, `ballspeed.csv`, `serve_metrics.csv` and
  `summary.json`. The report and the front page show it, and no comparison
  between sessions uses it.
- **Your height is a second ruler, if you give it.** `analyse.py VIDEO --height 1.78`
  (or `178`) keeps it for that session and the ones after, on your machine only;
  `--height none` forgets it. The length of your body in the picture then says
  what a metre is, whatever the toss did (`tennis/stature.py`). When the toss
  disagrees by more than a fifth, or left the picture, the metres and km/h come
  from your height instead and are marked `approximate`: good to about 8%, and
  not compared between sessions. Without a height the toss is checked against
  the torso of any adult, which lets a speed that reads 30% too high through
  about half the time. Your whole body, feet included, has to be in the picture.
- **Toss tracking needs sky behind the toss, not trees.** Motion differencing
  works because above the fence line the ball is the only thing moving. Wind
  in foliage breaks that assumption outright, the fit locking onto leaves. Frame
  the toss against open sky.

## Suggested loop

1. Film a basket from a marked, fixed camera position.
2. `pass1` → `pass2` → `metrics` → `toss`.
3. `review.py --metric <the one thing you are working on>` — it ranks your
   serves by deviation from *your own* median and renders the worst next to
   the best, with the relevant geometry drawn on.
4. `report.py --frames` to browse every serve, scrub frame by frame, and
   watch the slow-motion clips — one page, no server.

   In the detail view: **space** play/pause (speed selectable, 2–30 fps),
   **←/→** step frames, **+/−** change step size (1/2/3/5/10),
   **[** / **]** (also **n**/**b**, **↑/↓**, PgUp/PgDn) move between serves,
   **k**/**f**/**s** label the serve kick/flat/slice and advance, **x** clears. Your labels override the
   auto-classification, persist in the browser, and *download labels.csv*
   writes them back out for the pipeline to read.

   Click any frame to open it full size in a new tab. **Compare against**
   puts a second serve beside the current one, checkpoint by checkpoint:
   either *your best serve of the same type*, or a *coach reference*. Same
   type matters — a kick and a flat legitimately differ at trophy and contact,
   so comparing across types flags a deliberate choice as a fault.

   **Export for review** downloads a zip of that serve's checkpoint frames
   (plain and annotated), its slow-motion clip, and a README describing what
   each measurement means and what the caveats are — ready to hand to someone
   for advice. The zips are pre-built alongside everything else, so the button
   is a plain download and works straight from `file://`. `--no-export` skips
   them (~30 MB per session).

   Checkpoint stills are drawn with the geometry their own number describes —
   a shoulder line with the elbow marked against it, the arm chain for angles —
   so a value like "trophy elbow −0.50 torso" is legible as a shape. Where a
   reference position exists, a target marker shows where the joint should be,
   placed using *your own* limb lengths — a silhouette borrowed from another
   player would compare build as much as technique. Toggle with the checkbox,
   or `--no-annotate`.

   `review.py --metric overall` ranks serves on measurable mechanics;
   `--metric typical` ranks them by distance from your own median. They answer
   different questions and often disagree.
5. `progress.py` after the next session.

Read median and IQR as separate results: a moving median means you changed the
movement, a shrinking IQR means you made it repeatable. The second usually
lags the first, and a session where the median improves while the IQR widens
is normal — you are finding the new pattern sometimes.

## Local-only notes

Only the code is committed. Anything derived from a specific player's footage
stays untracked and local to the working copy:

```
data/ output/ cache/ reference/ tmp/
any notes you keep about your own play (see .gitignore for the names)
```

They are the working record of one player's serve, not documentation of the
pipeline, so they are in `.gitignore`. A fresh clone will not have them and
does not need them.

## Repo layout

```
ingest.py        name and file phone footage (local time, not the UTC stamp)
analyse.py       run the whole pipeline on one video, skipping stale-free work
pass1.py         segmentation: audio + motion -> serves.csv
pass2.py         pose + racket tracking + checkpoint extraction + sheets
metrics.py       mechanics summary from cached landmarks
toss.py          ball tracking -> toss height and placement
pose_check.py    verify MediaPipe works; compare the sound with the wrist
inspect_serve.py dump a frame strip around any detection
slowmo.py        per-serve slowed clips
ballspeed.py     outgoing ball speed from the frames after contact
soundspeed.py    trial: is the landing loud enough to time the serve by ear?
outcomes.py      read the post-serve hand signal into an outcome
correlate.py     which mechanics go with a faster ball
framing.py       is the camera aimed to hold the toss, and what it costs
checkfootage.py  is a phone recording mode usable before shooting on it
checkcontact.py  check the audio-derived contact frame against the ball's
                 own trajectory, using neither audio nor pose (side only)
index.py         front page across sessions, angle-segregated, plus the
                 notes rendered as tabs
report.py        self-contained HTML report: table, scrubber, clips
reference.py     turn a coaching-video segment into comparable checkpoints
review.py        rank serves by deviation from your own median
progress.py      compare metrics across sessions (never across angles),
                  and only call a change what beats the margin of error
wall.py          groundstrokes against a wall - a separate pipeline, where
                 pose finds the shots and audio only times them
test_pipeline.py synthetic smoke tests; no video or MediaPipe needed
test_report_js.py runs the report's JavaScript against a stub DOM

tennis/
  videoio.py     ffmpeg probing, decoding, frame extraction
  audio.py       impact transient detection
  motion.py      whole-video motion trace
  segment.py     cluster transients into serves, locate contact
  pose.py        MediaPipe over windows, with landmark cache
  legs.py        the two legs told apart when the player turns on the spot
  events.py      checkpoint detection
  crop.py        scale-normalised portrait crops
  ball.py        toss arc tracking and measurement (motion + colour)
  ballspeed.py   struck-ball tracking after contact
  racket.py      racket-head tracking, for the drop frame and its depth
  gesture.py     post-serve hand signals -> serve outcome
  serve_type.py  kick-serve flag from follow-through direction
  strokes.py     groundstroke detection for wall.py
  session.py     per-session facts set by hand (which sessions to set aside)
  overlay.py     skeleton and reference geometry on frames
  sheets.py      contact-sheet rendering
  mdlite.py      minimal Markdown -> HTML, so the notes need no dependency
```

## Android app

**The app is new.** It works in an emulator, on short public clips. It has analysed
a video on one real phone. Nobody has checked how right its numbers are there yet.

`android/` holds a native port that runs on the phone alone: film or import a
session, get the serves, the checkpoint frames and the numbers. `ANDROID.md`
says how it is built and how it is checked against this pipeline.

## Third-party work

See `THIRD_PARTY.md`: SciPy's filter design and peak finding were adapted into
the Kotlin engine, and the models and demo clips are downloaded, not included.
