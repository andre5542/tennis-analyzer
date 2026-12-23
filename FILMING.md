# Filming

How to shoot a session so the pipeline can measure it.

Numbers marked *example* below are made up to show the size of an effect; they
are not anyone's measurements.

## Camera geometry, first

One camera gives two of three axes, and this governs everything below.

| | side-on | rear |
|---|---|---|
| toss height | yes | yes |
| toss forward/back | yes | no |
| toss left/right | no | yes |
| contact extension | yes | foreshortened |
| ball speed | yes | no |

A serve "tossed behind the head" is *invisible* from behind. The same straight
arm reads clearly more bent from the rear than from the side (*example*: 145
against 170 degrees), purely from projection, so metrics are never compared
across angles — `index.py` enforces that and `progress.py` refuses outright.

## Where to put the camera

Four things, in the order they cost you data: **aim**, **height**, **angle**,
**zoom**. Zoom is last, which is the opposite of how it feels.

### Aim: your feet just above the bottom edge

**A serve needs about nine torso lengths of vertical frame, and you are only
four and a half of them.** So a bit under **two of your body heights**,
standing on the bottom edge — the empty half above your head is not spare
room, it is where the toss lives.

Aim the camera level and half the picture is court below your feet, while the
toss climbs out of the top. The arc then has no apex in it, so the fit has
nothing to fit. Point the camera up until your feet sit in the bottom fifth of
the frame.

### Height: chest height, and the same chest height every time

**Camera height is a projection axis in its own right**, and it changes the
numbers as violently as the angle does. Every metric of the form "X above Y"
is measured against the viewpoint: the same trophy elbow can read below the
shoulder from chest height and above it from the ground. Treat a session shot
from a different height as a different angle — it cannot be compared to the
others.

Chest height, on the tripod, on a **marked** spot.

### Angle to the baseline: aim square, but ±20–30° will not hurt the drop

From the side, the measured racket-drop angle does not follow how foreshortened
the upper arm is, so a side camera somewhat off the baseline does not bias it.
From behind it follows it closely, which is why rear elbow measurements are not
trusted.

Aim square anyway. It costs nothing and it protects the metrics that *are*
angle-sensitive: toss depth, contact reach, ball speed.

**The rear camera is the one to be fussy about, and the reference is you, not
the court.** Put it directly behind *where you stand*, on the line running
straight back from your serving position, perpendicular to the baseline, and
not behind the centre mark. Aim it down the court so you are horizontally
centred in the frame.

The rear camera cannot see depth, so a toss placed further into the court has
to go *somewhere* in the image. If the camera is off-axis by θ, it leaks into
the left/right reading, the one axis this camera exists to measure:

    apparent lateral error = (forward displacement x sin θ) / torso length

Two things follow. **Distance cancels out**, so backing off or moving closer
does not help; only the angle does. And the leak is **systematic**, so it
biases rather than averaging out.

Computed for a 0.40 m torso, in torso units:

| off-axis | toss 0.1 m forward | 0.2 m | 0.3 m |
|---|---|---|---|
| 5° | 0.02 | 0.04 | 0.07 |
| 10° | 0.04 | 0.09 | 0.13 |
| 20° | 0.09 | 0.17 | 0.26 |
| 30° | 0.13 | 0.25 | 0.38 |

At 20–30° the leak is as large as an ordinary serve-to-serve spread. Under
about 10° it is a rounding error.

**Straight back from the baseline, not along the line of the serve.** Aligning
the camera with the ball's diagonal flight redefines "left/right" differently
for the deuce and ad courts, so no two sessions could be compared.

The check is free to do on court and impossible to do afterwards.

### Zoom: less than you think, and more pixels buy nothing

"Fill 60–70% of the frame" is wrong for a serve. Your body is about half of
the height a toss needs, so filling more than about **52%** of the frame puts
the apex off the top. And it buys no accuracy: landmark jitter, as a share of
the torso, does not shrink as the player gets bigger in the frame. So:

- **Frame for the toss, not for detail.** A torso around 70 px is fine.
- The ceiling, if you want it larger: under ~120 px torso in landscape,
  ~215 px in portrait. Beyond that the apex leaves the frame.
- **0.5× ultrawide is usually fine**, since phones correct the lens.

### The rear camera has a *minimum* distance

**Your toss travels into the court, which from a rear camera means straight
away from the lens.** From far enough back that depth change is a small
fraction of the distance and the ball still traces a parabola in the image.
Close in, the apparent rise gets compressed and the fit fails, or gives a
wrong scale: a torso that comes out 20–40% too short in metres is the sign.

**Put the rear camera where your torso is about 90–100 px.** This does not
apply to the side camera, where the toss moves across the image.

### Portrait, if you can

Portrait gives 1920 px of *vertical* frame instead of 1080, and vertical is
the axis a serve is short of. Landscape works when aimed correctly, with no
margin.

### And the background

**Frame the toss against sky, not trees.** Leaves move too, and the tracker
locks onto them.

### Check the frame before you serve, not after

    .venv/bin/python framing.py                    # every session, one line each
    .venv/bin/python framing.py --diagram <stem>   # the target drawn on a frame

It reports how much frame sits above your feet against the 8.8 torso a serve
needs. Look at the picture too: nothing in the pipeline reports a bag or a ball
tube parked in front of the lens.

### What the rear camera still will not give you

The struck ball leaves the crop a fraction of a second after contact. If you
want to judge the ball's flight, that is the side camera's job.

## Frame rate — shoot 60 fps

Phones usually offer 30, 60, and 120 in slow motion. Take **60**.

It is real time, so audio and picture are in sync and nothing needs correcting.
It halves the contact-timing error from ±33 ms to ±17 ms, and the ball stays in
frame for twice as many frames. Pose takes about twice as long.

**120 fps slow motion is the bigger prize and carries an untested risk.** The
file is written to play slowly, and the sound may be stretched to match.
Stretching smears transients, and a sharp racket impact is exactly what
segmentation keys on. So before committing a session to it, shoot 20 seconds
of two or three serves that way and run `pass1.py`. The slowdown factor is not
plumbed through the pipeline either; 60 fps needs none of it.

## Marking serves as you go

Nothing in the pipeline knows which serves were good, which is why the quality
score's weights are assumed rather than fitted. Three gestures fix that, read
straight off the video by `outcomes.py`:

```
racket arm straight up, held ~0.5 s   ->  it went in
both arms up, held ~0.5 s             ->  one you would want to reproduce
free (tossing) arm up, held ~0.5 s    ->  fault
nothing                               ->  not recorded
```

**Every outcome has its own gesture, so mark every serve.** A fault is the free
arm up, not silence. Silence means only that the serve was not recorded, and no
inference is drawn from it.

**How high:** the wrist has to clear your nose by a quarter of a torso length —
roughly the top of your head. A half-raise at face height will not count, and
that is on purpose. Do it after the recovery step, up to about two seconds
after contact.

Run `outcomes.py --verbose` after the first session using them and read the
near misses: a signal held slightly under the threshold, or not quite high
enough, is otherwise dropped without a word.
