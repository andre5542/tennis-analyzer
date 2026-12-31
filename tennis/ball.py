"""Toss tracking: find the ball, fit its arc, report apex height and position.

There are two detectors here and they fail on different footage, which is the
whole reason both exist.

**Motion differencing** (`detect`) is the original, and it was chosen because
under an overcast sky the ball and the sky are nearly the same colour, so no
colour threshold separates them. What does separate the ball is that above
the fence line it is the only thing moving.

**Colour** (`detect_colour`) works where that fails. Under a clear sky the ball
is plainly yellow-green and the background is not. It needs no previous frame,
so it does not go blind at the apex, and it works from behind, where everything
else down the court moves too.

Two more exist for the serves these lose: colour with still blobs left out, and
grey streaks on a night sky (opt-in). They only fill in what these two lose; `resolve` holds the rules.

So neither replaces the other. Motion works under floodlights, where long
exposure smears the ball into a grey streak with no saturation left. Neither
rescues footage framed too tight to hold the toss; that is `framing.py`'s
department.

Do not merge their detections into one track. They are run as two independent
tracks and the better *measurement* is kept.

Geometry note: one camera gives two of the three axes. From the side you get
height and forward/back; from directly behind you get height and left/right.
"Behind the head" is invisible from behind -- it projects onto the same point
as a ball tossed straight up -- so toss *location* needs both angles.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import pose, stature
from .videoio import VideoInfo, extract_range

MIN_AREA, MAX_AREA = 8, 400
MIN_CIRCULARITY = 0.50
DIFF_THRESHOLD = 18

# The ball in HSV, in OpenCV's 0-180 hue scale. One copy, here,
# so that no two modules hold their own idea of what a ball looks like.
BALL_LO = np.array([22, 70, 90], np.uint8)
BALL_HI = np.array([48, 255, 255], np.uint8)

# A free-flight arc fits tightly. A residual well above the
# usual few pixels means the tracked blob was not one object.
MAX_RESIDUAL_PX = 25.0
# Sanity bounds on a tennis toss measured from contact height.
MIN_APEX_M, MAX_APEX_M = 0.15, 2.5


@dataclass
class BallTrack:
    frames: np.ndarray       # frame numbers where the ball was found
    x: np.ndarray            # full-frame pixel coordinates
    y: np.ndarray

    @property
    def n(self) -> int:
        return len(self.frames)


GRAVITY = 9.81

# `px_per_m` is a camera fact and the player's torso is not, so `torso_px /
# px_per_m` must come out the same in every session. Anything outside this band
# means the scale was recovered from too few or too biased arcs.
PLAUSIBLE_TORSO_M = (0.30, 0.50)


def scale_warning(torso_px: float, px_per_m: float) -> str:
    """"" if this session's pixel scale is believable, or why it is not.

    Printed, never enforced. It says which sessions not to trust a metre
    figure from, and there is no honest correction to apply from one number --
    the same reasoning as `ballspeed`'s recession verdict.
    """
    if not (np.isfinite(torso_px) and np.isfinite(px_per_m)) or px_per_m <= 0:
        return ""
    implied = torso_px / px_per_m
    lo, hi = PLAUSIBLE_TORSO_M
    if lo <= implied <= hi:
        return ""
    return (f"torso reads {implied:.2f} m against 0.36-0.39 side / "
            f"0.41-0.44 rear -- this session's metre scale is not believable, "
            f"so distrust every figure below that is in m, km/h or m/s")


def scale_ok(torso_px: float, px_per_m: float | None) -> bool:
    """True only when the scale was checked against a torso and passed.

    Not `not scale_warning(...)`: that says nothing on missing inputs, which is
    right for a warning and wrong for a decision that rests on the check.
    """
    return bool(px_per_m and np.isfinite(px_per_m) and px_per_m > 0
                and np.isfinite(torso_px) and torso_px > 0
                and not scale_warning(torso_px, px_per_m))


def scale_flag(torso_px: float, px_per_m: float | None) -> str:
    """`scale_warning` short enough for a CSV cell, or ""."""
    if not px_per_m or not scale_warning(torso_px, px_per_m):
        return ""
    return f"implausible-scale(torso {torso_px / px_per_m:.2f} m)"


# A ball last seen this close to the top edge, still rising, left the frame.
# Both public samples do it, last seen 7 px from the top on each. The old
# reason, apex-extrapolated, read like a tracking failure when the tracking was
# fine and the camera was aimed too low -- framing.py's department.
LEFT_FRAME_PX = 25.0
# When only the fitted curve says the ball went over the top (its apex is above
# row 0), the last sighting still has to be near the edge: within this many
# frames' travel at the speed it was last seen rising, or LEFT_FRAME_NEAR_PX.
# Without that, any toss lost early on the way up was called off-frame. Travel,
# not a fixed distance, because at 30 fps the ball covers 15-35 px a frame up
# there. Frames, not seconds, because what it allows for is a missed sighting
# or two.
LEFT_FRAME_TRAVEL = 3.0
LEFT_FRAME_NEAR_PX = 40.0
# Points a rising half-arc needs before its curvature is worth a scale. Ten
# frames of the side sample's rise give 5 px/frame^2 against ~2 px of jitter.
MIN_RISE_POINTS = 6


# What goes in the warning column when the metres come from the player's height.
# Not a fault: good to about 8%, so not to be compared to the centimetre.
FROM_HEIGHT = "approximate-scale(from your height)"


def how_sure(warning: str, short: bool = False) -> str:
    """How to call a number that carries `warning`."""
    if warning == FROM_HEIGHT:
        return "approximate"
    return "unreliable" if short else "not believable"


def scale_verdict(toss_csv, torso_px: float, px_per_m: float | None) -> str:
    """The warning for metres divided by `px_per_m`, or "".

    With a height the player's own size decides, as `toss.py` left it in
    toss.csv; without one, the band every adult's torso falls in.
    """
    by_height, body = _height_columns(toss_csv)
    if by_height:
        return FROM_HEIGHT
    if body and px_per_m:
        return "" if stature.agree(px_per_m, body) else disagreement(px_per_m, body)
    return scale_flag(torso_px, px_per_m)


def disagreement(px_per_m: float, body: float) -> str:
    return (f"implausible-scale(by the toss you are {body / px_per_m:.2f} "
            f"times your height)")


def _height_columns(path) -> tuple[bool, float | None]:
    """(metres are from the height, px/m by the height), as toss.csv has them."""
    import csv
    from pathlib import Path

    if not Path(path).is_file():
        return False, None
    with Path(path).open() as fh:
        row = next(csv.DictReader(fh), None) or {}
    try:
        body = float(row.get("height_px_per_m") or "nan")
    except ValueError:
        body = float("nan")
    return row.get("scale_from") == "height", body if np.isfinite(body) else None


def session_scale(clean: list[float], left_frame: list[float]
                  ) -> tuple[float | None, str]:
    """The session's px/m, and where it came from.

    Clean arcs decide whenever there are three, exactly as before. A session
    with **no** clean arc at all used to get no scale and so no metres; it now
    falls back on the rising halves of tosses that left the top of the frame,
    and says so. A session with one or two clean arcs is left as it was, so no
    number that exists today moves.
    """
    good = [v for v in clean if np.isfinite(v)]
    if len(good) >= 3:
        return float(np.median(good)), f"{len(good)} clean arcs"
    if not good:
        rise = [v for v in left_frame if np.isfinite(v)]
        if rise:
            return (float(np.median(rise)),
                    f"the rise of {len(rise)} toss(es) that left the top of "
                    f"the frame -- no apex was seen, so treat it as rough")
    return None, ""


def scale_from_toss_csv(path) -> float | None:
    """The session's px/m as `toss.py` left it in toss.csv, or None.

    One function for the three readers -- `ballspeed.py`, `metrics.py` and the
    report -- so they cannot disagree. Clean rows decide, as they always have.
    Only when there are none does it read the `left-frame-top` rows, and
    `toss.py` leaves a scale on those only when `session_scale` used them.
    """
    import csv
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return None
    by_height, body = _height_columns(path)
    if by_height:
        return body
    clean, rise = [], []
    for r in csv.DictReader(path.open()):
        try:
            v = float(r["px_per_m"])
        except (KeyError, ValueError):
            continue
        if not np.isfinite(v):
            continue
        if not r["rejected"]:
            clean.append(v)
        elif r["rejected"] == "left-frame-top":
            rise.append(v)
    vals = clean or rise
    return float(np.median(vals)) if vals else None


@dataclass
class TossMeasurement:
    serve_index: int
    apex_frame: float        # sub-frame, from the parabola fit
    apex_height: float       # torso-lengths above the ball's contact position
    apex_height_m: float     # metres, self-calibrated from gravity
    apex_x: float            # torso-lengths from body midline
    x_at_contact: float
    rise_time: float         # seconds from first sighting to apex
    px_per_m: float          # scale recovered from the arc's curvature
    n_points: int
    residual: float          # px RMS of the parabola fit; sanity check
    rejected: str = ""


# The hand comes towards the net on its way up to the ball. Not after contact:
# at full reach it is already crossing back over the body.
UPSWING_S = 0.12


def netward(serves: list[tuple], right_handed: bool = True) -> int:
    """Which way the net is in a side view: +1 to the right of the picture, -1
    to the left, 0 when the serves do not agree. `serves` is (track, contact
    frame) for each one. The phone's `Toss.netward` is the same.
    """
    hand = pose.R_WRIST if right_handed else pose.L_WRIST
    went = []
    for tr, contact in serves:
        i = contact - tr.start_frame
        j = i - int(np.rint(UPSWING_S * tr.fps))
        if j >= 0 and i < tr.n_frames:
            went.append(float(tr.xy[i, hand, 0] - tr.xy[j, hand, 0]))
    right, left = sum(d > 0 for d in went), sum(d < 0 for d in went)
    if right and right >= 3 * left:
        return 1
    if left and left >= 3 * right:
        return -1
    return 0


def frames_for(info: VideoInfo, start_frame: int, n_frames: int, work_dir,
               crop: tuple[int, int, int, int] | None = None
               ) -> dict[int, Path]:
    """Extract the window once, so both detectors read the same pixels.

    Passing the result to `detect` and `detect_colour` is what makes running
    both affordable: the ffmpeg decode is the cost, and the second detector
    is then a few milliseconds of OpenCV per frame.
    """
    return extract_range(info, start_frame, n_frames, work_dir,
                         prefix="t_", quality=1, crop=crop)


def detect(info: VideoInfo, start_frame: int, n_frames: int, work_dir,
           search_below: int, crop: tuple[int, int, int, int] | None = None,
           written: dict[int, Path] | None = None) -> BallTrack:
    """Find ball-like moving blobs above `search_below` (a pixel row).

    `search_below` should sit at the fence line: everything under it is court,
    hopper and loose balls, which are far more numerous than the one ball we
    want and are mostly static anyway.

    What moved is what differs from the picture before AND from the one after.
    Against the picture before alone, a ball that travels more than its own
    width shows twice, where it is and where it was, and the rounder of the two
    was half the time the old one: half a picture late on average, which put
    the toss 6 to 8 cm too low at 25 fps. Drawn on real court footage, 84 tosses
    of known height: 75 read to within 5 cm this way, 22 the old way.
    """
    import cv2

    if written is None:
        written = frames_for(info, start_frame, n_frames, work_dir, crop)
    keys = sorted(written)
    frames, xs, ys = [], [], []
    grays: list[tuple[int, np.ndarray]] = []

    for f in keys:
        img = cv2.imread(str(written[f]))
        if img is None:
            continue
        grays.append((f, cv2.cvtColor(img[:search_below, :],
                                      cv2.COLOR_BGR2GRAY).astype(np.int16)))

        if len(grays) == 3:
            (_, before), (at, now), (_, after) = grays
            # Prefer the roundest candidate, not the largest: the racket
            # and arm also move up here and are bigger but elongated.
            best = max(_movers(before, now, after), default=None,
                       key=lambda m: m[0])
            if best is not None:
                frames.append(at)
                xs.append(best[1])
                ys.append(best[2])
            grays.pop(0)

    return BallTrack(np.array(frames), np.array(xs), np.array(ys))


def _movers(before: np.ndarray, now: np.ndarray, after: np.ndarray
            ) -> list[tuple[float, float, float]]:
    """(roundness, x, y) of each ball-sized thing in `now` and in neither other."""
    import cv2

    diff = np.minimum(np.abs(now - before), np.abs(after - now)).astype(np.uint8)
    _, th = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA < area < MAX_AREA):
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 2 or area / (np.pi * r * r) < MIN_CIRCULARITY:
            continue
        out.append((area / (np.pi * r * r), cx, cy))
    return out


# Things a picture may offer as the ball, by each way of looking. Leaves in the
# sun give hundreds, and the ball is among the roundest and biggest of them.
MAX_SIGHTINGS = 12


def sightings(written: dict[int, Path], search_below: int
              ) -> dict[int, np.ndarray]:
    """Frame -> the (x, y) of everything in it that may be the ball.

    `detect` and `detect_colour` each settle on one a picture before anyone has
    asked where the ball could have been. `timing.toss_end` does ask, so it is
    given them all.
    """
    import cv2

    found: dict[int, list] = {}
    grays: list[tuple[int, np.ndarray]] = []
    for f in sorted(written):
        img = cv2.imread(str(written[f]))
        if img is None:
            continue
        img = img[:search_below, :]
        mask = cv2.morphologyEx(
            cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), BALL_LO, BALL_HI),
            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        found[f] = [(area * min(w, h) / max(w, h), x, y)
                    for x, y, w, h, area in _blobs(mask)]
        found[f] = sorted(found[f], reverse=True)[:MAX_SIGHTINGS]
        grays.append((f, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)))
        if len(grays) == 3:
            found[grays[1][0]] += sorted(
                _movers(*(g for _, g in grays)), reverse=True)[:MAX_SIGHTINGS]
            grays.pop(0)
    return {f: np.array([(x, y) for _, x, y in c]).reshape(-1, 2)
            for f, c in found.items()}


def detect_colour(info: VideoInfo, start_frame: int, n_frames: int, work_dir,
                  search_below: int,
                  crop: tuple[int, int, int, int] | None = None,
                  written: dict[int, Path] | None = None,
                  ignore_still: bool = False) -> BallTrack:
    """The same contract as `detect`, finding the ball by hue instead.

    Two differences from motion differencing matter, and both are why this
    rescues the rear sessions:

    - It needs no previous frame, so it answers on the first frame of the
      window and on both sides of the apex. Motion differencing goes blind
      exactly at the apex, where the ball's vertical speed passes through zero
      -- the failure `_reject_outliers` exists to repair after the fact.
    - It does not care what else is moving. The rear camera looks down the
      court, so the far fence, the net and passing players are all in the
      frame above the shoulder line and all move.

    What it needs in exchange is saturation, which floodlit footage does not
    leave on a ball travelling fast enough to smear.
    """
    if written is None:
        written = frames_for(info, start_frame, n_frames, work_dir, crop)
    plain, moving = detect_colour_both(written, search_below)
    return moving if ignore_still else plain


def detect_colour_both(written: dict[int, Path], search_below: int
                       ) -> tuple[BallTrack, BallTrack]:
    """(every yellow blob considered, the ones that sit still left out).

    One pass over the pixels for both, because `toss.py` now wants both on
    every serve and reading the frames is the cost.
    """
    import cv2

    # Every candidate in every frame first, so blobs that sit still can be
    # recognised before any frame commits to its best one.
    cands: list[tuple[int, float, float, float]] = []    # frame, x, y, score
    for f in sorted(written):
        img = cv2.imread(str(written[f]))
        if img is None:
            continue
        hsv = cv2.cvtColor(img[:search_below, :], cv2.COLOR_BGR2HSV)
        mask = cv2.morphologyEx(cv2.inRange(hsv, BALL_LO, BALL_HI),
                                cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Round first, then big: the same preference `detect` applies, for
        # the same reason. A yellow shirt or a stack of balls in the
        # hopper is large and not round.
        cands += [(f, x, y, area * min(w, h) / max(w, h))
                  for x, y, w, h, area in _blobs(mask)]

    still = _stationary(cands, len(written))
    return (_best_per_frame(cands),
            _best_per_frame([c for c, s_ in zip(cands, still) if not s_]))


def _blobs(mask: np.ndarray):
    """(x, y, width, height, area) of each ball-sized blob in a mask."""
    import cv2

    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if MIN_AREA < area < MAX_AREA and w and h:
            yield float(centroids[i][0]), float(centroids[i][1]), w, h, area


def _best_per_frame(cands: list[tuple[int, float, float, float]]) -> BallTrack:
    """The highest-scoring candidate of each frame, as a track."""
    best: dict[int, tuple[float, float, float]] = {}
    for f, x, y, score in cands:
        if f not in best or score > best[f][0]:
            best[f] = (score, x, y)
    frames = sorted(best)
    return BallTrack(np.array(frames), np.array([best[f][1] for f in frames]),
                     np.array([best[f][2] for f in frames]))


# Floodlit footage: the ball is a grey streak on a black sky, so it has neither
# the hue `detect_colour` wants nor the roundness `detect` wants. It is still
# far brighter than what is behind it.
#
# OPT-IN (`toss.py --bright`). The numbers are a starting point, not a
# calibration: run it with --dry-run on your own night sessions before
# believing them.
NIGHT_MAX_V = 70.0
BRIGHT_ABOVE_SKY = 60.0


def detect_bright(written: dict[int, Path], search_below: int) -> BallTrack:
    """Small bright blobs that move, on a dark sky. Nothing by day."""
    import cv2

    planes = {}
    for f in sorted(written):
        img = cv2.imread(str(written[f]))
        if img is not None:
            planes[f] = img[:search_below, :].max(axis=2)
    if not planes:
        return BallTrack(np.array([]), np.array([]), np.array([]))
    sky = float(np.median([np.median(v) for v in planes.values()]))
    if sky > NIGHT_MAX_V:
        return BallTrack(np.array([]), np.array([]), np.array([]))
    cands = []
    for f, v in planes.items():
        mask = cv2.morphologyEx(
            (v > sky + BRIGHT_ABOVE_SKY).astype(np.uint8) * 255,
            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # No roundness in the score: the streak is the ball.
        cands += [(f, x, y, float(area)) for x, y, _, _, area in _blobs(mask)]
    still = _stationary(cands, len(planes))
    return _best_per_frame([c for c, s_ in zip(cands, still) if not s_])


# A yellow blob within STATIC_PX of one spot in at least STATIC_FRAC of a
# window's frames is not the toss. **Never the first choice**, because applied
# to a whole session it helps some and hurts others:
#   - finds the true arc on the public side sample, where a ball lying behind
#     the player was chosen in all 43 frames;
#   - on the public rear sample it let top-edge flicker win a 6-point arc;
#   - `toss.py --ignore-still` still forces it on for a whole session, to
#     measure with.
STATIC_PX = 4.0
STATIC_FRAC = 0.5
STATIC_MIN_FRAMES = 10


def _stationary(cands: list[tuple[int, float, float, float]],
                n_frames: int) -> np.ndarray:
    """Which (frame, x, y, score) candidates sit still across the window."""
    if not cands or n_frames < STATIC_MIN_FRAMES:
        return np.zeros(len(cands), bool)
    a = np.array([(c[0], c[1], c[2]) for c in cands], np.float64)
    out = np.zeros(len(a), bool)
    need = STATIC_FRAC * n_frames
    for i in range(len(a)):
        near = np.hypot(a[:, 1] - a[i, 1], a[:, 2] - a[i, 2]) <= STATIC_PX
        out[i] = len(np.unique(a[near, 0])) >= need
    return out


# How far off the seed arc a detection may sit and still be re-admitted, in
# pixels. The ball is ~12 px across on this footage, so this is a couple of
# diameters; what it has to exclude -- the racket and hitting arm, which also
# move above the shoulder line -- sits 300-400 px away, so the bound is not
# delicate. Too tight and the far half of the arc is refused over fit drift;
# too loose and the arm is admitted and the parabola is dragged.
ARC_TOL = 25.0

# How far off the seed's own x a point may sit and still be counted part of
# it, as a multiple of the seed's median absolute deviation, with a floor in
# pixels. Expressed against the seed's own spread rather than as a fixed
# distance because how far the ball travels horizontally is a property of the
# view: side-on it barely moves, from the rear it genuinely crosses the frame,
# and that is the axis the rear camera is there to measure. A rear arc with a
# real 100 px drift has a MAD of ~25 px and nothing is trimmed; a side arc
# standing still in x has a MAD of 2 px and the floor is what decides.
SEED_X_MAD, SEED_X_FLOOR = 6.0, 30.0


def _clean_seed(track: BallTrack, keep: np.ndarray) -> np.ndarray:
    """The seed run with anything not on its own trajectory left out.

    **One such point is enough to lose the whole serve**, because the seed is
    what the across-the-apex growth extrapolates from. A single
    fixture near contact can move the seed's apex by frames, or curve the seed the
    wrong way, which reads as not-a-toss-arc and skips the growth entirely.

    Do not "solve" this by deleting stationary detections instead. It is the
    obvious fix -- the fixtures are scenery and a ball in flight cannot sit at
    one pixel -- and it was tried: drop any cluster of 3+ detections within 10
    px spanning 20+ frames with a gap in it. The distinguishing feature is not
    where a blob sits, it is whether it lies on the arc, which is what the
    growth test already asks.
    """
    if len(keep) < 4:
        return keep
    xs = track.x[keep]
    med = float(np.median(xs))
    mad = float(np.median(np.abs(xs - med))) or 1.0
    clean = keep[np.abs(xs - med) <= max(SEED_X_MAD * mad, SEED_X_FLOOR)]
    return clean if len(clean) >= 4 else keep


# How far the ball may move between sightings before the run is split. **Pixels
# per SECOND, not per frame**: the ball covers half the pixels per frame at 60 fps
# that it does at 30, so a per-frame limit would let it move twice as fast there.
# How high the value should be is a separate question: a gate calibrated on the
# sample it selects will confirm itself.
MAX_STEP_PX_PER_S = 1800.0

# How far outside the observed sightings the fitted apex may fall, in frames,
# and only when the scale is pinned (a free fit must not extrapolate at all).
#
# It hardly ever binds: colour sees the ball straight through the apex, and an
# arc that spans its own apex has nothing to extrapolate.
APEX_SLACK_FRAMES = 5.0


def _reject_outliers(track: BallTrack, fps: float = 30.0,
                     max_step_px_per_s: float = MAX_STEP_PX_PER_S) -> BallTrack:
    """Keep the longest plausible run, then re-admit points on the same arc.

    A single spurious blob (a bird, fence flex, a compression artefact) would
    otherwise drag the parabola fit badly.

    The re-admission is there because **the toss arc is routinely cut in two
    at its own apex, and the longest run is then only half of it.** Detection
    is frame differencing, which needs motion, and at the apex the ball's
    vertical speed passes through zero: it goes undetectable for several
    frames while the racket and hitting arm still produce blobs in the same
    rows. Those interlopers are a 400 px step, so the run splits there.

    `fps` is what converts `MAX_STEP_PX_PER_S` into a per-frame step; see that
    constant for why the threshold is a speed. The default of 30 is there so
    the synthetic tests can call this the way they always have, not because
    30 fps is a sensible fallback -- every real caller has an fps and passes it.
    """
    if track.n < 3:
        return track

    max_step = max_step_px_per_s / fps
    runs, current = [], [0]
    for i in range(1, track.n):
        step = np.hypot(track.x[i] - track.x[i - 1], track.y[i] - track.y[i - 1])
        gap = track.frames[i] - track.frames[i - 1]
        if step <= max_step * max(1, gap):
            current.append(i)
        else:
            runs.append(current)
            current = [i]
    runs.append(current)

    keep = np.array(max(runs, key=len))

    # The seed is contiguous but NOT clean -- see _clean_seed -- so its own
    # junk comes out before it is fitted or returned.
    keep = _clean_seed(track, keep)

    # Grow the seed across the apex gap. Free flight means the whole toss is
    # one parabola, so a detection the seed did not reach belongs to the same
    # arc exactly when it lies on the seed's curve. Fit from the seed alone,
    # then re-admit on residual.
    #
    # Gated on the apex actually falling OUTSIDE the seed, which is the only
    # situation this exists to repair -- a seed that already spans its own apex
    # needs nothing and has everything to lose.
    if len(keep) >= 4:
        f_seed, y_seed = track.frames[keep], track.y[keep]
        coef = np.polyfit(f_seed, y_seed, 2)
        apex_f = -coef[1] / (2 * coef[0]) if coef[0] > 0 else None
        if apex_f is not None and not (f_seed.min() <= apex_f <= f_seed.max()):
            grown = np.nonzero(
                np.abs(np.polyval(coef, track.frames) - track.y) <= ARC_TOL)[0]
            if len(grown) > len(keep):
                keep = grown

    return BallTrack(track.frames[keep], track.x[keep], track.y[keep])


def _fit_parabola(f: np.ndarray, y: np.ndarray, fixed_a: float | None,
                  trims: int = 2, sigma: float = 2.5):
    """Least-squares parabola with iterative outlier trimming.

    Returns (coefficients, indices of surviving points) so callers can trim
    the paired x-series to match.

    `fixed_a` pins the quadratic term. The pixel scale is a property of the
    camera, not of any one serve, so once it is known from the video as a
    whole each arc has only two free parameters left -- which is what lets a
    short or partly-occluded arc still resolve.
    """
    idx = np.arange(len(f))
    for _ in range(trims + 1):
        if len(idx) < (4 if fixed_a is None else 3):
            return None, idx
        ff, yy = f[idx], y[idx]
        if fixed_a is None:
            coef = np.polyfit(ff, yy, 2)
        else:
            b, c = np.polyfit(ff, yy - fixed_a * ff ** 2, 1)
            coef = np.array([fixed_a, b, c])

        resid = yy - np.polyval(coef, ff)
        s = float(resid.std())
        if s < 1e-6:
            return coef, idx
        keep = np.abs(resid) <= sigma * s
        if keep.all():
            return coef, idx
        idx = idx[keep]
    return coef, idx


def measure(track: BallTrack, serve_index: int, contact_frame: int,
            fps: float, torso: float, midline_x: float,
            fixed_px_per_m: float | None = None) -> TossMeasurement:
    """Fit the toss arc and express it in torso-relative and absolute terms.

    A parabola is the right model -- the ball is in free flight -- and fitting
    it recovers the apex to sub-frame precision, which matters at 30 fps where
    the true apex almost never lands on a sampled frame.

    Height is measured against the ball's *own* position at contact, taken
    from the same fit. Measuring against the wrist instead inflates every
    reading by a racket length, since the ball is struck roughly 0.9 m above
    the hand.
    """
    blank = TossMeasurement(serve_index, np.nan, np.nan, np.nan, np.nan,
                            np.nan, np.nan, np.nan, track.n, np.nan)

    pre = track.frames <= contact_frame - 1     # exclude the contact frame:
    f = track.frames[pre]                       # the hand/racket sits there
    x, y = track.x[pre], track.y[pre]
    if len(f) < 5:
        blank.rejected = f"too-few-points({len(f)})"
        return blank

    # y grows downward, so gravity makes this open upward: apex = minimum.
    fixed_a = (None if fixed_px_per_m is None
               else fixed_px_per_m * GRAVITY / (2 * fps ** 2))
    coef, keep = _fit_parabola(f, y, fixed_a)
    if coef is None or coef[0] <= 0:
        blank.rejected = "not-a-toss-arc"
        return blank
    f, x, y = f[keep], x[keep], y[keep]
    if len(f) < 5:
        blank.rejected = f"too-few-inliers({len(f)})"
        return blank

    resid = float(np.sqrt(np.mean((np.polyval(coef, f) - y) ** 2)))
    apex_f = -coef[1] / (2 * coef[0])
    apex_y = float(np.polyval(coef, apex_f))

    # Apex must lie close to the observed span. Free fits must not extrapolate
    # at all -- that is how a partial arc produces a confident, wrong answer --
    # but with the scale pinned the curve has only two free parameters, so a
    # few frames beyond the last sighting is well determined.
    slack = 0.0 if fixed_px_per_m is None else APEX_SLACK_FRAMES
    if not (f.min() - slack <= apex_f <= f.max() + slack):
        blank.residual = resid
        # Still rising when it was last seen, at the top edge: the toss went
        # out of the picture. No height can come from that, but the curvature
        # of the rise is gravity all the same, so the scale is kept for
        # `session_scale` to fall back on. See LEFT_FRAME_PX. Out of the
        # picture means the curve's own apex is above row 0, or the last
        # sighting is at the edge.
        #
        # But the curve alone is not enough either: an apex above row 0 from a
        # ball last seen mid-picture is a tracking loss. See LEFT_FRAME_TRAVEL.
        last_y = float(y[np.argmax(f)])
        rising = 2 * coef[0] * (apex_f - f.max())          # px per frame, up
        near = max(LEFT_FRAME_NEAR_PX, LEFT_FRAME_TRAVEL * rising)
        if (apex_f > f.max()
                and (last_y <= LEFT_FRAME_PX or (apex_y < 0 and last_y <= near))
                and len(f) >= MIN_RISE_POINTS and resid <= MAX_RESIDUAL_PX):
            blank.rejected = "left-frame-top"
            scale = float(2 * coef[0] * fps ** 2 / GRAVITY)
            if 20 < scale < 4000:
                blank.px_per_m = scale
            return blank
        blank.rejected = "apex-extrapolated"
        return blank

    px_per_m = float(2 * coef[0] * fps ** 2 / GRAVITY)
    if not (20 < px_per_m < 4000):
        blank.rejected = f"implausible-scale({px_per_m:.0f}px/m)"
        blank.residual = resid
        return blank

    if resid > MAX_RESIDUAL_PX:
        blank.rejected = f"poor-fit({resid:.0f}px)"
        blank.residual = resid
        return blank

    y_at_contact = float(np.polyval(coef, contact_frame))
    xc = np.polyfit(f, x, 1)
    apex_x = float(np.polyval(xc, apex_f))
    x_at_contact = float(np.polyval(xc, contact_frame))
    rise_px = y_at_contact - apex_y
    apex_m = rise_px / px_per_m
    if not (MIN_APEX_M < apex_m < MAX_APEX_M):
        blank.rejected = f"implausible-height({apex_m:.1f}m)"
        blank.residual = resid
        return blank
    if apex_f < f.min():
        blank.rejected = "apex-before-first-sighting"
        blank.residual = resid
        return blank

    return TossMeasurement(
        serve_index=serve_index,
        apex_frame=float(apex_f),
        apex_height=float(rise_px / torso),
        apex_height_m=float(apex_m),
        apex_x=float((apex_x - midline_x) / torso),
        x_at_contact=float((x_at_contact - midline_x) / torso),
        rise_time=float((apex_f - f.min()) / fps),
        px_per_m=px_per_m,
        n_points=len(f),
        residual=resid,
    )


# A toss found by a detector that is only filling in has to fall like one: its
# own free curvature within this fraction of the session's scale. Pinning the
# scale cannot ask that -- a short track that barely moves fits a pinned
# parabola to a few pixels and comes out as a plausible height. A third is
# roughly the width of PLAUSIBLE_TORSO_M around a real session, and ten clean
# sightings settle curvature to well inside it.
FILL_SCALE_TOL = 0.35


def own_scale(track: BallTrack, contact_frame: int, fps: float) -> float | None:
    """The px/m this one track falls at, fitted freely; None when too short."""
    pre = track.frames <= contact_frame - 1
    f, y = track.frames[pre], track.y[pre]
    if len(f) < MIN_RISE_POINTS:
        return None
    coef, _ = _fit_parabola(f, y, None)
    return None if coef is None else float(2 * coef[0] * fps ** 2 / GRAVITY)


def falls_at(track: BallTrack, contact_frame: int, fps: float,
             px_per_m: float) -> bool:
    """Does this track, fitted freely, accelerate at the session's gravity?"""
    own = own_scale(track, contact_frame, fps)
    return own is not None and bool(abs(own / px_per_m - 1) <= FILL_SCALE_TOL)


# The two detectors every session's numbers came from, in order of preference.
INCUMBENTS = ("motion", "colour")


@dataclass
class Resolved:
    results: list[TossMeasurement]
    detectors: dict[int, str]
    scale: float | None
    source: str
    notes: list[str]
    by_height: bool = False      # `scale` is the player's height, not the toss


def first_measured(per_detector: list[tuple[str, list[TossMeasurement]]]
                   ) -> tuple[list[TossMeasurement], dict[int, str]]:
    """Per serve, the first detector's measurement that stands, and its name."""
    out, who = [], {}
    for row in zip(*(ms for _, ms in per_detector)):
        hit = next((k for k, m in enumerate(row) if not m.rejected), None)
        m = row[hit or 0]
        out.append(m)
        who[m.serve_index] = "" if hit is None else per_detector[hit][0]
    return out, who


def resolve(detections: list[tuple], fps: float, torsos: list[float],
            slowed: float = 1.0, body_scale: float | None = None) -> Resolved:
    """Every serve's toss from every detector's track, at one session scale.

    `detections` holds (tracks by detector name, serve, contact, torso,
    midline). `INCUMBENTS` are measured exactly as they always were. Any other
    detector is a filler and can only do two things:

    - **fill in** a serve the incumbents lost, when their own scale rests on
      three clean arcs and passes the torso check. Nothing they measured moves.
    - **rescue** a session whose incumbents have no such scale, when the
      filler's own arcs give one that does pass and the session ends up with
      more tosses than it had. Then every track, the incumbents' included, has
      to fall at the new scale (`falls_at`), since what set the old one was
      not a toss.

    Neither happens on slowed footage, where gravity gives no scale at all.

    `body_scale` is px/m by the player's height (tennis/stature.py), when they
    gave one. It then judges every scale in place of the torso, and is the
    session's scale when the tosses give none it can agree with. Not on slowed
    footage either: a metre would be right there and a second would not.
    """
    torso_px = float(np.median(torsos)) if torsos else float("nan")

    def believable(scale):
        return (stature.agree(scale, body_scale) if body_scale
                else scale_ok(torso_px, scale))

    notes: list[str] = []
    names = list(dict.fromkeys(n for d in detections for n in d[0]))
    base = [n for n in INCUMBENTS if n in names]
    fillers = [n for n in names if n not in INCUMBENTS]

    def fit(name, scale):
        return [measure(t[name], i, c, fps, tor, mid, fixed_px_per_m=scale)
                for t, i, c, tor, mid in detections]

    # Pass 1: free fits, to learn the camera's pixel scale. Pass 2: refit each
    # arc with that scale pinned. The scale is a property of the camera, so
    # measuring it once across all serves is far more robust than asking every
    # short arc to recover it alone.
    #
    # Both detectors feed pass 1, because the scale is the one number a
    # selection bias really hurts: it is set once and every serve's height in
    # metres is divided by it.
    def clean(ms):
        return [m.px_per_m for m in ms
                if not m.rejected and np.isfinite(m.px_per_m)]

    fits = [m for n in base for m in fit(n, None)]
    good = clean(fits)
    rise = [m.px_per_m for m in fits if m.rejected == "left-frame-top"]
    if good or slowed > 1.2:
        rise = []          # only for sessions with no clean arc, and never
                           # from slowed footage, which it cannot see
    scale, source = session_scale(good, rise)
    # A rise-only scale is new and rough, so unlike a clean-arc one it has to
    # pass the torso check before anything is allowed to divide by it. On the
    # public rear sample -- slowed footage -- it read 134 px/m, a 0.78 m torso.
    if scale and not good and torsos:
        why = (("" if believable(scale) else disagreement(scale, body_scale))
               if body_scale else scale_warning(torso_px, scale))
        if why:
            notes.append(f"scale from {source} refused: {why.split(' --')[0]}")
            scale = None

    def gated(name, at):
        return [m if m.rejected or falls_at(d[0][name], d[2], fps, at)
                else replace(m, rejected="not-falling-at-session-scale")
                for m, d in zip(fit(name, at), detections)]

    results, who = first_measured([(n, fit(n, scale)) for n in base])
    if not detections:
        return Resolved([], {}, scale, source, notes)
    n_base = sum(not m.rejected for m in results)

    if fillers and slowed <= 1.2:
        if len(good) >= 3 and believable(scale):
            per = [("", results)] + [(n, gated(n, scale)) for n in fillers]
            results, filled = first_measured(per)
            who = {i: n or who[i] for i, n in filled.items()}
        else:
            for name in fillers:
                own = clean(fit(name, None))
                at = float(np.median(own)) if len(own) >= 3 else None
                if not believable(at):
                    continue
                got, by = first_measured([(n, gated(n, at)) for n in base + fillers])
                n_got = sum(not m.rejected for m in got)
                if n_got <= n_base:
                    continue
                notes.append(f"rescued by {name}: {n_got} tosses against "
                             f"{n_base}, at a scale the torso agrees with")
                results, who, scale = got, by, at
                source, rise = f"{len(own)} clean arcs by {name}", []
                break

    # With no scale of its own a session is measured arc by arc, each at its own.
    kept = clean(results)
    now = scale or (float(np.median(kept)) if kept else None)
    by_height = bool(body_scale and slowed <= 1.2 and not believable(now))
    if by_height:
        if now:
            notes.append(f"toss scale of {now:.0f} px/m refused: "
                         f"{disagreement(now, body_scale)}")
        # Only a ball that falls at that scale is measured in it: pinned to a
        # curve that is not its own, it would come out at the wrong height.
        results, who = first_measured([
            (n, [m if m.rejected or stature.agree(
                    own_scale(d[0][n], d[2], fps), body_scale)
                 else replace(m, rejected="not-falling-at-session-scale")
                 for m, d in zip(fit(n, body_scale), detections)])
            for n in base + fillers])
        scale, source, rise = body_scale, "your height, good to about 8%", []

    # A rise's scale goes into toss.csv only when it became the session's
    # scale, because the readers fall back on those rows
    # (`scale_from_toss_csv`) and must not pick up one refused above.
    for m in results:
        if m.rejected == "left-frame-top" and not (scale and rise):
            m.px_per_m = float("nan")
    return Resolved(results, who, scale, source, notes, by_height)
