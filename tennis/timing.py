"""How long after the strike its sound sits in this video, read off the ball.

Contact is timed from the sound, and the sound is late: it has to travel to the
phone, and the file may place the two tracks apart as well. How late differs
from video to video, by more than a picture, so no constant is right for all.

The tossed ball settles it. In the air it can only follow one curve, and the
racket ends that curve: contact lies between the last picture with the ball on
it and the next. One serve says so to within a picture. Every serve of a video
shares one delay, though, and each strike falls elsewhere between two pictures,
so a dozen serves narrow it to a fraction of one.

Nothing here looks at the pose or at how the player swings, except to ask
whether the curve ended within reach of the hitting hand. A ball lost against
the leaves half way down ends its curve too, and that is not a strike.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRAVITY = 9.81

# What the sound is late by when the ball cannot say: about the time it takes to
# cross the 3 to 5 m a phone stands away. Not more. This was 2/30 s, to make up
# for a decoder's 48 ms of priming that the files phones write do not have, and
# it put contact two pictures early.
DEFAULT_S = 0.010

# How far from the sound contact is looked for: `EARLIEST_S` before it to
# `LATEST_S` after. One phone put its two tracks a sixth of a second apart, and
# which way round cannot be told from the file.
EARLIEST_S, LATEST_S = 0.40, 0.12
# The fall alone is about half a second, and the rise is on the same curve.
BEFORE_S = 1.1

# A torso in metres, in the desktop's unit (`PoseTrack.torso_length`), and how
# far a real one or the camera's angle may take the scale from it.
TORSO_M = 0.40
SCALE_RANGE = (0.6, 1.7)
CURVES = 6                  # curvatures tried across that range

TOL_M = 0.06                # off the curve, and still the ball on it
MIN_TOL_PX = 3.0
SEED_S = 0.08               # between the two sightings a curve is started from
MIN_ON_S = 0.16             # a curve is believed from this long of sightings
MIN_ON = 5
MAX_GAP_S = 0.05            # hidden this long behind an arm, it is still flying
MAX_DRIFT = 3.0             # m/s sideways; a toss drifts under 1
MAX_FALL = 7.0              # m/s, a toss of 2.5 m
RISING = 1.5                # m/s up at the end: still going up is not a strike
STILL_M, STILL_FRAC = 0.03, 0.4   # a ball on the fence, there in this many pictures
MIN_MOVE_M = 0.25           # up and down, over the flight that was seen
REACH_M = 1.15              # hand to ball: a racket, a ball and a picture's travel


@dataclass
class End:
    """Where one toss stopped: on its curve at `frame`, gone from it at the next."""
    frame: int
    n: int                  # pictures with the ball on the curve
    x: float
    y: float


def _on_curve(cx, cy, t, pts, tol):
    """(index of the nearest sighting or -1) for each frame of `pts`."""
    out = []
    for k, p in enumerate(pts):
        if not len(p):
            out.append(-1)
            continue
        d = np.hypot(p[:, 0] - np.polyval(cx, t[k]), p[:, 1] - np.polyval(cy, t[k]))
        i = int(np.argmin(d))
        out.append(i if d[i] <= tol else -1)
    return np.array(out)


def _moving(sightings: list[np.ndarray], px: float) -> list[np.ndarray]:
    """`sightings` without what stays in one place."""
    sightings = [np.asarray(p, float).reshape(-1, 2) for p in sightings]
    need = STILL_FRAC * len(sightings)

    def still(p):
        return sum(bool(len(q)) and bool((np.hypot(*(q - p).T) <= px).any())
                   for q in sightings) >= need
    return [p[[not still(one) for one in p]] if len(p) else p for p in sightings]


def toss_end(sightings: list[np.ndarray], first: int, fps: float,
             hand: np.ndarray, torso: float, height: int) -> End | None:
    """The last picture with the tossed ball on its curve, or None.

    `sightings[k]` are the (x, y) of everything that may be the ball in frame
    `first + k`; `hand` is the hitting wrist in the same frames.
    """
    n = len(sightings)
    ppm = torso / TORSO_M
    if n < MIN_ON or not np.isfinite(ppm) or ppm <= 0:
        return None
    t = np.arange(n, dtype=float)
    tol = max(MIN_TOL_PX, TOL_M * ppm)
    step = max(2, int(round(SEED_S * fps)))
    a_lo, a_hi = (GRAVITY * ppm * s / (2 * fps ** 2) for s in SCALE_RANGE)
    curves = np.geomspace(a_lo, a_hi, CURVES)

    sightings = _moving(sightings, max(MIN_TOL_PX, STILL_M * ppm))
    # Flat lists, so that a curve is held against every sighting at once.
    ks = np.repeat(np.arange(n), [len(p) for p in sightings])
    if len(ks) < MIN_ON:
        return None
    pts = np.concatenate(sightings)

    best = (0, None)
    for k in range(n - step):
        for p in sightings[k]:
            for q in sightings[k + step]:
                vx, vy = (q[0] - p[0]) / step, (q[1] - p[1]) / step
                if abs(vx) > MAX_DRIFT * ppm / fps or abs(vy) > MAX_FALL * ppm / fps:
                    continue
                dt = ks - k
                off_x = pts[:, 0] - p[0] - vx * dt
                near = np.abs(off_x) <= 2 * tol
                if len(np.unique(ks[near])) <= best[0]:
                    continue
                for a in curves:
                    # Through both sightings, whatever the curvature.
                    off_y = pts[near, 1] - p[1] - vy * dt[near] - a * dt[near] * (dt[near] - step)
                    on = np.hypot(off_x[near], off_y) <= 2 * tol
                    m = len(np.unique(ks[near][on]))
                    if m > best[0]:
                        best = (m, (np.array([vx, p[0] - vx * k]),
                                    np.array([a, vy - a * (2 * k + step),
                                              p[1] - vy * k + a * k * (k + step)])))
    if best[1] is None or best[0] < MIN_ON:
        return None

    cx, cy = best[1]
    on = _on_curve(cx, cy, t, sightings, 2 * tol)
    for _ in range(4):
        got = np.nonzero(on >= 0)[0]
        if len(got) < MIN_ON:
            return None
        xy = np.array([sightings[k][on[k]] for k in got])
        cx = np.polyfit(t[got], xy[:, 0], 1)
        cy = np.polyfit(t[got], xy[:, 1], 2)
        if not a_lo <= cy[0] <= a_hi:
            a = float(np.clip(cy[0], a_lo, a_hi))
            b, c = np.polyfit(t[got], xy[:, 1] - a * t[got] ** 2, 1)
            cy = np.array([a, b, c])
        on = _on_curve(cx, cy, t, sightings, tol)

    # One unbroken flight: walk out both ways from its middle, over short gaps.
    got = np.nonzero(on >= 0)[0]
    if len(got) < MIN_ON:
        return None
    top = np.polyval(cy, t) < 0                         # out of the picture, not hidden
    gap = max(1, int(round(MAX_GAP_S * fps)))
    runs, run = [], [got[0]]
    for a, b in zip(got, got[1:]):
        if np.count_nonzero(~top[a + 1:b]) > gap:
            runs.append(run)
            run = []
        run.append(b)
    runs.append(run)
    run = max(runs, key=len)
    if len(run) < max(MIN_ON, MIN_ON_S * fps):
        return None
    seen = np.polyval(cy, t[run])
    if seen.max() - seen.min() < MIN_MOVE_M * ppm:
        return None
    e = int(run[-1])
    x, y = float(np.polyval(cx, t[e])), float(np.polyval(cy, t[e]))
    # The window has to go on after it, or nothing says that the flight stopped.
    if e >= n - 1 - gap or not 0 <= y < height:
        return None
    if 2 * cy[0] * t[e] + cy[1] < -RISING * ppm / fps:
        return None
    if not np.isfinite(hand[e]).all() or np.hypot(x - hand[e, 0], y - hand[e, 1]) > REACH_M * ppm:
        return None
    return End(first + e, len(run), x, y)


@dataclass
class Delay:
    """Seconds from the strike to its sound, by the tracks' own clocks."""
    seconds: float
    serves: int = 0         # that agree on it; 0 when it is the usual one
    of: int = 0             # whose toss could be followed to its end


# One picture's worth of sightings is not proof. On this few serves the answer
# also has to be one that sound and an ordinary file can give.
FEW = 3
ORDINARY_S = (-0.03, 0.08)
SLACK = 0.15                # pictures: the sound itself is timed to a few ms


def agree(ends: list[tuple[float, int]], fps: float) -> Delay:
    """The delay most serves can share. `ends` holds (when the strike was heard,
    in pictures and parts of one, the last picture with the ball on its curve).

    A vote and not a mean: a ball lost early says a delay that is too long by any
    amount, and two serves that lost it do not lose it alike.
    """
    usual = Delay(DEFAULT_S, 0, len(ends))
    if not ends:
        return usual
    lo = np.array([a - e - 1 - SLACK for a, e in ends])
    hi = np.array([a - e + SLACK for a, e in ends])
    edges = np.unique(np.concatenate([lo, hi]))
    mid = (edges[1:] + edges[:-1]) / 2
    votes = ((lo <= mid[:, None]) & (mid[:, None] <= hi)).sum(axis=1)
    top = int(votes.max())
    # Of several as good, the shortest: losing the ball only ever adds to it.
    i = j = int(np.argmax(votes))
    while j + 1 < len(votes) and votes[j + 1] == top:
        j += 1
    a, b = edges[i] / fps, edges[j + 1] / fps
    if top >= FEW and 2 * top >= len(ends):
        return Delay((a + b) / 2, top, len(ends))
    # The usual delay, moved no further than these serves insist on.
    d = min(max(DEFAULT_S, a), b)
    if top == len(ends) and ORDINARY_S[0] <= d <= ORDINARY_S[1]:
        return Delay(d, top, len(ends))
    return usual


# Serves looked at for it. A dozen settle it to a few milliseconds, and each one
# costs a second and a half of decoding.
MAX_SERVES = 12


def measure(info, tracks: list, heard: dict[int, float], right_handed: bool,
            work: Path) -> Delay:
    """`agree` over the video's own serves: see `toss_ends`."""
    return agree(toss_ends(info, tracks, heard, right_handed, work), info.fps)


def toss_ends(info, tracks: list, heard: dict[int, float], right_handed: bool,
              work: Path) -> list[tuple[float, int]]:
    """What `agree` takes. `heard` is when each serve's sound came, in seconds
    of the video, by serve number; `tracks` are their poses."""
    from . import ball, events, pose

    rows = [t for t in tracks if t.serve_index in heard and t.detection_rate >= 0.7]
    if len(rows) > MAX_SERVES:
        rows = [rows[i] for i in
                np.linspace(0, len(rows) - 1, MAX_SERVES).round().astype(int)]
    wrist = pose.R_WRIST if right_handed else pose.L_WRIST
    ends = []
    for tr in rows:
        at = heard[tr.serve_index] * info.fps
        first = max(0, tr.start_frame, int(at - (EARLIEST_S + BEFORE_S) * info.fps))
        last = min(tr.start_frame + tr.n_frames, int(at + LATEST_S * info.fps) + 5)
        k = slice(first - tr.start_frame, last - tr.start_frame)
        low = np.nanmedian(tr.xy[k][:, [pose.L_SHOULDER, pose.R_SHOULDER], 1]) \
            if last - first > MIN_ON else np.nan
        if not np.isfinite(low) or low < 8:
            continue
        here = Path(work) / f"s{tr.serve_index:03d}"
        seen = ball.sightings(ball.frames_for(info, first, last - first, here), int(low))
        shutil.rmtree(here, ignore_errors=True)
        end = toss_end([seen.get(f, np.zeros((0, 2))) for f in range(first, last)],
                       first, info.fps, tr.xy[k][:, wrist],
                       float(np.nanmedian(tr.torso_length())) * events.gate_unit(),
                       info.height)
        if end:
            ends.append((at, end.frame))
    return ends


FILE = "timing.json"


def write(out_dir: Path, delay: Delay, audio_start: float) -> None:
    """`lag_s` is what comes off a time in serves.csv: those count from the
    first sound in the file, which is `audio_start` after the first picture.

    Only when the ball said so. A file that declares a late start is not to be
    trusted on it (`videoio.AUDIO_START_MAX`): the one checked by hand wanted
    contact earlier by about that much, not later.
    """
    (Path(out_dir) / FILE).write_text(json.dumps({
        "lag_s": round(delay.seconds - (audio_start if delay.serves else 0), 5),
        "sound_after_strike_s": round(delay.seconds, 5),
        "audio_start_s": round(audio_start, 5),
        "serves_that_agree": delay.serves, "serves_followed": delay.of}) + "\n")


def lag(out_dir: Path) -> float | None:
    try:
        return float(json.loads((Path(out_dir) / FILE).read_text())["lag_s"])
    except (OSError, ValueError, KeyError):
        return None
