"""Read each serve more than once, and say how far the readings disagree.

MediaPipe's tracker carries state from frame to frame, so the same pixels give
different landmarks when it starts on another frame. Mostly by nothing, and now
and then by a lot: on the public side sample, one reading of the elbow at the
drop in ten lands 20 degrees or more from the others.

So every accepted serve is read a second time, from a later first frame, and a
third time only when the first two disagree by more than `TOL`. The reading kept
is the one nearest the others, whole: its landmarks go into the serve's track,
so that every number, still and skeleton downstream comes from one reading.
What the readings of a session differ by is each number's margin.

Measured on 24 takes of that serve (zoom, framing, light and compression
changed, the player's movement identical), one standard deviation over takes:

                                 one reading    this
    elbow at the drop, deg           6.3         1.8
    arm at contact, deg              1.0         1.0
    deepest knee, deg                2.2         2.2

for 12% of serves read a third time.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .pose import PoseTrack

# What a reading is compared on: what pose alone measures, with the difference
# that is too much. In each metric's own units.
TOL = {
    "trophy_elbow_h": 0.08, "trophy_knee_ang": 8.0,
    "trophy_shoulder_tilt": 8.0, "trophy_toss_arm": 8.0,
    "drop_elbow_ang": 8.0, "contact_wrist_h": 0.08,
    "contact_elbow_ang": 8.0, "min_knee_ang": 8.0,
    "contact_x_lean": 0.08, "trophy_trunk_tilt": 8.0,
}
# One wild value must not decide between readings that agree on the rest.
MAX_VOTE = 2.0

# Where each extra reading opens, in seconds before contact, and where all of
# them close after it. `events.detect` looks 1.3 s back and the metrics 0.5 s
# on; what is left over is for the tracker and the smoothing to settle in.
OPENS_S = (2.1, 1.9)
CLOSES_S = 0.7


def window(contact: int, fps: float, k: int) -> tuple[int, int]:
    """(first frame, number of frames) of extra reading `k`, 0 or 1."""
    first = max(0, contact - int(OPENS_S[k] * fps))
    return first, contact + int(CLOSES_S * fps) - first


def disagree(a: dict[str, float], b: dict[str, float]) -> bool:
    return any(abs(a[k] - b[k]) > t for k, t in TOL.items()
               if k in a and k in b)


def central(readings: list[dict[str, float]]) -> int:
    """The reading nearest all the others; the earliest one on a tie."""
    def apart(a, b):
        # A number only one of the two has counts as apart, or the reading that
        # lost the most landmarks would be the nearest to everything.
        return sum(min(abs(a[k] - b[k]) / t, MAX_VOTE) if k in a and k in b
                   else float((k in a) != (k in b)) for k, t in TOL.items())
    total = [sum(apart(a, b) for b in readings) for a in readings]
    return int(np.argmin(total))


def splice(full: PoseTrack, part: PoseTrack) -> PoseTrack:
    """`full` with the frames `part` covers read as `part` read them."""
    xy, vis = full.xy.copy(), full.visibility.copy()
    lo = part.start_frame - full.start_frame
    a, b = max(0, lo), min(full.n_frames, lo + part.n_frames)
    if b > a:
        xy[a:b] = part.xy[a - lo:b - lo]
        vis[a:b] = part.visibility[a - lo:b - lo]
    return PoseTrack(full.serve_index, full.start_frame, full.fps, xy, vis,
                     full.roi)


def margins(per_serve: list[list[dict[str, float]]]) -> dict[str, float]:
    """How far one serve's number may sit from another reading of it, by metric.

    Two standard deviations of a reading, pooled over the session's serves:
    two or three readings of one serve are too few to say it of that serve.
    """
    out = {}
    for k in TOL:
        v = [np.var(x, ddof=1) for r in per_serve
             if len(x := [one[k] for one in r if k in one]) > 1]
        if v:
            out[k] = 2 * float(np.sqrt(np.mean(v)))
    return out


def write_csv(dest: Path, per_serve: dict[int, list[dict[str, float]]],
              kept: dict[int, int]) -> Path:
    """readings.csv: one row per reading, `kept` marking the one used."""
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["serve", "reading", "kept", *TOL])
        for serve in sorted(per_serve):
            for i, one in enumerate(per_serve[serve]):
                w.writerow([serve, i, int(i == kept[serve])]
                           + [round(one[k], 3) if k in one else "" for k in TOL])
    return dest


def read_csv(path: Path, serves=None) -> dict[str, float]:
    """`margins` of a readings.csv, over `serves` when given; {} without one."""
    if not path.exists():
        return {}
    by: dict[int, list[dict[str, float]]] = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            by.setdefault(int(r["serve"]), []).append(
                {k: float(r[k]) for k in TOL if r.get(k)})
    return margins([v for s, v in by.items() if serves is None or s in serves])
