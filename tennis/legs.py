"""Keep the left leg left and the right leg right while both feet are down.

MediaPipe's legs follow the shoulders. When a player turns into the ball without
leaving the ground, it turns the legs as well: it takes each for the other, and
because it smooths from picture to picture, both are drawn on top of each other
between the feet on the way there. That happens right at contact, in the picture
the hip-over-ankle number is read from.

A player who jumps really does turn, and then the legs do cross. What tells the
two apart is the ground: **two feet standing on it cannot both slide towards
each other.** One has to lift, or only one of them moves (a step, or the back
foot drawn up before the jump). So when both close in and neither rises:

- if both feet are seen where they stood again a moment later, they never left.
  The pictures between get the legs drawn from one sighting to the other, marked
  unseen (visibility 0), and if the two came back under each other's names, the
  names are put right for as long as they stand there.
- if not, nobody knows where the legs were. Those pictures have none, and the
  numbers that need one leave them out (`without_lost`).

Checked on public clips (samples.py), and on the same clips with the legs held
still under the turning body, 12 takes of them: there the model had a foot in the
wrong place in 62 of the 264 pictures up to 0.6 s after contact, and none is
left. In the jumping serves as filmed nothing is touched around contact.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import pose as P

# Left and right of each pair: hip, knee, ankle, heel, toes. A hip goes with its
# leg, or the thigh would run across the body.
PAIRS = ((P.L_HIP, P.R_HIP), (P.L_KNEE, P.R_KNEE), (P.L_ANKLE, P.R_ANKLE),
         (29, 30), (31, 32))
BELOW_HIP = [j for pair in PAIRS[1:] for j in pair]
ALL = [j for pair in PAIRS for j in pair]

# In body lengths (trunk and longer leg). Feet nearer than this are one behind
# the other for this camera, and say nothing when they meet.
APART = 0.10
# An ankle higher than this has left the ground: 6 cm on an adult. Landmarks on a
# standing foot wander by half of it; a jump passes it in two pictures.
LIFT = 0.035
# The feet have met when half of what was between them is gone, each having
# done at least this share of it.
NEAR, SHARE = 0.5, 0.2
# Where a foot stood, give or take this share of the distance between the two;
# and the last picture before it started to slide.
SPOT, STILL = 0.35, 0.15
# They have arrived when a picture brings them less than this much nearer.
SETTLED = 0.04
# How far back the feet were still apart, and how soon they have to be back.
LOOK_S, BACK_S = 0.25, 0.35
# Names put right stay so this long after the feet leave: the follow-through,
# which the knee bend is still read over. Not for good, or one mistake on the
# walk to the line would turn the whole serve after it.
HOLD_S = 0.5


def _body(xy: np.ndarray) -> float:
    def apart(a, b):
        return np.linalg.norm(a - b, axis=1)
    trunk = apart((xy[:, P.L_SHOULDER] + xy[:, P.R_SHOULDER]) / 2,
                  (xy[:, P.L_HIP] + xy[:, P.R_HIP]) / 2)
    leg = np.fmax(*(apart(xy[:, h], xy[:, k]) + apart(xy[:, k], xy[:, a])
                    for h, k, a in zip(*PAIRS[:3])))
    whole = (trunk + leg)[np.isfinite(trunk + leg)]
    return float(np.median(whole)) if len(whole) else float("nan")


def mend(track: P.PoseTrack) -> P.PoseTrack:
    """`track` with its legs told apart. The one given is left as it is."""
    xy, vis = track.xy.copy(), track.visibility.copy()
    body = _body(xy.astype(float))
    if not np.isfinite(body):
        return track
    n = len(xy)
    look, back, hold = (max(1, int(round(s * track.fps)))
                        for s in (LOOK_S, BACK_S, HOLD_S))
    left, right = xy[:, P.L_ANKLE], xy[:, P.R_ANKLE]      # views, not copies

    def slid(a: int, b: int) -> bool:
        """Both feet closed in on each other from `a` to `b`, on the ground."""
        was = float(right[a, 0]) - float(left[a, 0])
        now = float(right[b, 0]) - float(left[b, 0])
        if not np.isfinite(was + now) or abs(was) < APART * body or now / was > NEAR:
            return False
        if min((float(left[b, 0]) - float(left[a, 0])) / was,
               (float(right[a, 0]) - float(right[b, 0])) / was) < SHARE:
            return False
        rise = max(float(f[a, 1]) - float(np.nanmin(f[a:b + 1, 1])) for f in (left, right))
        return rise <= LIFT * body

    def rename(a: int, b: int) -> None:
        for l, r in PAIRS:
            xy[a:b, [l, r]] = xy[a:b, [r, l]]
            vis[a:b, [l, r]] = vis[a:b, [r, l]]

    until = 0                      # names are being put right up to here
    t = 1
    while t < n:
        from_ = [a for a in range(max(0, t - look), t) if slid(a, t)]
        if not from_:
            t += 1
            continue
        start = max(from_, key=lambda a: abs(float(right[a, 0]) - float(left[a, 0])))
        at_l, at_r = left[start].copy(), right[start].copy()
        between = float(np.linalg.norm(at_l - at_r))

        def off(i: int, a: np.ndarray, b: np.ndarray) -> float:
            return float(np.maximum(np.linalg.norm(left[i] - a),
                                    np.linalg.norm(right[i] - b))) / between

        def on(i: int, a: np.ndarray, b: np.ndarray, share: float) -> bool:
            return off(i, a, b) <= share

        last = max(i for i in range(start, t) if i == start or on(i, at_l, at_r, STILL))
        again = [i for i in range(t, min(n, t + back + 1))
                 if on(i, at_l, at_r, SPOT) or on(i, at_r, at_l, SPOT)]
        # The feet can be back a picture or two before the knees are.
        wide = float(xy[start, P.R_KNEE, 0] - xy[start, P.L_KNEE, 0])
        seen = next((i for i in again if (1 if on(i, at_l, at_r, SPOT) else -1) * float(
            xy[i, P.R_KNEE, 0] - xy[i, P.L_KNEE, 0]) * np.sign(wide) >= NEAR * abs(wide)),
            again[0] if again else None)
        if seen is None:
            end = t
            while end + 1 < n and slid(start, end + 1):
                end += 1
            xy[last + 1:end + 1, BELOW_HIP] = np.nan
            vis[last + 1:end + 1, BELOW_HIP] = 0
            t = end + 1
            continue
        now = (at_l, at_r) if on(seen, at_l, at_r, SPOT) else (at_r, at_l)
        # Nearly there is not there: wait for the feet to stop.
        while seen + 1 < n and off(seen + 1, *now) < off(seen, *now) - SETTLED:
            seen += 1
        if now[0] is at_r:
            if seen < until:       # the model took them back itself
                rename(seen, until)
                until = 0
            else:
                end = seen
                while end + 1 < n and (on(end + 1, at_r, at_l, SPOT)
                                       or not np.isfinite(left[end + 1, 0])):
                    end += 1
                until = min(n, end + 1 + hold)
                rename(seen, until)
        for i in range(last + 1, seen):
            k = (i - last) / (seen - last)
            xy[i, ALL] = xy[last, ALL] + (xy[seen, ALL] - xy[last, ALL]) * k
            vis[i, BELOW_HIP] = 0
        t = seen + 1
    return dataclasses.replace(track, xy=xy, visibility=vis)


def without_lost(smooth: np.ndarray, raw: np.ndarray, hip: int, *joints: int) -> None:
    """Take `joints` back out of `smooth`, in place, where the body was seen and
    they were not. `events._smooth` fills every gap, which is right for a picture
    the model missed and wrong for a leg that `mend` refused.
    """
    for j in joints:
        smooth[np.isfinite(raw[:, hip, 0]) & ~np.isfinite(raw[:, j, 0]), j] = np.nan
