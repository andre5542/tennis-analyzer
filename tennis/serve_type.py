"""Flag kick serves from follow-through direction.

The rule is the player's: a kick serve finishes with the racket out to the
hitting side, where flat and slice cross the body. That is a left/right
distinction, so it is only directly observable from behind -- from the side
the same motion is a depth change, foreshortened to almost nothing.

Sign convention, verified on this footage rather than assumed: standing behind
a right-handed server, the racket is visible on the image-right in every
contact frame, so image-right is the player's right. A positive
`wrist_x - midline_x` therefore means "finished to the hitting side" = kick.

From the SIDE the follow-through direction is unusable -- that motion is the
depth axis there -- but kick has a second signature the side view sees
perfectly: the whole serve happens further back. Toss further back, contact
further back, follow-through further back.

Flat vs slice is deliberately not attempted. They differ mainly in *lateral*
toss placement, which needs the rear view; one axis cannot separate three
classes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pose as P
from .events import ServeEvents
from .pose import PoseTrack

# Below this the finish is too near the midline to call either way. Serves in
# the band are reported as "unclear" rather than forced into a class.
DEADBAND = 0.15

# Side view: how far back the motion sits, as a z-score across the session.
# Wider than the rear deadband because it combines noisier proxies.
SIDE_DEADBAND = 0.35

# Rear view, session-relative. Same units as SIDE_DEADBAND -- a z-score, not
# torso lengths -- and the same value, because the signal is a single clean
# measurement rather than an average of proxies and does not need extra room.
REAR_SESSION_DEADBAND = 0.35

# Fewest serves worth z-scoring. Below this the session's own median is not a
# usable zero point and the absolute rule is the better of two bad options.
MIN_FOR_SESSION = 8


@dataclass
class ServeTypeCall:
    serve_index: int
    finish_x: float          # torso-lengths from midline; + = hitting side
    label: str               # 'kick' | 'flat-or-slice' | 'unclear'


def classify(track: PoseTrack, ev: ServeEvents, right_handed: bool = True,
             deadband: float = DEADBAND,
             flip: bool = False) -> ServeTypeCall | None:
    """Classify one serve from a rear-view track.

    `flip` inverts the sign, for footage shot from the opposite side or with a
    mirrored camera. Getting the sign wrong inverts every label, so it is
    exposed rather than buried.
    """
    if ev.rejected or "follow_through" not in ev.frames:
        return None

    i = ev.frames["follow_through"] - track.start_frame
    if not (0 <= i < track.n_frames):
        return None

    wrist_j = P.R_WRIST if right_handed else P.L_WRIST
    wrist = track.xy[i, wrist_j]
    hips = track.xy[i, [P.L_HIP, P.R_HIP]]
    shoulders = track.xy[i, [P.L_SHOULDER, P.R_SHOULDER]]

    if not np.isfinite(wrist).all():
        return None

    # The arm must have come down before its direction means anything. When
    # follow-through detection fires early the racket is still overhead, which
    # puts the wrist near the midline and produces a spurious "unclear" or
    # even a wrong call -- those frames were filling the middle of the
    # distribution and masking a genuinely bimodal signal.
    shoulder_y = float(np.nanmean(shoulders[:, 1]))
    if np.isfinite(shoulder_y) and wrist[1] < shoulder_y:
        return ServeTypeCall(track.serve_index, float("nan"), "arm-still-up")
    ref = np.concatenate([hips, shoulders])
    if not np.isfinite(ref).any():
        return None

    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 1:
        return None

    midline = float(np.nanmean(ref[:, 0]))
    dx = (wrist[0] - midline) / torso
    if not right_handed:
        dx = -dx
    if flip:
        dx = -dx

    if abs(dx) < deadband:
        label = "unclear"
    elif dx > 0:
        label = "kick"
    else:
        label = "flat-or-slice"

    return ServeTypeCall(track.serve_index, float(dx), label)


def classify_rear_session(
        calls: list[ServeTypeCall],
        deadband: float = REAR_SESSION_DEADBAND) -> dict[int, ServeTypeCall]:
    """Re-label a whole rear session against its own centre.

    `classify` above compares `finish_x` against a fixed DEADBAND of 0.15
    torso, which assumes the midline of the body is also the zero point of the
    measurement. From behind it moves with the camera.

    Moving DEADBAND would trade one camera position's systematic error for
    another's, so take the zero point from the session instead -- exactly what
    `classify_side` already does, and for the same reason.

    **What this cannot do** is label a session that really is all one type. A
    z-score always finds a top and a bottom, so a basket of nothing but kicks
    comes back with its shallowest ones called flat. That is the price of not
    having a fixed zero, it is shared with the side classifier, and it is why
    the report still invites correction rather than presenting these as fact.
    """
    if len(calls) < MIN_FOR_SESSION:
        return {c.serve_index: c for c in calls}

    x = np.array([c.finish_x for c in calls], float)
    sd = float(np.nanstd(x))
    z = (x - float(np.nanmedian(x))) / (sd if sd > 1e-9 else 1.0)

    out: dict[int, ServeTypeCall] = {}
    for c, zi in zip(calls, z):
        if not np.isfinite(zi) or abs(zi) < deadband:
            label = "unclear"
        else:
            label = "kick" if zi > 0 else "flat-or-slice"
        out[c.serve_index] = ServeTypeCall(c.serve_index, c.finish_x, label)
    return out


@dataclass
class SideEvidence:
    """Per-serve "backness" inputs for one side-on session."""
    serve_index: int
    contact_x: float          # hitting wrist vs hip at contact, torso units
    finish_x: float           # hitting wrist vs hip at follow-through
    toss_x: float | None      # toss apex forward/back, when tracked


def classify_side(evidence: list[SideEvidence],
                  deadband: float = SIDE_DEADBAND) -> dict[int, ServeTypeCall]:
    """Label a whole side-on session at once.

    Signals are averaged over whatever is available -- toss tracking succeeds
    on roughly three quarters of serves, and dropping the rest would be worse
    than scoring them on two signals instead of three.
    """
    if len(evidence) < 6:
        return {}

    def z(vals: list[float]) -> np.ndarray:
        a = np.asarray(vals, float)
        sd = float(np.nanstd(a))
        return (a - float(np.nanmedian(a))) / (sd if sd > 1e-9 else 1.0)

    zc = z([e.contact_x for e in evidence])
    zf = z([e.finish_x for e in evidence])
    have_toss = [e.toss_x for e in evidence if e.toss_x is not None]
    zt = None
    if len(have_toss) >= 6:
        filled = [e.toss_x if e.toss_x is not None else np.nan for e in evidence]
        zt = z(filled)

    out: dict[int, ServeTypeCall] = {}
    for i, e in enumerate(evidence):
        parts = [zc[i], zf[i]]
        if zt is not None and np.isfinite(zt[i]):
            parts.append(zt[i])
        score = float(np.nanmean(parts))

        # Negative score == further back == kick.
        if abs(score) < deadband:
            label = "unclear"
        elif score < 0:
            label = "kick"
        else:
            label = "flat-or-slice"
        out[e.serve_index] = ServeTypeCall(e.serve_index, -score, label)
    return out
