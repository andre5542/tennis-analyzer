"""The player's height as a second ruler, beside the falling ball.

Every metre in a session comes from how fast the toss falls (`ball.py`). When
that goes wrong, or the toss leaves the picture, nothing else says what a metre
is. Somebody whose height is known does: they are standing in the picture.

**Not nose to ankle.** That is what `PoseTrack.body_height` gives, and it
shrinks whenever the player bends the knees or leans over the ball, which is
most of a serve. Here the body is measured along itself, segment by segment
(trunk, the longer-looking leg, head), so a bent knee costs nothing. Over ten
public clips the first wanders by 10% while the player stays put and the second
by 5%. The idea, and adding segments up, come from Sports2D (THIRD_PARTY.md).

**What it is worth.** On 16 free flights of the ball (7 tosses, 9 bounces) by
one player in five public clips, each from another side, the two rulers agree
to 8%, one standard deviation, and to 14% at worst. What parts them is depth:
a ball half a metre nearer the camera than the player looks that much bigger.
Knowing the torso instead of the whole body does no better or worse there; what
the typed height adds is knowing whose body it is. `ball.PLAUSIBLE_TORSO_M` has
to let through every adult, and one height does not.

So the falling ball stays the ruler whenever it can be believed, because the
ball is what is being measured. The height checks it, and stands in for it.
Without a height nothing here runs and every number is what it was.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pose as P

# Standing height over the segments added up. From Pose2Sim's demo (BSD-3), one
# man filmed by four calibrated cameras: 1.588 m of segments in 3D, within 1%
# all through the walk, for a height of about 1.72 m, read off the same four
# views to 2 cm. What the segments miss is the top of the head and the sole. At
# this value the public player above comes out at 1.78 m.
HEIGHT_PER_BODY = 1.083

# The two rulers are called different past this ratio. Two and a half times
# their ordinary disagreement; none of the 16 flights reaches it.
TOLERANCE = 1.20

# A leg the model did not see is guessed, and a guess outside the picture looks
# like any other leg. The clips cut at the waist stay under 0.1 here and the
# whole bodies above 0.5.
MIN_LEG_VISIBILITY = 0.5

# Where the player is measured: from the toss leaving the hand to the hit, the
# same stretch the ball is looked for in, so both rulers lie at one distance.
BEFORE_S = 1.6
# Share of those pictures that must show a whole body.
MIN_SEEN = 0.3

# People this pipeline can be used on. Outside it is a typing mistake.
SHORTEST_M, TALLEST_M = 1.0, 2.3

FILE = "height.txt"
_EARS = (7, 8)
_LEGS = ((P.L_HIP, P.L_KNEE, P.L_ANKLE, 29), (P.R_HIP, P.R_KNEE, P.R_ANKLE, 30))


def body_length(track: P.PoseTrack) -> np.ndarray:
    """The body added up along its segments, per frame, in pixels; NaN unseen."""
    xy = track.xy.astype(float)

    def apart(a, b):
        return np.linalg.norm(a - b, axis=1)

    def middle(i, j):
        return (xy[:, i] + xy[:, j]) / 2

    shoulders = middle(P.L_SHOULDER, P.R_SHOULDER)
    trunk = apart(shoulders, middle(P.L_HIP, P.R_HIP))
    head = apart(shoulders, middle(*_EARS))
    legs = []
    for joints in _LEGS:
        leg = sum(apart(xy[:, a], xy[:, b]) for a, b in zip(joints, joints[1:]))
        seen = track.visibility[:, list(joints)].min(axis=1) >= MIN_LEG_VISIBILITY
        legs.append(np.where(seen, leg, np.nan))
    # The longer one: the other points towards the camera or away from it.
    return trunk + head + np.fmax(*legs)


def body_px(track: P.PoseTrack, contact: int) -> float:
    """One serve's body length in pixels, or NaN when it was not seen whole."""
    i = contact - track.start_frame
    lo = max(0, i - int(BEFORE_S * track.fps))
    b = body_length(track)[lo:i + 1]
    b = b[np.isfinite(b)]
    if not len(b) or len(b) < MIN_SEEN * (i + 1 - lo):
        return float("nan")
    return float(np.median(b))


def scale(bodies: list[float], height_m: float | None) -> float | None:
    """The session's px/m by the player's height, or None without one."""
    b = [v for v in bodies if np.isfinite(v)]
    if not height_m or not b:
        return None
    return float(np.median(b)) * HEIGHT_PER_BODY / height_m


def agree(a: float | None, b: float | None) -> bool:
    """Whether two scales could be the same one. False when either is missing."""
    if not a or not b or not np.isfinite(a) or not np.isfinite(b) or min(a, b) <= 0:
        return False
    return max(a, b) / min(a, b) <= TOLERANCE


def parse(text: str) -> float:
    """Metres from "1.78", "1,78", "178" or "178 cm"."""
    t = text.strip().lower().replace(",", ".")
    for unit in ("cm", "m"):
        t = t.removesuffix(unit).strip()
    v = float(t)
    v = v / 100 if v > 3 else v
    if not SHORTEST_M <= v <= TALLEST_M:
        raise ValueError(f"{text!r} is not a person's height")
    return round(v, 3)


def read(folder: str | Path) -> float | None:
    """The height kept in `folder`, or None. `output/<stem>/` holds a session's."""
    try:
        return parse((Path(folder) / FILE).read_text())
    except (OSError, ValueError):
        return None


def write(folder: str | Path, height_m: float | None) -> None:
    """Keep `height_m` in `folder`; None forgets it. Untouched if unchanged,
    because toss.csv is redone whenever this file is newer."""
    path = Path(folder) / FILE
    if height_m is None:
        path.unlink(missing_ok=True)
    elif read(folder) != height_m:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{height_m:g}\n")
