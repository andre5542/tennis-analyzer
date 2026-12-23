"""Read a hand signal made after the serve, to label how it went.

Nothing in the pipeline knows whether a serve went in, which is why
`review.py` ranks mechanics rather than effectiveness and why the quality
weights are assumed rather than fitted. A gesture on camera closes that, with
no notebook and no post-processing.

Choosing the gesture is mostly a matter of ruling things out:

  - **Not thumbs up/down.** The pose model returns 33 body landmarks and no
    fingers. A hand model would be a second network, on a hand perhaps 40 px
    across. Not worth it.
  - **Not an arm held out sideways.** From the side camera, sideways points
    into the lens and foreshortens to nothing. Height is the only axis both
    cameras see well -- the same constraint that governs every other
    measurement here.
  - **Not a sound.** The obvious one is tapping the racket, but a court is full
    of similar pairs of sounds, and wrong labels poison exactly the fit this
    exists to enable.

That leaves raised arms, which cost nothing: the landmarks are already
computed.

The known false positive is a hand pushed through the hair, which clears the
nose as easily as a raised arm does. It is accepted rather than filtered; see
the note on arm extension below.

Three explicit signals, and silence means nothing at all:

    racket arm up        the serve went in
    both arms up         one you would want to reproduce
    tossing arm up       fault
    nothing              not recorded

Every state is signalled, so no inference is drawn from absence -- not per
serve and not across a session. That is the point: you mark the serves worth
marking and stop when you have enough, and a stretch of unmarked serves says
nothing except that you were not marking.

It also makes a missed detection cheap. A signal the tracker fails to see
costs one label; it never writes a wrong one. `outcomes.py --verbose` reports
near misses so the first session using them can be checked rather than
trusted.

The tossing arm carries the rarest label deliberately. It is the least
reliably tracked of the three -- from behind, and often while walking to the
next ball -- so the signal used least often is the one that can afford to be
missed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pose as P
from .pose import PoseTrack

# What each gesture means. Deliberately not "in" and "out": the most useful
# label is not whether a ball landed in, it is which serve you would want to
# reproduce, and that is a judgement only the player can make.
GOOD = "good"
EXCEPTIONAL = "exceptional"
FAULT = "fault"

# Seconds after contact to look. It starts after the recovery step, so the
# follow-through cannot be mistaken for a signal, and runs to the end of a
# window widened for this purpose.
#
# END is not longer because an aborted toss looks exactly like a signal and is
# not a serve; ending here drops most of those with no height or elbow test.
START, END = 1.0, 3.5

# Stop this long before the next serve's contact. The toss goes up roughly
# 1.0-1.2 s before contact and the arm is already rising before that, so 1.5 s
# clears it without eating much of a short gap.
NEXT_SERVE_GUARD = 1.5

# How long the arm must stay up.
HOLD = 0.20
HOLD_REAR = 0.15

# How far above the SHOULDER LINE the wrist must be, in torso lengths.
# Do not tighten it to drop a hand pushed through the hair: real signals sit as
# low as that.
MIN_RAISE = 0.30

# **The rear view needs its own number, and this is not tuning.** A raise is
# "wrist above shoulders, over torso", and every term of that is measured
# against the viewpoint -- the same reason this repo refuses to compare any
# other metric across angles.
#
# From behind, only the fault signal is reliably readable. No threshold
# recovers the others without swallowing the unsignalled serves too. Read a rear
# session's `good` count as a floor, never as a rate, and prefer the side
# camera for outcomes.
MIN_RAISE_REAR = 0.15

# Landmark confidence below which the arm is not being seen well enough to
# judge. From behind, a raised arm is clear; during the serve itself the
# tossing arm drops to ~0.27, which is why the window starts after it.
MIN_VISIBILITY = 0.5

# NOT tested: how straight the signalling arm is. If this is revisited, the elbow
# angle is the discriminator.


def hold_for(angle: str) -> float:
    """The hold this angle actually requires."""
    return HOLD_REAR if angle == "rear" else HOLD


def min_raise_for(angle: str) -> float:
    """The raise margin this angle actually requires, for the same reason."""
    return MIN_RAISE_REAR if angle == "rear" else MIN_RAISE


@dataclass
class Gesture:
    serve_index: int
    label: str = ""
    held_s: float = 0.0          # racket arm
    toss_held_s: float = 0.0
    both_held_s: float = 0.0
    closest_s: float = 0.0       # longest hold of any gesture, signalled or not
    rejected: str = ""


def _held(mask: np.ndarray) -> int:
    """Longest run of True."""
    best = run = 0
    for x in mask:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def read(track: PoseTrack, contact_frame: int,
         next_contact_frame: int | None = None,
         angle: str = "side", right_handed: bool = True) -> Gesture:
    """Which signal, if any, was given after this serve.

    The three signals are named for the *racket* arm and the *tossing* arm,
    not for left and right, so `right_handed` has to be passed through or the
    labels invert wholesale for a left-handed player -- every "in" read as a
    fault and every fault as an "in". This used to be hard-coded to
    `R_WRIST -> good`, `L_WRIST -> fault`, which was silent: a left-hander
    gets a full, plausible, exactly-wrong `outcomes.csv`, and the correlations
    fitted from it point the wrong way. Every other entry point in the repo
    already takes `--left-handed`; `outcomes.py` now does too.
    """
    g = Gesture(serve_index=track.serve_index)
    fps = track.fps
    i = contact_frame - track.start_frame
    lo = i + int(round(START * fps))
    hi = min(track.n_frames, i + int(round(END * fps)))
    if next_contact_frame is not None:
        hi = min(hi, i + int(round(
            ((next_contact_frame - contact_frame) / fps - NEXT_SERVE_GUARD)
            * fps)))
    need = max(3, int(round(hold_for(angle) * fps)))
    if hi - lo < need:
        g.rejected = "window-too-short"
        return g

    # Measured from the shoulder line, not the nose. Both are "is the hand over
    # the head" once the margin is set; the shoulders are simply the steadier
    # datum. That is a gap with nothing in it. Averaged by hand rather than
    # with nanmean, which warns on every frame where neither shoulder was found
    # -- routine from behind, where the far shoulder disappears behind the
    # body. The NaN it would return is the answer we want; only the noise is
    # unwanted.
    _sh = np.stack([track.xy[lo:hi, P.L_SHOULDER, 1],
                    track.xy[lo:hi, P.R_SHOULDER, 1]])
    _seen = np.isfinite(_sh).sum(axis=0)
    ref = np.where(_seen > 0,
                   np.nansum(_sh, axis=0) / np.maximum(_seen, 1), np.nan)

    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 1:
        g.rejected = "no-torso"
        return g
    margin = min_raise_for(angle) * torso

    def up(j: int) -> np.ndarray:
        w = track.xy[lo:hi, j]
        vis = track.visibility[lo:hi, j]
        return (np.isfinite(w[:, 1]) & np.isfinite(ref)
                & (vis > MIN_VISIBILITY) & (w[:, 1] < ref - margin))

    racket_j = P.R_WRIST if right_handed else P.L_WRIST
    toss_j = P.L_WRIST if right_handed else P.R_WRIST
    racket_arm, toss_arm = up(racket_j), up(toss_j)
    both_n = _held(racket_arm & toss_arm)
    racket_n, toss_n = _held(racket_arm), _held(toss_arm)
    g.both_held_s = both_n / fps
    g.held_s = racket_n / fps
    g.toss_held_s = toss_n / fps
    # Best near miss, for --verbose. Answers "did it see my signal" after a
    # session, which is the only way to learn whether these are being caught.
    g.closest_s = max(both_n, racket_n, toss_n) / fps

    # Both arms is checked first and wins outright. It is a superset of the
    # other two, so testing either single arm first would swallow every
    # exceptional serve into a lesser bucket.
    if both_n >= need:
        g.label = EXCEPTIONAL
    elif racket_n >= need:
        g.label = GOOD
    elif toss_n >= need:
        g.label = FAULT
    # Silence stays blank, here and everywhere. Nothing infers a result from
    # its absence.
    return g
