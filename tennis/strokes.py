"""Find and classify groundstrokes in a rally against a wall.

The serve pipeline cannot be pointed at this footage. The sound here is
a rally with no quiet to cluster on, and cannot carry segmentation on its own.

So the roles swap. **Pose finds the shots and audio only times them**, which
is the opposite of pass1 and is the right way round for this footage: the
swing is unmistakable in the landmarks whether or not the microphone caught
the strike.

What one side-on camera can and cannot give here is the same constraint as
everywhere else in this repo. Side-on sees contact height and how far in
front of the body contact happened -- both in the image plane, both real.
It does not see how far across the body the ball was, and it never sees the
depth of the swing. Nothing below reports a number that needs the missing
axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from . import pose as P
from .pose import PoseTrack

FOREHAND, BACKHAND, SERVE = "forehand", "backhand", "serve"

# Hitting-wrist speed, in torso lengths per second, for a frame to be a shot
# candidate.
MIN_PEAK_SPEED = 6.0

# Shots closer together than this are one shot found twice.
MIN_GAP_S = 0.45

# Shoulder-to-hip is too short and too noisy frame by frame to divide a speed by,
# and a global constant is wrong because the player's apparent size changes. So
# scale comes from nose-to-ankle, which spans 4.6 torso lengths and
# therefore carries 4.6x less relative landmark noise, converted back into
# torso lengths so every number here means the same as it does elsewhere in
# the repo. Shoulder-to-hip is the fallback when the head or feet are out of
# frame.
BODY_PER_TORSO = 4.61        # measured on well-detected frames of this clip
TORSO_SMOOTH = 15
TORSO_CLIP = (0.5, 2.0)

MIN_VISIBILITY = 0.5

# A shot moves the hitting hand a long way. Ball pickups, adjusting a cap and
# walking back to position all produce wrist-speed peaks and none of them
# sweeps the hand this far.
MIN_SWING_TORSO = 1.5
SWING_WINDOW_S = 0.30

# The hand goes over the head on a serve and on nothing else. Same test and
# the same threshold as events.MIN_OVERHEAD_RISE, which was separated on
# measured data; see the note there.
SERVE_RISE = 0.70
SERVE_WINDOW = 0.25

# How long before contact to sample the backswing. The racket is furthest
# back roughly a third of a second before the strike; this only has to be
# early enough that forehand and backhand have not converged.
BACKSWING_S = 0.30

# Distance between the two wrists at backswing, in torso lengths, below which
# the hands are on the grip together: a two-handed backhand.
#
# This is the primary test because it is measured in the image plane, and the
# obvious alternative is not. Which side of the body the racket goes back on
# is the textbook difference between a forehand and a backhand, and from a
# side-on camera that is the depth axis -- invisible, the same limit that
# governs everything else here.
#
# Where the two features disagree the shot is flagged rather than silently resolved: with no ground-truth labels
# there is nothing to justify picking a winner.
#
# Two caveats, both real. This identifies a *two-handed* backhand -- a
# one-hander would read as a forehand, which is what the second feature is
# for. And the textbook difference between the strokes, which side of the body
# the racket goes back on, is the depth axis: invisible from a side-on camera,
# the same limit that governs every other measurement in this repo. Both
# features here are proxies for it, not the thing itself.
TWO_HANDED_TORSO = 1.18

# Contact height above the hip that a body can actually reach, in torso
# lengths.
CONTACT_H_RANGE = (-2.0, 3.5)

# Audio transient this close to the speed peak is taken as the strike. Wider
# than the true uncertainty so a missed transient is a missing timestamp
# rather than a wrong one.
SNAP_S = 0.12

# The transient is not the strike: it arrives late by AAC decoder priming plus
# acoustic travel, the same delay the serve pipeline subtracts per session.
AUDIO_OFFSET_S = 2 / 30.0

# When more than one transient falls inside SNAP_S, the nearest is not always
# the strike: the racket impact is the loudest thing in that window, and the
# quiet ones around it are the ball meeting the wall, a footfall, or the
# player's own recovery step.
#
# So the strongest wins, but only when it is this many times the nearest.
STRONGER_THAN_NEAREST = 2.0


@dataclass
class Shot:
    index: int
    contact: int                  # absolute frame
    kind: str = ""
    peak_speed: float = 0.0       # torso/s
    contact_h: float = float("nan")     # wrist above hip, torso lengths
    contact_reach: float = float("nan")  # wrist ahead of front ankle, torso
    backswing: int = -1           # absolute frame
    backswing_x: float = float("nan")   # wrist behind hip at backswing, torso
    hands_apart: float = float("nan")   # wrist separation at backswing, torso
    kind_agrees: bool = True            # the two classifiers concur
    audio_dt: float = float("nan")      # seconds from peak to the transient
    timed_by_audio: bool = False
    rejected: str = ""


def robust_torso(track: PoseTrack) -> np.ndarray:
    """Scale per frame, in torso lengths, from the longest baseline available."""
    short = track.torso_length()
    long = track.body_height() / BODY_PER_TORSO
    est = np.where(np.isfinite(long) & (long > 1), long, short)

    med = float(np.nanmedian(est))
    if not np.isfinite(med) or med <= 1:
        return np.full(track.n_frames, np.nan)
    filled = np.where(np.isfinite(est), est, med)
    filled = np.clip(filled, med * TORSO_CLIP[0], med * TORSO_CLIP[1])
    w = min(TORSO_SMOOTH, len(filled) - (len(filled) + 1) % 2)
    if w >= 5:
        filled = savgol_filter(filled, w, 2)
    return filled


# Joints without which nothing below can be computed at all.
KEY_JOINTS = (P.L_SHOULDER, P.R_SHOULDER, P.L_HIP, P.R_HIP)

# The head, needed to tell a serve from a groundstroke and to know the player
# is wholly in frame. So the nose is required and the ankles are not -- a shot
# with no visible feet is kept, and only its reach measurement goes missing.
HEAD_JOINTS = (P.NOSE,)


def _smooth(xy: np.ndarray) -> np.ndarray:
    idx = np.arange(len(xy))
    out = xy.astype(float).copy()
    for k in (0, 1):
        v = np.isfinite(out[:, k])
        if v.sum() < 9:
            return np.full_like(out, np.nan)
        out[:, k] = np.interp(idx, idx[v], out[v, k])
    return savgol_filter(out, 7, 2, axis=0)


class Rally:
    """Landmarks for a whole clip, prepared once and reused by every step."""

    def __init__(self, track: PoseTrack, right_handed: bool = True):
        self.track = track
        self.fps = track.fps
        self.rh = right_handed
        self.torso = robust_torso(track)

        j = P.R_WRIST if right_handed else P.L_WRIST
        self.wrist = _smooth(track.xy[:, j])
        self.other = _smooth(track.xy[:, P.L_WRIST if right_handed else P.R_WRIST])
        self.nose = _smooth(track.xy[:, P.NOSE])
        self.hip = (_smooth(track.xy[:, P.L_HIP])
                    + _smooth(track.xy[:, P.R_HIP])) / 2
        self.ankle_l = _smooth(track.xy[:, P.L_ANKLE])
        self.ankle_r = _smooth(track.xy[:, P.R_ANKLE])
        self.speed = (np.linalg.norm(np.gradient(self.wrist, axis=0), axis=1)
                      / self.torso * self.fps)
        joints = list(KEY_JOINTS) + list(HEAD_JOINTS) + [j]
        self.visible = track.visibility[:, joints].min(axis=1)
        self.feet_seen = track.visibility[:, [P.L_ANKLE, P.R_ANKLE]].max(axis=1)

    def frame(self, i: int) -> int:
        return self.track.start_frame + i

    def index(self, frame: int) -> int:
        return frame - self.track.start_frame


def find_shots(rally: Rally, min_speed: float = MIN_PEAK_SPEED) -> list[Shot]:
    """Candidate strikes, one per hitting-wrist speed peak."""
    peaks, props = find_peaks(np.nan_to_num(rally.speed),
                              height=min_speed,
                              distance=max(1, int(MIN_GAP_S * rally.fps)))
    return [Shot(index=n, contact=rally.frame(int(i)),
                 peak_speed=float(props["peak_heights"][n]))
            for n, i in enumerate(peaks)]


def snap_to_audio(shots: list[Shot], transient_times: np.ndarray,
                  fps: float, audio_offset_s: float = AUDIO_OFFSET_S,
                  transient_strengths: np.ndarray | None = None) -> None:
    """Move each contact to the nearest audio transient, where there is one.

    Peak wrist speed is not contact -- the hand is still accelerating through
    the ball -- and how late it lands depends on the camera, which is why the
    serve pipeline refuses to use it for timing. A transient within SNAP_S is
    the strike itself and is worth far more than any fixed correction.
    Anything further away is left alone and flagged, rather than dragged onto
    a bounce.

    The transient still is not the strike -- it arrives AUDIO_OFFSET_S late --
    so the offset comes off, exactly as the serve pipeline does it. Landing on
    the transient itself put every audio-timed contact 2 frames late.
    """
    if transient_times.size == 0:
        return
    off = int(round(audio_offset_s * fps))
    for s in shots:
        t = s.contact / fps
        near = np.where(np.abs(transient_times - t) <= SNAP_S)[0]
        if near.size == 0:
            k = int(np.argmin(np.abs(transient_times - t)))
            s.audio_dt = float(transient_times[k] - t)
            continue

        k = near[int(np.argmin(np.abs(transient_times[near] - t)))]
        # A clearly dominant transient in the window beats the nearest one;
        # see STRONGER_THAN_NEAREST. Without strengths this is the old
        # nearest-wins behaviour.
        if (transient_strengths is not None
                and transient_strengths.size == transient_times.size):
            loud = near[int(np.argmax(transient_strengths[near]))]
            here = float(transient_strengths[k])
            if here > 0 and transient_strengths[loud] >= (
                    STRONGER_THAN_NEAREST * here):
                k = loud

        s.audio_dt = float(transient_times[k] - t)
        s.contact = max(0, int(round(transient_times[k] * fps)) - off)
        s.timed_by_audio = True


def wall_direction(rally: Rally, shots: list[Shot]) -> int:
    """+1 if the ball leaves toward increasing image x, -1 otherwise.

    Taken from the swing rather than assumed, because it is the one thing
    that flips when the camera is set up on the other side of the player and
    every left/right feature below is signed by it. The hitting wrist crosses
    toward the wall through contact on every shot type, so the median of that
    displacement is stable even if a few shots are mistimed.
    """
    d = []
    k = max(1, int(round(0.07 * rally.fps)))
    for s in shots:
        i = rally.index(s.contact)
        a, b = i - k, i + k
        if 0 <= a and b < len(rally.wrist):
            v = rally.wrist[b, 0] - rally.wrist[a, 0]
            if np.isfinite(v):
                d.append(v)
    if not d:
        return 1
    return 1 if float(np.median(d)) >= 0 else -1


def classify(rally: Rally, shots: list[Shot], wall: int) -> None:
    """Serve, forehand or backhand, and the geometry at contact."""
    n = len(rally.wrist)
    w_serve = int(round(SERVE_WINDOW * rally.fps))
    w_back = int(round(BACKSWING_S * rally.fps))

    for s in shots:
        i = rally.index(s.contact)
        if not (0 <= i < n):
            s.rejected = "outside-track"
            continue
        torso = rally.torso[i]
        if not np.isfinite(torso) or torso <= 1:
            s.rejected = "no-torso"
            continue

        if rally.visible[i] < MIN_VISIBILITY:
            s.rejected = f"not-seen({rally.visible[i]:.2f})"
            continue

        # A swing, not a pickup. Measured over the same window either side,
        # so a peak produced by the hand simply being close to the camera
        # cannot pass on speed alone.
        sw = int(round(SWING_WINDOW_S * rally.fps))
        a, b = max(0, i - sw), min(n - 1, i + sw)
        span = np.nanmax(rally.wrist[a:b + 1], axis=0) - np.nanmin(
            rally.wrist[a:b + 1], axis=0)
        amp = float(np.hypot(*span) / torso) if np.isfinite(span).all() else 0.0
        if amp < MIN_SWING_TORSO:
            s.rejected = f"no-swing({amp:.1f}torso)"
            continue

        lo, hi = max(0, i - w_serve), min(n, i + w_serve + 1)
        rise = (rally.nose[lo:hi, 1] - rally.wrist[lo:hi, 1]) / torso
        overhead = np.isfinite(rise).any() and float(np.nanmax(rise)) >= SERVE_RISE

        b = max(0, i - w_back)
        s.backswing = rally.frame(b)
        # Signed so that positive means "behind the player", away from the
        # wall, whichever side of the court the camera sat on.
        s.backswing_x = float((rally.hip[b, 0] - rally.wrist[b, 0])
                              * wall / torso)

        s.contact_h = float((rally.hip[i, 1] - rally.wrist[i, 1]) / torso)
        # How far in front of the front foot the hand met the ball. Left as
        # NaN rather than guessed when the feet are not visible -- it is the
        # one measurement here that needs them.
        if rally.feet_seen[i] >= MIN_VISIBILITY:
            ax = (max(rally.ankle_l[i, 0], rally.ankle_r[i, 0]) if wall > 0
                  else min(rally.ankle_l[i, 0], rally.ankle_r[i, 0]))
            s.contact_reach = float((rally.wrist[i, 0] - ax) * wall / torso)

        s.hands_apart = float(np.hypot(*(rally.wrist[b] - rally.other[b]))
                              / torso)

        if not (CONTACT_H_RANGE[0] <= s.contact_h <= CONTACT_H_RANGE[1]):
            s.rejected = f"implausible({s.contact_h:+.1f}torso)"
            continue

        if overhead:
            s.kind = SERVE
        else:
            s.kind = (BACKHAND if s.hands_apart < TWO_HANDED_TORSO
                      else FOREHAND)
            # A session where that rate drops is a session where one of the two
            # assumptions no longer holds, and that is worth surfacing rather
            # than averaging away.
            by_side = FOREHAND if s.backswing_x > 0 else BACKHAND
            s.kind_agrees = (by_side == s.kind)


def rhythm(shots: list[Shot], fps: float) -> dict:
    """Contact-to-contact intervals and rally runs."""
    good = [s for s in shots if not s.rejected]
    t = np.array([s.contact / fps for s in good])
    if t.size < 2:
        return {"n": len(good), "gaps": np.zeros(0), "rallies": []}
    gaps = np.diff(t)
    # A gap far above the working rhythm is a break, not a shot interval:
    # the ball got away and had to be fetched.
    cut = float(np.median(gaps)) * 2.5 if gaps.size else 0.0
    rallies, run = [], 1
    for g in gaps:
        if g <= cut:
            run += 1
        else:
            rallies.append(run)
            run = 1
    rallies.append(run)
    return {"n": len(good), "gaps": gaps[gaps <= cut], "all_gaps": gaps,
            "rallies": rallies, "break_after_s": cut}
