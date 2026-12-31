"""Locate serve checkpoints within a pose track.

Checkpoint definitions, and why each is defined the way it is:

  racket drop The forearm lying lowest, `DROP_RANGE_S` before contact: the
              wrist furthest down against the elbow, which is when the racket
              hangs behind the back. On side footage `racket.refine_drop`
              replaces it with the frame the racket's own tip is lowest at,
              when it saw enough of the racket to say.

              It used to be the deepest elbow fold. That is a number worth
              having and is still measured (`ServeEvents.fold`), but it is
              not this moment: on public footage it comes 0.16 to 0.28 s
              before contact, with the racket still up at the trophy.

  trophy      Anchored to the TOSSING arm: the most-folded elbow among frames
              where the toss arm is still at >=70% of its own peak extension.
              The tossing arm is the conventional marker, it is slow and
              unambiguous, and it does not assume the racket arm has arrived.

              Requiring the hitting hand above the shoulder -- a textbook
              trophy -- was measured against a hand-picked frame and fired
              several frames late, with the toss arm already dropped BELOW its own shoulder. The textbook criterion fails on a player
              with a low trophy elbow precisely because of the habit being
              diagnosed, so it cannot be used to locate the frame.

              Note the elbow angle falls monotonically through this phase
              (~179 deg at toss release to ~29 deg at the drop), so there is
              no extremum in it to find; the toss arm supplies the bracket and
              the elbow only picks within it.

  contact     Audio-derived, shifted by a per-video delay that `timing.py`
              measures on the tossed ball. Peak
              wrist speed is NOT used: the hand is still accelerating through
              contact, so its peak lands ~2 frames late -- the same direction
              as the audio's own bias, which is why the two agree with each
              other while both trail the visually verified frame.

  follow-thr  Hitting wrist at its lowest, 0.15-0.45s after contact. The
              window must close early or a relaxed arm hanging after full
              recovery wins, since it sits lower than the racket ever does
              mid-swing.

Peak wrist speed is still computed, but as a *confidence* measure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from . import pose as P, timing
from .pose import PoseTrack

CHECKPOINTS = ("trophy", "racket_drop", "contact", "follow_through")

# Contact sits this long before the audio transient when nothing has measured
# it. `tennis/timing.py` measures it on each video from the tossed ball; its
# docstring has the reasons, and why this is no longer 2/30 s.
#
# Expressed in SECONDS, not frames, because it is a physical delay and does
# not care about the frame rate.
DEFAULT_AUDIO_OFFSET_S = timing.DEFAULT_S

MIN_PEAK_SPEED = 8.0      # torso-lengths/sec below which this isn't a swing

# MediaPipe's own confidence in the hitting wrist at the contact frame, below
# which the frame is not measured at all. This is the one gate here that says
# nothing about the serve: it asks whether the landmark every contact metric
# is read off was actually seen.
#
# Without it, a frame that is not a contact at all can reach metrics.csv.
#
# It is deliberately NOT a test on where the wrist is. Contact height is a
# metric this pipeline exists to measure, so a gate on it would reject the
# low contacts it is meant to find -- the same trap as the elbow-flexion
# racket-drop gate and the textbook trophy test. Landmark confidence is a
# property of the tracking, which the player's technique does not touch.
MIN_CONTACT_VISIBILITY = 0.75

# Trophy also requires the hand at or above the shoulder, which is what
# actually distinguishes the position from the backswing that precedes it.
TROPHY_ANGLE = 115.0

# The arm must pass through near-full extension at toss release before a fold
# counts as trophy; see the hysteresis note in detect().
EXTENSION_ANGLE = 165.0

# If the elbow never folds past this before contact, the racket did not drop
# behind the back. That catches non-serves which clear the speed gate --
# bouncing the ball hard, or a shadow swing -- and it used to reject the serve
# outright.
#
# It must not, because a shallow drop is a fault this pipeline exists to
# measure.
MAX_DROP_ANGLE = 90.0

# So a shallow drop is only fatal when the action was not overhead either.
#
# On sessions that do have a racket drop this changes nothing, because nothing
# there reaches the gate at all.
#
# It is asked over a window, because the height at one frame moves whenever that
# frame does. "Was the hand ever over the head in this
# swing" does not care.
MIN_OVERHEAD_RISE = 0.70
OVERHEAD_WINDOW = 0.25

# Trophy is anchored to the tossing arm: the frame is valid while that arm is
# still at least this fraction of its own peak extension. The racket arm's
# position is then the *measurement*, not the trigger.
TOSS_STILL_UP = 0.70

LEGACY_TORSO_RATIO = 0.683


def gate_unit() -> float:
    """What a gate written in legacy torsos is worth in the torso now in use."""
    return LEGACY_TORSO_RATIO if P.TRUE_TORSO else 1.0

# Seconds before contact in which the racket can hang at its lowest. On ten
# public serves, seen from five places, the forearm lay lowest 0.10 to 0.14 s
# before the strike, and the pictures show the racket hanging at 0.12 to 0.16.
DROP_RANGE_S = (0.22, 0.08)
# Taken when the forearm shows no lowest point in there: a player whose forearm
# never lies back, or one too small in the picture.
DROP_S = 0.14

# Seconds after contact to search for the follow-through. The window has to
# close early: searching out to 0.7 s lets the arm hanging at rest after full
# recovery win, since a relaxed arm sits lower than the racket does
# mid-follow-through.
#
# Detected inside these bounds, not sampled at a fixed delay.
FOLLOW_THROUGH_WINDOW = (0.15, 0.45)


@dataclass
class ServeEvents:
    serve_index: int
    contact: int                      # absolute frame numbers
    frames: dict[str, int] = field(default_factory=dict)
    peak_speed: float = 0.0
    rejected: str = ""
    fps: float = 0.0
    # True when the racket never dropped behind the back but the action was
    # overhead anyway. The serve is kept and `racket_drop` still holds the
    # deepest flexion reached, so the metric reports what happened rather than
    # nothing at all.
    shallow_drop: bool = False
    drop_angle: float = float("nan")
    # The frame the elbow's fold is read at: its deepest one, which comes on
    # the way to the drop, or the drop itself once the racket has shown it.
    fold: int | None = None

    def drop_seen(self, frame: int) -> None:
        """The racket's own lowest frame, from `racket.refine_drop`."""
        self.frames["racket_drop"] = self.fold = frame

    def ordered(self) -> list[tuple[str, int]]:
        return [(k, self.frames[k]) for k in CHECKPOINTS if k in self.frames]


def _smooth(xy: np.ndarray) -> np.ndarray:
    """Interpolate gaps then Savitzky-Golay. Raw landmarks are too noisy to
    differentiate: at ~70 px torso, 3 px of jitter is ~90 px/s of phantom
    speed, enough to outrank the real swing."""
    idx = np.arange(len(xy))
    valid = np.isfinite(xy[:, 0])
    if valid.sum() < 9:
        return np.full_like(xy, np.nan)
    filled = np.column_stack([np.interp(idx, idx[valid], xy[valid, k])
                              for k in (0, 1)])
    return savgol_filter(filled, window_length=7, polyorder=2, axis=0)


def _elbow_angle(sh: np.ndarray, el: np.ndarray, wr: np.ndarray) -> np.ndarray:
    """Interior angle at the elbow, in degrees. Small == deeply flexed."""
    a, b = sh - el, wr - el
    na = np.linalg.norm(a, axis=1) + 1e-6
    nb = np.linalg.norm(b, axis=1) + 1e-6
    cos = np.clip((a * b).sum(axis=1) / (na * nb), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def offset_for(out_dir) -> int | None:
    """This session's hand-set audio offset, or None. Use `clock_for`.

    Read from one place because five different scripts call `detect()` and a
    disagreement between them is silent: the report would draw its checkpoint
    stills from one contact frame and quote metrics computed at another.
    """
    from pathlib import Path
    p = Path(out_dir) / "offset.txt"
    if not p.exists():
        return None
    try:
        return int(float(p.read_text().strip()))
    except (ValueError, OSError):
        return None


class Clock:
    """Which frame is contact, for a row of serves.csv.

    A hand-set offset wins and still means whole frames before the transient's
    own. Otherwise the delay comes off the time itself, before it is rounded to
    a frame: rounding the two apart put one serve in four a frame out.
    """

    def __init__(self, fps: float, frames: int | None = None,
                 lag_s: float | None = None):
        self.fps, self.frames = fps, frames
        self.lag_s = DEFAULT_AUDIO_OFFSET_S if lag_s is None else lag_s

    def contact(self, row: dict) -> int:
        if self.frames is not None:
            return int(row["frame"]) - self.frames
        return int(round((float(row["time"]) - self.lag_s) * self.fps))


def clock_for(out_dir, fps: float) -> Clock:
    """This session's clock, read from one place by every script that calls
    `detect` (with `audio_offset=0`, since the clock has taken it off)."""
    return Clock(fps, offset_for(out_dir), timing.lag(out_dir))


def _is_overhead(track: PoseTrack, contact_i: int, hit_w: int) -> bool:
    """Was the hitting hand above the head at contact?

    The one thing a serve always does that a hard bounce or a shadow swing
    never does, and it is independent of how deep the racket dropped -- which
    is the point, since this stands in for the drop test on serves that have
    no drop.
    """
    if not (0 <= contact_i < track.n_frames):
        return False
    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 1:
        return False
    w = int(round(OVERHEAD_WINDOW * track.fps))
    lo, hi = max(0, contact_i - w), min(track.n_frames, contact_i + w + 1)
    rise = (track.xy[lo:hi, P.NOSE, 1] - track.xy[lo:hi, hit_w, 1]) / torso
    if not np.isfinite(rise).any():
        # NaN is not overhead: an unmeasurable serve keeps the old behaviour
        # of being thrown away rather than let through on a missing landmark.
        return False
    return bool(np.nanmax(rise) >= MIN_OVERHEAD_RISE * gate_unit())


def detect(track: PoseTrack, audio_frame: int, right_handed: bool = True,
           audio_offset: int | None = None,
           audio_offset_s: float = DEFAULT_AUDIO_OFFSET_S,
           min_peak_speed: float = MIN_PEAK_SPEED,
           trophy_angle: float = TROPHY_ANGLE) -> ServeEvents:
    fps = track.fps
    start = track.start_frame
    hit_w, hit_e, hit_s = ((P.R_WRIST, P.R_ELBOW, P.R_SHOULDER) if right_handed
                           else (P.L_WRIST, P.L_ELBOW, P.L_SHOULDER))
    toss_w = P.L_WRIST if right_handed else P.R_WRIST

    # A frame count wins if given, so an explicit --audio-offset still means
    # exactly what it says; otherwise the physical delay converts at this
    # video's own rate.
    offset = (audio_offset if audio_offset is not None
              else int(round(audio_offset_s * fps)))
    ev = ServeEvents(serve_index=track.serve_index,
                     contact=audio_frame - offset, fps=fps)

    if track.detection_rate < 0.7:
        ev.rejected = "sparse-pose"
        return ev

    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 1:
        ev.rejected = "no-torso"
        return ev

    wrist = _smooth(track.xy[:, hit_w])
    if np.all(np.isnan(wrist)):
        ev.rejected = "no-wrist"
        return ev

    speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * fps / torso

    contact_i = ev.contact - start
    radius = int(0.4 * fps)
    lo, hi = max(0, contact_i - radius), min(len(speed), contact_i + radius)
    if hi <= lo:
        ev.rejected = "contact-outside-window"
        return ev

    ev.peak_speed = float(speed[lo:hi].max())
    if ev.peak_speed < min_peak_speed * gate_unit():
        ev.rejected = f"slow-swing({ev.peak_speed:.1f})"
        return ev

    if not (0 <= contact_i < track.n_frames):
        ev.rejected = "contact-outside-window"
        return ev

    # Was the joint every contact metric is read off actually seen at that
    # frame? See MIN_CONTACT_VISIBILITY.
    vis = float(track.visibility[contact_i, hit_w])
    if vis < MIN_CONTACT_VISIBILITY:
        ev.rejected = f"contact-not-visible({vis:.2f})"
        return ev

    ev.frames["contact"] = ev.contact

    # --- the deepest elbow fold before contact ---
    # Found first, because trophy is defined relative to it.
    sh = _smooth(track.xy[:, hit_s])
    el = _smooth(track.xy[:, hit_e])
    angle = _elbow_angle(sh, el, wrist)

    d_lo = max(0, contact_i - int(1.3 * fps))
    d_hi = max(d_lo + 1, contact_i - int(0.1 * fps))
    drop_i = d_lo
    seg = angle[d_lo:d_hi]
    if seg.size and not np.all(np.isnan(seg)):
        # The same hysteresis the trophy search below needs, and for the same
        # reason: in the ready stance the elbow is ALREADY folded -- ball in
        # hand, racket held at the side -- so the minimum over the raw window
        # can land before the serve has begun. 1.3 s covers a slow motion,
        # which means that on a quick one the window opens in the stance.
        #
        # Anchor on the FIRST full extension in the window, not the last. The
        # arm straightens once at toss release and again on the way up to
        # contact; keying on the last one would leave nothing to search.
        ext = np.nonzero(seg >= EXTENSION_ANGLE)[0]
        after = int(ext[0]) if ext.size else 0
        sub = seg[after:]
        if not sub.size or np.all(np.isnan(sub)):
            after, sub = 0, seg
        drop_i = d_lo + after + int(np.nanargmin(sub))
        # Both the frame and the angle come from `sub`. They used to disagree:
        # the frame was the argmin of `sub` but the angle was the min of `seg`,
        # so the hysteresis above -- the whole point of which is to exclude the
        # ready stance, where the elbow is already folded with the ball in hand
        # -- was applied to the picture and not to the number.
        deepest = float(np.nanmin(sub))
        ev.drop_angle = deepest
        if deepest > MAX_DROP_ANGLE and not _is_overhead(track, contact_i,
                                                         hit_w):
            ev.rejected = f"not-overhead({deepest:.0f}deg)"
            return ev
        ev.shallow_drop = deepest > MAX_DROP_ANGLE
        ev.fold = start + drop_i

    # --- trophy: where the elbow STARTS to fold, before the drop ---
    # Not an extremum. Across the whole trophy phase the elbow angle falls
    # monotonically (~179 deg at toss release down to ~29 deg at the drop), so
    # every peak-based definition either fires at release or at the drop
    # itself. Trophy is the threshold crossing where the racket has come up
    # and the arm begins to fold, with the toss arm still extended.
    # Hysteresis is required, not optional: in the ready stance the elbow is
    # already folded well below the threshold, so a bare "first frame under
    # 140 deg" fires on the pre-serve stance with the ball still in hand. The
    # arm must reach full extension at toss release first; only the fold that
    # follows counts.
    seg = angle[d_lo:drop_i] if drop_i > d_lo else np.zeros(0)
    if seg.size and not np.all(np.isnan(seg)):
        extended = np.nonzero(seg >= EXTENSION_ANGLE)[0]
        after = int(extended[-1]) if extended.size else 0
        tail = seg[after:]

        # Anchor on the tossing arm. It is the conventional marker, it is
        # slow and unambiguous, and crucially it does not assume the racket
        # arm has arrived -- which for a late racket arm it has not.
        #
        # The textbook criterion fails here precisely because of the low-elbow
        # habit being diagnosed, so it cannot be used to locate the frame.
        lo2 = d_lo + after
        folded = tail < trophy_angle

        toss = _smooth(track.xy[:, toss_w])
        toss_sh = _smooth(track.xy[:, P.L_SHOULDER if right_handed
                                   else P.R_SHOULDER])
        # Only trust the tossing arm where it is actually tracked. From
        # behind its landmarks are near-useless (visibility ~0.27 vs ~0.98
        # from the side), so rear footage falls back to the elbow alone.
        toss_vis = float(np.nanmedian(track.visibility[lo2:drop_i, toss_w]))
        height = (toss_sh[:, 1] - toss[:, 1]) / torso
        seg_h = height[lo2:drop_i]
        peak = float(np.nanmax(seg_h)) if seg_h.size else 0.0

        trophy_i = None
        if toss_vis >= 0.5 and peak > 1e-6 and seg_h.size:
            still_up = np.nonzero(seg_h >= TOSS_STILL_UP * peak)[0]
            if still_up.size:
                # Latest point in the swing at which the toss arm is still up:
                # the most-folded elbow inside that span.
                a, b = int(still_up[0]), int(still_up[-1]) + 1
                window = tail[a:b] if b <= len(tail) else tail[a:]
                if window.size and not np.all(np.isnan(window)):
                    trophy_i = lo2 + a + int(np.nanargmin(window))

        if trophy_i is None:
            below = np.nonzero(folded)[0]
            trophy_i = lo2 + int(below[0] if below.size
                                 else np.nanargmin(tail))
        ev.frames["trophy"] = start + trophy_i

    if ev.fold is not None:
        i = _lowest_forearm(wrist[:, 1] - el[:, 1], contact_i, fps,
                            ev.frames.get("trophy", start) - start + 1)
        ev.frames["racket_drop"] = start + i

    # --- follow-through: hitting wrist at its lowest, inside the window ---
    # See FOLLOW_THROUGH_WINDOW for why it closes as early as it does.
    lag_lo, lag_hi = FOLLOW_THROUGH_WINDOW
    f_lo = min(contact_i + int(lag_lo * fps), track.n_frames - 1)
    f_hi = min(contact_i + int(lag_hi * fps), track.n_frames)
    seg = wrist[f_lo:f_hi, 1]
    if seg.size and not np.all(np.isnan(seg)):
        ev.frames["follow_through"] = start + f_lo + int(np.nanargmax(seg))

    return ev


def _lowest_forearm(below: np.ndarray, contact_i: int, fps: float,
                    after: int) -> int:
    """Where the racket hangs lowest, by the forearm. `below` is how far the
    wrist is under the elbow; `after` the first frame past the trophy."""
    lo = max(after, contact_i - int(round(DROP_RANGE_S[0] * fps)))
    hi = contact_i - int(round(DROP_RANGE_S[1] * fps))
    usual = max(after, contact_i - int(round(DROP_S * fps)))
    seg = below[lo:hi + 1]
    if hi <= lo or np.isnan(seg).any():
        return usual
    i = int(np.argmax(seg))
    # At either end it is not a lowest point, just the first or the last
    # picture looked at.
    return lo + i if 0 < i < len(seg) - 1 else usual


def window_frames(frame: int, fps: float, n_frames: int,
                  span: tuple[int, int] | None = None) -> list[int]:
    """Frames to extract around a checkpoint, so you can pick the sharpest.

    Scales with frame rate: +/-2 at 30 fps is +/-16 at 240 fps, keeping the
    same ~66 ms of real time either side.
    """
    if span is None:
        k = max(1, int(round(2 * fps / 30)))
        span = (-k, k)
    return [f for f in range(frame + span[0], frame + span[1] + 1)
            if 0 <= f < n_frames]
