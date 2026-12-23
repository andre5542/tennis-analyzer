"""Group audio transients into serves, and locate contact within each.

A single serve produces a burst of transients over ~1.5 s: pre-serve bounces,
the racket "pock", then the ball landing. Treating them as independent
candidates (an earlier design) fails badly -- it forces a global
non-maximum-suppression whose min-gap either merges adjacent serves or drops
real ones. Clustering first separates the two questions:

  1. Did a serve happen here?   -> overhead reach somewhere in the cluster
  2. Which transient is contact? -> the sharpest attack in the cluster

Those need different signals. Reach peaks at the *toss apex*, because the
tossed ball is the highest moving object in frame -- higher than the racket at
contact. So reach detects serves but cannot time them. Onset strength does
the timing: at contact it is typically 2-3x anything else in the cluster.

"Typically" is doing work in that sentence, and where it fails it fails
silently. This player bounces the ball before serving, and a bounce is often
the LOUDER transient; when a chain of them bridges the quiet between two
serves, the cluster holds two strikes and reports the wrong one. So a cluster
is split again by non-maximum suppression before contact is picked -- see
`_split`.

This stage stays tuned for recall. Pose (pass 2) can reject definitively, so
passing a few false positives forward is much cheaper than losing a serve.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .audio import Transient
from .motion import MotionTrace

CLUSTER_GAP = 1.6        # seconds of quiet that separate one serve from the next
MIN_STRENGTH = 0.45      # onset floor; below this is court noise, not an impact

# How far before contact to look for the toss apex, which is what the reach
# term actually measures. In seconds, not frames: this is a property of the
# swing, not of the sample rate.
REACH_LOOKBACK = 1.3


@dataclass
class ServeCandidate:
    index: int
    time: float           # contact, from the sharpest attack in the cluster
    frame: int
    score: float
    strength: float       # onset strength at contact
    hf_ratio: float
    reach: float          # peak overhead extension anywhere in the cluster
    motion_pre: float
    bottom_y: float       # feet position; proximity proxy
    n_transients: int     # how many impacts this cluster contained
    rejected: str = ""

    def as_row(self) -> dict:
        return asdict(self)


def _mean(a: np.ndarray) -> float:
    return float(a.mean()) if a.size else 0.0


def _group(transients: list[Transient], gap: float = CLUSTER_GAP,
           min_strength: float = MIN_STRENGTH) -> list[list[Transient]]:
    """Runs of transients separated by `gap` seconds of quiet.

    The strength floor matters as much as the gap: raw detection yields ~2.7
    transients/second on this footage, so without it there is never enough
    quiet to separate one serve from the next and everything merges.
    """
    strong = [t for t in transients if t.strength >= min_strength]
    if not strong:
        return []

    groups, current = [], [strong[0]]
    for t in strong[1:]:
        if t.time - current[-1].time > gap:
            groups.append(current)
            current = [t]
        else:
            current.append(t)
    groups.append(current)
    return groups


def _cluster(transients: list[Transient], gap: float = CLUSTER_GAP,
             min_strength: float = MIN_STRENGTH) -> list[list[Transient]]:
    """Per-serve groups: quiet-separated runs, then split where one run held
    more than one strike. See `_group` and `_split`."""
    return [sub for g in _group(transients, gap, min_strength)
            for sub in _split(g, gap)]


def _split(group: list[Transient], gap: float) -> list[list[Transient]]:
    """Sub-groups when one cluster holds more than one strike.

    Ball bounces before a serve bridge the quiet that ends a cluster, and are
    often louder than the strike, so picking one transient per cluster can lose
    a real serve.

    This adds candidates and re-times none, on purpose. Weighting the pick by
    `hf_ratio` or shortening `gap` also find the lost serve, but both re-time or
    drop serves that were right. Extra candidates are cheap, because pass 2
    rejects them.

    The tracker in pass 2 carries state across windows, so a changed set of
    windows moves every landmark slightly and can flip a borderline serve. Do NOT
    lower `events.MIN_CONTACT_VISIBILITY` to recover one; that is a gate
    calibrated on the sample it selects.
    """
    if len(group) < 2:
        return [group]

    peaks: list[Transient] = []
    for t in sorted(group, key=lambda t: -t.strength):
        if all(abs(t.time - p.time) >= gap for p in peaks):
            peaks.append(t)
    if len(peaks) < 2:
        return [group]

    peaks.sort(key=lambda t: t.time)
    subs: list[list[Transient]] = [[] for _ in peaks]
    for t in group:
        # To the peak that SUPPRESSED it -- the strongest one within `gap` --
        # not the nearest one. Nearest looks equivalent and is not: it can put
        # a transient in the group of a peak weaker than itself, and then the
        # caller's `max(group, key=strength)` reports that transient as the
        # contact instead of the peak.
        within = [i for i, p in enumerate(peaks)
                  if abs(t.time - p.time) < gap]
        if within:
            best = max(within, key=lambda i: peaks[i].strength)
        else:
            best = min(range(len(peaks)),
                       key=lambda i: abs(t.time - peaks[i].time))
        subs[best].append(t)
    return [s for s in subs if s]


def score_transients(transients: list[Transient], motion: MotionTrace,
                     fps: float, min_strength: float = MIN_STRENGTH,
                     cluster_gap: float = CLUSTER_GAP) -> list[ServeCandidate]:
    if not transients:
        return []

    baseline = float(np.percentile(motion.energy, 50)) + 1e-6

    # Where the player's feet sit when they are at the baseline. Walking
    # toward the camera pushes the bottom of the motion box far below this;
    # a serve barely perturbs it. Unlike box height, this is not inflated by
    # the overhead extension we are trying to detect.
    active = motion.box_h > 0.01
    typical_bottom = (float(np.median(motion.bottom_y[active]))
                      if active.any() else 0.9)

    rows = []
    for group in _cluster(transients, cluster_gap, min_strength):
        t0, t1 = group[0].time, group[-1].time

        # Contact is the sharpest attack in the cluster.
        contact = max(group, key=lambda t: t.strength)

        # Reach is taken over the whole group, since it peaks at the toss --
        # and the lookback has to reach back past the strike, because the toss
        # apex happens in the QUIET before contact, which is not inside the
        # group's own span of transients at all.
        #
        # `t0 - 0.3` was enough while a group was always a whole cluster,
        # whose first transient is a pre-serve bounce. It is not enough once
        # `_split` can hand back the second half of one: that sub-group starts
        # at its own strike, its reach window opens after its toss has already
        # come down, and a candidate scores far lower on nothing but a
        # narrower window.
        #
        # It does NOT make the change additive, and that was measured rather
        # than assumed. A wider window can only lower `top_min` and so only
        # raise this candidate's own reach term -- but `norm()` rescales
        # strength and motion against the 5th and 95th percentiles OF THE
        # CANDIDATE SET, so adding candidates moves everyone's score either
        # way.
        span = motion.window(min(t0 - 0.3, contact.time - REACH_LOOKBACK),
                             t1 + 0.3, "top_y")
        top_min = float(span.min()) if span.size else 1.0

        pre = _mean(motion.window(t0 - 1.2, t0 + 0.2)) / baseline
        bottom = motion.at(contact.time, "bottom_y", radius=3)

        rows.append((contact, group, top_min, pre, bottom))

    reaches = np.clip((0.55 - np.array([r[2] for r in rows])) / 0.45, 0, 1)
    strengths = np.array([r[0].strength for r in rows])
    pres = np.array([r[3] for r in rows])

    def norm(a):
        lo, hi = np.percentile(a, 5), np.percentile(a, 95)
        return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)

    n_str, n_pre = norm(strengths), norm(pres)

    candidates = []
    for i, (contact, group, top_min, pre, bottom) in enumerate(rows):
        score = 0.50 * reaches[i] + 0.30 * n_str[i] + 0.20 * n_pre[i]

        reason = ""
        if bottom > typical_bottom + 0.18:
            reason = "too-close"      # feet far below the baseline band
        elif top_min > 0.60:
            reason = "no-overhead"    # nothing ever got up high

        candidates.append(ServeCandidate(
            index=i, time=contact.time, frame=int(round(contact.time * fps)),
            score=float(score), strength=contact.strength,
            hf_ratio=contact.hf_ratio, reach=float(reaches[i]),
            motion_pre=float(pre), bottom_y=float(bottom),
            n_transients=len(group), rejected=reason,
        ))
    return candidates


def select_serves(candidates: list[ServeCandidate], min_gap: float = 0.0,
                  min_score: float = 0.45) -> list[ServeCandidate]:
    """Clusters are already disjoint, so no non-maximum suppression is needed.

    `min_gap` is retained only as an escape hatch for footage where two serves
    genuinely fall inside one cluster; it defaults off.
    """
    kept = [c for c in candidates if not c.rejected and c.score >= min_score]

    if min_gap > 0:
        deduped: list[ServeCandidate] = []
        for c in sorted(kept, key=lambda c: -c.score):
            if all(abs(c.time - k.time) >= min_gap for k in deduped):
                deduped.append(c)
        kept = deduped

    kept.sort(key=lambda c: c.time)
    for n, c in enumerate(kept, start=1):
        c.index = n
    return kept


# ------------------------------------------------------- footage with no audio

# A wrist above the nose for less than this is noise in the landmarks, not an
# arm going up. Seconds, so 25, 30 and 60 fps footage agree.
POSE_OVERHEAD_MIN_S = 0.10

# The wrist peaks before the ball is hit, with the racket still lying back
# behind it: on the public side sample at 25 fps, one whole picture before, the
# arm bent to 108 degrees. So contact is the picture where the arm is straightest
# among those where the wrist is within this share of the player's height of its
# peak. Over 24 takes of that serve, 5 readings each, that is the right picture
# 120 times in 120 where the peak alone is never; from behind, nothing moves.
CONTACT_DIP = 0.04


def serves_from_pose(xy: np.ndarray, fps: float, frame_h: int,
                     right_handed: bool = True, gap: float = CLUSTER_GAP,
                     start_frame: int = 0) -> list[ServeCandidate]:
    """Serve candidates from a whole-clip pose track, for clips with no sound.

    Every stock clip of a serve that could be found in public has its audio
    stripped, so pass 1 refused all of them. Pose can answer both of the
    questions the module docstring splits apart, as long as it watches the
    right arm:

      1. Did a serve happen here?   -> the HITTING wrist went above the nose.
         The tossing arm goes up too, which is why it is not watched.
      2. Which frame is contact?    -> the straightest arm around the hitting
         wrist's highest point in that episode (`CONTACT_DIP`).

    Episodes closer than `gap` seconds are one serve, the same quiet the audio
    path clusters on. Like the audio path this is tuned for recall: pass 2's
    gates (slow swing, overhead, visibility) still decide.
    """
    from .pose import (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST,
                       R_WRIST, L_ANKLE, R_ANKLE)

    sh, el, wr = ((R_SHOULDER, R_ELBOW, R_WRIST) if right_handed
                  else (L_SHOULDER, L_ELBOW, L_WRIST))
    upper, fore = xy[:, sh] - xy[:, el], xy[:, wr] - xy[:, el]
    with np.errstate(invalid="ignore", divide="ignore"):
        bent = ((upper * fore).sum(axis=1)       # cosine: -1 is straight
                / np.hypot(*upper.T) / np.hypot(*fore.T))

    wrist_y = xy[:, R_WRIST if right_handed else L_WRIST, 1]
    nose_y = xy[:, NOSE, 1]
    with np.errstate(invalid="ignore"):
        up = wrist_y < nose_y          # image y grows downward

    min_len = max(1, int(round(POSE_OVERHEAD_MIN_S * fps)))
    quiet = max(1, int(round(gap * fps)))

    # Runs of "up", then merge runs separated by less than `gap`.
    runs: list[list[int]] = []
    i, T = 0, len(up)
    while i < T:
        if not up[i]:
            i += 1
            continue
        j = i
        while j < T and up[j]:
            j += 1
        if runs and i - runs[-1][1] < quiet:
            runs[-1][1] = j
        else:
            runs.append([i, j])
        i = j

    candidates = []
    for a, b in runs:
        if int(up[a:b].sum()) < min_len:
            continue
        seg = wrist_y[a:b]
        k = a + int(np.nanargmin(seg))
        height = float(np.nanmedian(
            np.nanmax(xy[:, [L_ANKLE, R_ANKLE], 1], axis=1) - nose_y))
        rise = float(nose_y[k] - wrist_y[k])
        reach = rise / height if np.isfinite(height) and height > 1 else 0.0
        ankle = np.nanmax(xy[k, [L_ANKLE, R_ANKLE], 1])
        near = [t for t in range(a, b) if np.isfinite(bent[t])
                and wrist_y[t] <= wrist_y[k] + CONTACT_DIP * height]
        frame = start_frame + (min(near, key=lambda t: bent[t]) if near else k)
        candidates.append(ServeCandidate(
            index=len(candidates) + 1, time=frame / fps, frame=frame,
            score=1.0, strength=0.0, hf_ratio=0.0, reach=reach,
            motion_pre=0.0,
            bottom_y=float(ankle / frame_h) if np.isfinite(ankle) else float("nan"),
            n_transients=0,
        ))
    return candidates
