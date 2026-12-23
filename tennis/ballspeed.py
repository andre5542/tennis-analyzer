"""Outgoing ball speed, from the two or three frames after contact.

The ball is struck at ~35 m/s and the side camera sees it move ~220 px per
frame, so at 30 fps it crosses the frame and is gone within about three
frames. That is thin, but a speed only needs two positions, and the pixels are
unambiguous: differencing consecutive frames shows the ball as a bright
isolated blob against sky.

Picking the wrong blob is easy, though. Three constraints prevent it, and all three
come from physics rather than from tuning:

  - **Three-frame differencing** rather than two. A two-frame difference
    lights up the ball's old *and* new positions, so every detection is
    ambiguous by one frame. Taking min(|f_k - f_{k-1}|, |f_k - f_{k+1}|)
    leaves only what is present in frame k alone.
  - **Constant velocity.** Over three frames gravity moves the ball about
    5 cm, under a tenth of its own travel, so the track is a straight line at
    constant spacing. Hypothesising a velocity from one pair and counting how
    many other frames agree rejects almost everything else in the picture.
  - **It has to start at the racket.** Extrapolating the fitted line back to
    the contact frame must land a racket's length from the hitting wrist --
    not at it. The racket, the basket and the fence all fail this, because
    none of them was on the strings at the moment of contact travelling away.

Note what is *not* in that list: how fast the ball is going.

Scale comes free: `ball.py` already recovers px/m from the curvature of the
toss arc, which is a property of the camera rather than of any one serve, so
speed is available even for serves whose own toss fit failed.

**Side view only.** From behind, the ball flies away down the camera's own
axis and barely moves in the image at all -- the same reason a toss "behind
the head" is invisible from that angle. The number this would return from a
rear camera is not a worse measurement of speed; it is a measurement of
something else.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .videoio import VideoInfo, extract_range

# Ball-sized blobs. Generous, because the ball smears with motion blur: at
# 1/500 s and 35 m/s it travels 7 cm during the exposure, roughly its own
# diameter, so it lands as a short streak rather than a disc.
MIN_AREA, MAX_AREA = 6, 900
MAX_EXTENT = 90            # px; longest side of the blob's box
DIFF_THRESHOLD = 26

# Seconds either side of contact, not frames: at 60 fps the ball is in shot
# for twice as many frames and a fixed count would throw half of them away.
# The lead is one frame's worth, because three-frame differencing needs a
# neighbour on each side of the first measured frame.
LEAD_S, TRAIL_S = 1 / 30.0, 0.2

# Plausible outgoing speeds. The floor is low on purpose: a floor calibrated on
# the serves that clear it confirms itself, and too high a one pushes the fit onto
# whatever else is fast enough. The discriminator is MIN_HEAD_TORSO plus a
# contiguous run of sightings -- both physical, neither a speed.
MIN_SPEED_MS, MAX_SPEED_MS = 14.0, 55.0     # 50 - 198 km/h

# A struck ball leaves nearly horizontally. The racket, the falling ball and
# everything else in the follow-through move steeply, so this separates them
# on geometry rather than on speed alone.
MAX_ELEVATION_DEG = 30.0

# How near the track has to pass to the hitting wrist, in torso lengths, at its
# closest approach. This has to clear the racket: at contact the ball is at the
# racket head, an arm's reach plus a racket beyond the wrist. The constraint
# doing the real work is not this one but the pairing of it with MAX_ANCHOR_LAG
# and a near-horizontal heading.
MAX_ANCHOR_ERR = 3.2

# ...and how far, in *seconds*, that closest approach may sit from the detected
# contact. Anchoring *at* the contact frame does not work: by then the ball is
# typically 4-5 torso lengths clear of the hand, partly the racket's own
# length and partly because the audio-derived contact runs a frame or two
# late. Asking only that the line passes the hand at roughly the right moment
# sidesteps both, and is a much stronger test than distance alone -- a falling
# ball or a swinging racket passes near the hand at the wrong time or on the
# wrong heading.
#
# Seconds, not frames, because everything it models is a time:
# the racket's length divided by the ball's speed, plus the audio pick's
# lateness. Both double in frames when the footage does.
MAX_ANCHOR_LAG_S = 0.13

# Three sightings, and they have to be consecutive, starting at contact.
#
# Two points fit a line exactly, so the residual is zero by construction and
# carries no information. That was tolerated at 30 fps because the ball is only
# in shot for about three frames there and demanding three left too little.
#
# Contiguity is what lets TRAIL_S stay at its physical 0.2 s. Over that window
# a 60 fps clip holds ~12 frames but the ball has left the picture after ~6, so
# the rest is scenery -- and scattered scenery can out-vote the ball on a plain
# inlier count. Requiring the run to be consecutive (one dropped frame
# forgiven, for the net post) and to start at or within 2 frames of contact is
# a statement about how a struck ball behaves, not a tuned number, and it
# costs nothing at 30 fps.
MIN_INLIERS = 3
MAX_CONTIG_GAP = 2          # frames; one missed sighting forgiven
MAX_START_LAG = 2           # frames; the run must begin at contact
MAX_RESIDUAL_PX = 22.0

# Where the fitted track sits relative to the hitting wrist at the contact
# frame itself, in torso lengths. This is the constraint that replaces the
# speed floor, and it is pure geometry: at contact the ball is on the racket
# head, an arm's reach plus a racket beyond the hand, and nothing else in the
# picture starts there.
#
# MAX_ANCHOR_ERR below is the *closest approach* of the line to the wrist,
# which is an upper bound only and happens before contact. It cannot tell a
# ball from a racket, because a racket passes the hand too -- that is where a
# racket lives. The distance at contact can.
MIN_HEAD_TORSO, MAX_HEAD_TORSO = 2.0, 8.0

# Torso lengths from the hitting wrist below which a blob is body clutter --
# the racket, the shirt, the shoes.
MIN_CLEARANCE = 2.5

# --- the receding component ------------------------------------------------
#
# `speed_ms` above is the ball's motion *across the image plane*, and that is
# all it will ever be. The struck ball leaves netward, and how much of netward
# the camera can see depends on where the player stood.
#
# What follows measures the missing component but **does not add it to the
# reported speed**, and the second half of that sentence is the finding. Read
# `decay` as a statement about the geometry of a session, not as a correction
# to any one serve.
#
# A ball receding from the
# camera covers less image for the same metres, because its step goes as
# 1/distance, so the shrinkage per frame is `v_z / distance`.
#
# Air drag would read as decay too, but at about 1% per frame at 60 fps it is
# smaller than what the fit can resolve, so nothing is subtracted for it.
#
# Why it is not applied: a curvature fitted to a handful of blob centroids is too
# coarse to divide out per serve. Correcting with it widens the spread of serves
# measured by the same camera, and multiplies `px_per_m`'s errors.
#
# **What it is good for**: telling you whether two sessions are comparable at
# all, which nothing else here answers. A session whose serves fit a consistently positive decay was served
# away from the lens and its speeds are understated; one sitting on zero was not.
# That is a session-level verdict from a sign test, and it is exactly what the
# per-serve magnitude cannot support.

# Fraction of the frame's LONG axis. Written as a fraction rather than 1500
# flat because it is a property of the lens, not of the encoding -- a different
# capture resolution on the same phone must not silently change the answer.
#
# Do NOT solve for this by making two sessions agree.
FOCAL_PX_PER_LONG_AXIS = 0.78

# The decay fit is a curvature -- a second difference of blob centroids -- so
# it needs redundancy. A quadratic has three coefficients, so three points fit
# it exactly and report noise as curvature with a zero residual to prove it.
# Four is the fewest that leaves anything over.
MIN_DECAY_POINTS = 4


@dataclass
class SpeedMeasurement:
    serve_index: int
    speed_ms: float = 0.0
    speed_kmh: float = 0.0
    speed_torso: float = 0.0     # torso lengths/sec; comparable between
                                 # players and cameras without a metre scale
    n_points: int = 0
    residual: float = 0.0
    anchor_err: float = 0.0
    direction_deg: float = 0.0
    contact_lag: float = 0.0     # frames from detected contact to the moment
                                 # the ball's track passes the hand
    head_torso: float = 0.0      # torso lengths from the wrist to the track at
                                 # the contact frame -- the racket-head test
    # Diagnostics for the receding component -- NOT folded into speed_ms.
    # See the block comment above the constants: the sign of `decay` says
    # whether this session's speeds are understated, its magnitude is too
    # noisy per serve to correct with.
    decay: float = 0.0           # fractional loss of image step per frame
    v_z_ms: float = 0.0          # implied speed along the camera axis
    decay_points: int = 0        # sightings the decay fit was made from
    rejected: str = ""


def _blobs(diff: np.ndarray) -> list[tuple[float, float]]:
    import cv2

    _, th = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
    n, _, stats, cent = cv2.connectedComponentsWithStats(th, 8)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if MIN_AREA <= area <= MAX_AREA and max(w, h) <= MAX_EXTENT:
            out.append((float(cent[i][0]), float(cent[i][1])))
    return out


def _candidates(info: VideoInfo, contact: int, work_dir: Path,
                serve_index: int, step: int = 1
                ) -> dict[int, list[tuple[float, float]]]:
    """Ball-sized blobs per frame, by three-frame differencing.

    `step` skips repeated frames. Retimed footage holds each distinct picture
    for several frames, and differencing two copies of the same picture gives
    nothing at all -- so on a 2x reference clip only every second frame
    carries new information, and the ball would otherwise vanish entirely.
    """
    import cv2

    lead = max(1, int(round(LEAD_S * info.fps)))
    trail = max(2, int(round(TRAIL_S * info.fps)))
    first = max(0, contact - lead * step)
    n = (lead + trail + 2) * step
    written = extract_range(info, first, n, work_dir,
                            prefix=f"bs{serve_index}_", quality=2)
    nums = [f for f in sorted(written) if (f - first) % step == 0]
    grey = {}
    for f in nums:
        im = cv2.imread(str(written[f]), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            grey[f] = im
    for p in written.values():
        p.unlink(missing_ok=True)

    out: dict[int, list[tuple[float, float]]] = {}
    for f in nums:
        if f - step not in grey or f + step not in grey or f not in grey:
            continue
        d = np.minimum(cv2.absdiff(grey[f], grey[f - step]),
                       cv2.absdiff(grey[f], grey[f + step]))
        out[f] = _blobs(d)
    return out


def _step_decay(hits: list[tuple[int, np.ndarray]], v: np.ndarray,
                contact: int) -> tuple[float | None, int]:
    """Fractional loss of the ball's image step per frame, and its n.

    A ball receding from the camera covers less of the image for the same
    metres travelled, because the step it subtends goes as 1/distance. Fit
    the along-track position to a quadratic and the fractional rate of change
    of its slope is that shrinkage: for `s = a + b t + c t^2`, `-2c/b`.

    Read off the contiguous run from contact only. A later stray sighting
    passes the straight-line residual test easily -- 22 px against a 200 px
    step -- while sitting far enough off the true position to dominate a
    curvature fit, which is a second difference and has no defence against
    one bad point at the end of a short series.
    """
    fs = sorted(f for f, _ in hits)
    if not fs:
        return None, 0
    run = [fs[0]]
    for a, b in zip(fs, fs[1:]):
        if b - a > MAX_CONTIG_GAP:
            break
        run.append(b)
    if len(run) < MIN_DECAY_POINTS:
        return None, len(run)
    keep = set(run)
    t = np.array([f - contact for f, _ in hits if f in keep], float)
    u = v / np.hypot(*v)
    s = np.array([P @ u for f, P in hits if f in keep], float)
    c, b, _ = np.polyfit(t, s, 2)
    if b <= 0:                  # not moving along its own heading: no scale
        return None, len(run)
    return float(-2.0 * c / b), len(run)


def _contiguous_run(seen: list[int], contact: int) -> int:
    """Longest consecutive run of sightings, provided it starts at contact.

    A struck ball is visible in successive frames from the moment it is hit.
    Scenery is visible in scattered ones, and over a 0.2 s trail at 60 fps
    there is far more scenery than ball -- enough that a plain count of
    agreeing frames lets the scenery win. Returns 0 when the run does not
    begin at contact, which rejects the track outright.
    """
    if not seen:
        return 0
    fs = sorted(seen)
    if fs[0] > contact + MAX_START_LAG:
        return 0
    best = run = 1
    for a, b in zip(fs, fs[1:]):
        run = run + 1 if b - a <= MAX_CONTIG_GAP else 1
        best = max(best, run)
    return best


def enforce_direction(results: list[SpeedMeasurement],
                      tol_deg: float = 15.0) -> int:
    """Reject tracks heading the wrong way, and say how many.

    Every serve in a session leaves in the same direction, because the camera
    does not move and neither does the player's target. That makes heading a
    free consistency check across serves that no single serve can supply for
    itself, and it catches the residue the per-serve gates cannot: a track
    with three inliers, a plausible speed and a near-horizontal heading that
    happens to point back down the court.

    The reference heading comes from the best-evidenced tracks only, so a
    handful of confident measurements police the rest rather than the other
    way round.

    The tolerance assumes every serve in the session goes roughly the same
    way, which holds for a basket hit at one target. Alternating deuce and ad
    barely shows from the side -- that difference is mostly in the axis the
    side camera cannot see -- but a session genuinely split between two
    targets would need this widened.
    """
    strong = [m for m in results if not m.rejected and m.n_points >= 4]
    pool = strong or [m for m in results if not m.rejected]
    if len(pool) < 3:
        return 0
    ref = float(np.median([m.direction_deg for m in pool]))
    dropped = 0
    for m in results:
        if m.rejected:
            continue
        delta = abs((m.direction_deg - ref + 180) % 360 - 180)
        if delta > tol_deg:
            m.rejected = f"direction({m.direction_deg:+.0f}deg)"
            dropped += 1
    return dropped


def measure(info: VideoInfo, serve_index: int, contact: int,
            wrist_xy: np.ndarray, torso: float, px_per_m: float,
            work_dir: Path, step: int = 1, fps: float = 0.0
            ) -> SpeedMeasurement:
    """Speed of the struck ball, in the image plane at the contact distance."""
    m = SpeedMeasurement(serve_index=serve_index)
    if not (np.all(np.isfinite(wrist_xy)) and torso > 1 and px_per_m > 1):
        m.rejected = "no-anchor"
        return m

    cand = _candidates(info, contact, work_dir, serve_index, step)
    # Only frames at or after contact take part in the fit. The frame before
    # exists solely so three-frame differencing has a neighbour to work with;
    # letting a sighting of the *falling toss* join the line would drag the
    # fitted speed down, since that ball is moving at a few m/s against the
    # struck ball's thirty. Contact itself is safe to include: the audio pick
    # errs late, never early, so that frame is always past the strike.
    frames = [f for f in sorted(cand) if f >= contact]
    if len(frames) < 2:
        m.rejected = "too-few-frames"
        return m

    # Real capture rate, which is the container rate times the slowdown on
    # retimed footage. Everything below is per *playback* frame, so this is
    # the only place the distinction enters.
    fps = fps or info.fps
    lo_px = MIN_SPEED_MS * px_per_m / fps
    hi_px = MAX_SPEED_MS * px_per_m / fps
    max_lag = MAX_ANCHOR_LAG_S * fps

    # Blobs as arrays, with the body's own clutter dropped. After contact the
    # ball is several torso lengths clear of the hand, while the racket, the
    # shirt and the shoes all stay within about two -- and there are ~30 of
    # those per frame against the ball's one, so this is most of the speedup.
    pts = {}
    for f in frames:
        a = np.array(cand[f], float).reshape(-1, 2)
        if len(a):
            a = a[np.hypot(a[:, 0] - wrist_xy[0],
                           a[:, 1] - wrist_xy[1]) > MIN_CLEARANCE * torso]
        pts[f] = a

    best = None
    # Hypothesise a velocity from every surviving pair of detections in two
    # different frames, then see how much of the rest of the picture agrees.
    for ia, fa in enumerate(frames):
        A = pts[fa]
        if not len(A):
            continue
        for fb in frames[ia + 1:ia + 4]:
            B = pts[fb]
            if not len(B):
                continue
            gap = fb - fa
            V = (B[None, :, :] - A[:, None, :]) / gap        # (na, nb, 2)
            # Not named `step`: that is this function's own parameter, and
            # shadowing it here worked only because _candidates() had already
            # been called above.
            sp = np.hypot(V[..., 0], V[..., 1])
            elev = np.degrees(np.arctan2(-V[..., 1], np.abs(V[..., 0])))
            ok = ((sp >= lo_px) & (sp <= hi_px)
                  & (np.abs(elev) <= MAX_ELEVATION_DEG))
            for i, j in zip(*np.nonzero(ok)):
                pa, v = A[i], V[i, j]
                # Closest approach of this line to the hitting wrist, and when
                # it happens. Both have to be right: near the hand, at about
                # the moment of contact.
                vv = float(v @ v)
                if vv <= 0:
                    continue
                t_close = fa + float((wrist_xy - pa) @ v) / vv
                closest = pa + v * (t_close - fa)
                anchor = float(np.hypot(*(closest - wrist_xy))) / torso
                if anchor > MAX_ANCHOR_ERR or \
                        abs(t_close - contact) > max_lag:
                    continue
                # The racket-head test: where this line is at the contact
                # frame. A struck ball is a racket's length from the hand
                # there; the racket itself is not.
                at_contact = pa + v * (contact - fa)
                head = float(np.hypot(*(at_contact - wrist_xy))) / torso
                if not (MIN_HEAD_TORSO <= head <= MAX_HEAD_TORSO):
                    continue
                seen, res, hits = [], [], []
                for f in frames:
                    P = pts[f]
                    if not len(P):
                        continue
                    pred = pa + v * (f - fa)
                    d = np.hypot(P[:, 0] - pred[0], P[:, 1] - pred[1])
                    k = int(np.argmin(d))
                    if d[k] <= MAX_RESIDUAL_PX:
                        seen.append(f)
                        res.append(float(d[k]))
                        hits.append((f, P[k]))
                inl = _contiguous_run(seen, contact)
                if inl < MIN_INLIERS:
                    continue
                score = (inl, -float(np.mean(res)))
                if best is None or score > best[0]:
                    best = (score, v, inl, float(np.mean(res)),
                            anchor, t_close, head, hits)

    if best is None:
        m.rejected = "no-consistent-track"
        return m

    _, v, n_pts, res, anchor, t_close, head, hits = best
    m.contact_lag = float(t_close - contact)
    m.head_torso = head
    speed = float(np.hypot(*v)) * fps / px_per_m
    m.speed_ms = speed
    m.speed_kmh = speed * 3.6
    m.speed_torso = float(np.hypot(*v)) * fps / torso

    # How fast the ball's image step is shrinking, and the along-axis speed
    # that implies -- `f_px / px_per_m` being the ball's distance in metres,
    # so `decay x distance` is metres per frame straight away from the lens.
    # Recorded, not added: see the block comment on the constants.
    decay, n_decay = _step_decay(hits, v, contact)
    f_px = FOCAL_PX_PER_LONG_AXIS * max(info.width, info.height)
    if decay is not None:
        m.decay = decay
        m.decay_points = n_decay
        m.v_z_ms = decay * fps * f_px / px_per_m
    m.n_points = n_pts
    m.residual = res
    m.anchor_err = anchor
    m.direction_deg = float(np.degrees(np.arctan2(-v[1], v[0])))
    return m
