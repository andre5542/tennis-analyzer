"""Racket-head tracking via a general-purpose object detector.

Motion-differencing anchored to the wrist -- the same technique `ball.py` uses
for the toss -- does not work here. The whole arm-and-torso silhouette moves
against open sky during the swing and reaches nearly as far from the wrist as
the racket does, so "farthest moving thing" keeps landing on the hip, then the
collar, then the forearm, no matter how many known landmarks get excluded.

This instead uses MediaPipe's Object Detector task with a COCO-pretrained
model (`efficientdet_lite0`), which already knows "tennis racket" as a class
-- no training data, no new dependency (mediapipe is already required for
pose), just one more small model file alongside `pose_landmarker_full.task`.

It has a different failure mode: recall gaps, not false positives. It misses
a few consecutive frames where the racket is plainly visible but held nearly
edge-on to the camera, foreshortened thin, and its confidence there is low. That is a far better failure to have: a gap can be
bridged by interpolation, because the racket's neighbours immediately before
and after agree on roughly where it is. A confident wrong answer cannot be
told apart from a right one without checking every frame by hand, which is
what motion-diff actually cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ballspeed import MAX_SPEED_MS
from .crop import compute as _crop_compute
from .pose import PoseTrack
from .videoio import VideoInfo, extract_range

RACKET_CLASS = "tennis racket"
SCORE_THRESHOLD = 0.1

# The detected box must be gripped near the hand -- its nearest corner within
# this many torso lengths of the wrist -- or it is a different racket-shaped
# thing in frame (a second racket by the hopper, one leaning on the fence).
# 1.0 is generous: a real grip sits within a few cm of the wrist landmark,
# this just guards against picking up an unrelated detection elsewhere in the
# frame.
MAX_GRIP_DIST_TORSO = 1.0

# The search crop is deliberately more generous than the display crop
# (crop.compute's own defaults of 1.55/0.85): it has to hold the racket at full
# extension throughout the swing, not just at a checkpoint instant, and a
# tighter box that clips the racket during the fast part of the swing would
# cost recall for no benefit.
SEARCH_HEIGHT_FACTOR = 2.2
SEARCH_HEAD_BIAS = 0.9

# How long past the detected contact frame to keep searching. Long enough to
# catch the racket head's peak speed just after impact (measured: it lands
# within one frame of contact on every hand-checked serve), short enough to
# stay out of the follow-through where the racket swings back across the
# body and the grip-distance/box logic has not been checked against that
# motion. Seconds, not frames -- see CLAUDE.md on why a frame count silently
# changes meaning between 30 and 60 fps footage.
SEARCH_PAD_AFTER_CONTACT_S = 0.1


@dataclass
class RacketTrack:
    serve_index: int
    frames: np.ndarray   # frame numbers where a racket was found
    x: np.ndarray        # full-frame pixel coordinates of the racket tip
    y: np.ndarray
    score: np.ndarray    # the detector's own confidence, for filtering later

    @property
    def n(self) -> int:
        return len(self.frames)


def search_window(track: PoseTrack, info: VideoInfo, ev):
    """The frame range and player-centred crop to search for the racket in.

    Starts at trophy -- falling back to contact if trophy was not found,
    which yields a degenerate (too-short) window and `None` below rather
    than searching back into the ready stance -- and runs to
    `SEARCH_PAD_AFTER_CONTACT_S` past contact.

    Returns `(start_frame, n_frames, crop.CropBox)`, or `None` if the window
    is too short to be worth searching (fewer than 3 frames: the pose track
    likely does not cover this serve's swing at all).
    """
    contact_i = ev.contact - track.start_frame
    trophy_i = ev.frames.get("trophy", ev.contact) - track.start_frame
    pad = int(round(SEARCH_PAD_AFTER_CONTACT_S * track.fps))
    lo = max(0, trophy_i)
    hi = min(track.n_frames, contact_i + pad)
    if hi - lo < 3:
        return None
    start_frame = track.start_frame + lo
    n_frames = hi - lo
    window_frames = list(range(start_frame, start_frame + n_frames))
    box = _crop_compute(track, info.width, info.height, frames=window_frames,
                        height_factor=SEARCH_HEIGHT_FACTOR,
                        head_bias=SEARCH_HEAD_BIAS)
    return start_frame, n_frames, box


def detect(info: VideoInfo, start_frame: int, n_frames: int, work_dir,
           wrist_xy: np.ndarray, torso_px: float, serve_index: int = -1,
           model_path: str | Path = "models/efficientdet_lite0.tflite",
           crop: tuple[int, int, int, int] | None = None
           ) -> RacketTrack:
    """Track the racket tip across [start_frame, start_frame + n_frames).

    `wrist_xy` is (n_frames, 2) in full-frame pixel coordinates, aligned
    index-for-index with the requested range -- the same slice convention as
    `PoseTrack.xy`. Returned coordinates are full-frame too, regardless of
    `crop`.

    The "tip" reported is the detected box's own corner farthest from the
    wrist, on the same reasoning as the rejected motion-diff approach: the
    racket is gripped near the hand and extends away from it, so the far
    corner of a box that actually is the racket is a reasonable stand-in for
    the head. A box is not a point, so this is coarser than a true keypoint,
    but it is anchored to something the detector actually recognised, rather
    than to whatever pixel happened to be moving fastest.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    written = extract_range(info, start_frame, n_frames, work_dir,
                            prefix="rko_", quality=2, crop=crop)
    keys = sorted(written)
    grip_r = MAX_GRIP_DIST_TORSO * torso_px
    ox, oy = (crop[0], crop[1]) if crop is not None else (0, 0)

    options = vision.ObjectDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        score_threshold=SCORE_THRESHOLD,
        max_results=15,
    )

    frames, xs, ys, scores = [], [], [], []
    with vision.ObjectDetector.create_from_options(options) as detector:
        for f in keys:
            i = f - start_frame
            wx, wy = wrist_xy[i]
            if not (np.isfinite(wx) and np.isfinite(wy)):
                continue
            # Crop-local, to match the coordinates the detector will report.
            wx_c, wy_c = wx - ox, wy - oy
            img = cv2.imread(str(written[f]))
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(f / info.fps * 1000))
            res = detector.detect_for_video(mp_img, ts_ms)

            best = None
            for det in res.detections:
                if det.categories[0].category_name != RACKET_CLASS:
                    continue
                bb = det.bounding_box
                corners = np.array([
                    [bb.origin_x, bb.origin_y],
                    [bb.origin_x + bb.width, bb.origin_y],
                    [bb.origin_x, bb.origin_y + bb.height],
                    [bb.origin_x + bb.width, bb.origin_y + bb.height],
                ], dtype=np.float64)
                d_wrist = np.hypot(corners[:, 0] - wx_c, corners[:, 1] - wy_c)
                if d_wrist.min() > grip_r:
                    continue
                score = det.categories[0].score
                # Midpoint of the two farthest corners, not a single corner.
                order = np.argsort(d_wrist)[-2:]
                tx = float(corners[order, 0].mean())
                ty = float(corners[order, 1].mean())
                if best is None or score > best[0]:
                    best = (score, tx, ty)

            if best is not None:
                frames.append(f)
                scores.append(best[0])
                xs.append(best[1] + ox)
                ys.append(best[2] + oy)

    return RacketTrack(serve_index, np.array(frames),
                       np.array(xs, dtype=np.float64),
                       np.array(ys, dtype=np.float64), np.array(scores))


# How many consecutive missed frames to bridge by interpolation.
#
# Frames, and that is measured, not an oversight. The cached tracks say
# otherwise.
#
# The same in frames, so twice as long in seconds at 30 fps. Two effects
# cancel: a gap does last a fixed time, but 30 fps footage loses more frames
# to motion blur, and the detector needs the racket's oval profile (see the
# module docstring). Denominating this in seconds would be fitting the wrong
# model to the data.
#
# 8 is the p95 of the observed gap at both rates, and it is where the 30 fps
# behaviour is tuned.
#
# If footage ever goes to 120 fps, re-run that sweep before assuming either
# half still holds.
MAX_GAP_FRAMES = 8


def fill_gaps(track: RacketTrack, max_gap: int) -> RacketTrack:
    """Linearly interpolate the tip position across gaps of `max_gap` frames
    or fewer, so a short recall miss (the racket held edge-on, foreshortened
    thin -- see module docstring) does not read as "not found" when its
    neighbours on both sides agree on roughly where it is. Gaps wider than
    that, or at either end of the track, are left as real absences rather
    than guessed at.
    """
    if track.n < 2:
        return track
    frames = np.arange(track.frames[0], track.frames[-1] + 1)
    x = np.interp(frames, track.frames, track.x)
    y = np.interp(frames, track.frames, track.y)
    has = np.zeros(len(frames), dtype=bool)
    has[track.frames - track.frames[0]] = True

    keep = has.copy()
    gap_start = None
    for i, present in enumerate(has):
        if not present and gap_start is None:
            gap_start = i
        elif present and gap_start is not None:
            if i - gap_start <= max_gap:
                keep[gap_start:i] = True
            gap_start = None

    score = np.full(len(frames), np.nan)
    score[has] = track.score
    return RacketTrack(track.serve_index, frames[keep], x[keep], y[keep],
                       score[keep])


# Fewer raw (non-interpolated) detections before contact than this and the
# window is trusted too little to report a drop frame from -- an argmax over
# 1-2 points is not a measurement of where the racket is lowest, it is just
# wherever those 1-2 points happened to be.
MIN_RAW_FOR_DROP = 3

# How long before contact the tip may be at its lowest. A little more than
# `events.DROP_RANGE_S` leaves the forearm, so that its edge is not an answer.
SEARCH_DROP_S = 0.26


def refine_drop(ev, racket_track: RacketTrack | None,
                max_gap: int = MAX_GAP_FRAMES) -> int | None:
    """The frame the racket is actually lowest before contact, replacing the
    elbow-based `ev.frames["racket_drop"]` when there is enough coverage to
    trust it. Returns `None` (not a guess) otherwise -- callers keep the
    existing elbow-based frame in that case.

    Deliberately NOT gated on the tip being below the shoulder, even though
    that is what makes those picks obviously wrong. Drop depth is the fault
    being measured, so a gate on depth would reject the shallow drops it
    exists to find -- the same mistake as the racket-drop gate that keyed on
    elbow flexion (see CLAUDE.md). Run-closure is a property of the
    tracking, which the player's technique does not touch.

    Nor is when it happens, near enough: looked for only while the racket can
    be down there at all. At 25 fps the detector lost it in just those frames,
    edge-on and blurred, and the lowest it had seen was the trophy.
    """
    if racket_track is None:
        return None
    raw_pre = racket_track.frames < ev.contact
    if raw_pre.sum() < MIN_RAW_FOR_DROP:
        return None
    filled = fill_gaps(racket_track, max_gap)
    pre = filled.frames < ev.contact
    fps = getattr(ev, "fps", 0.0)
    if fps:
        pre &= filled.frames >= ev.contact - SEARCH_DROP_S * fps
    if not pre.any():
        return None
    f, y = filled.frames[pre], filled.y[pre]
    i = int(np.argmax(y))
    if i == len(f) - 1 or f[i + 1] - f[i] != 1:
        return None
    if fps and i == 0:
        return None                 # still coming down when first looked at
    return int(f[i])


def tip_at(track: RacketTrack, frame: int,
          max_gap: int = MAX_GAP_FRAMES) -> tuple[float, float] | None:
    """The racket tip's position at a specific frame, from the filled track
    (see `fill_gaps`) -- for reading a position off a checkpoint frame
    `refine_drop` already chose, rather than re-deriving the same fill.
    """
    filled = fill_gaps(track, max_gap)
    idx = np.searchsorted(filled.frames, frame)
    if idx < len(filled.frames) and filled.frames[idx] == frame:
        return float(filled.x[idx]), float(filled.y[idx])
    return None


def save(tracks: list[RacketTrack], dest: Path) -> Path:
    """Persist tracks, padding to a common length -- same scheme as
    `pose.save`, for the same reason: windows near either end of a session
    come back short, so a plain stack fails without padding.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not tracks:
        np.savez_compressed(dest, serve_index=np.zeros(0, int))
        return dest

    max_t = max(t.n for t in tracks)

    def pad(a: np.ndarray, fill: float) -> np.ndarray:
        if a.shape[0] == max_t:
            return a
        return np.concatenate([a, np.full(max_t - a.shape[0], fill, a.dtype)])

    np.savez_compressed(
        dest,
        serve_index=np.array([t.serve_index for t in tracks]),
        n=np.array([t.n for t in tracks]),
        frames=np.stack([pad(t.frames.astype(np.float64), np.nan) for t in tracks]),
        x=np.stack([pad(t.x, np.nan) for t in tracks]),
        y=np.stack([pad(t.y, np.nan) for t in tracks]),
        score=np.stack([pad(t.score, np.nan) for t in tracks]),
    )
    return dest


def load(path: Path) -> list[RacketTrack]:
    if not Path(path).exists():
        return []
    z = np.load(path)
    if z["serve_index"].size == 0:
        return []
    return [
        RacketTrack(int(si), frames[:n].astype(np.int64), x[:n], y[:n], score[:n])
        for si, n, frames, x, y, score in zip(
            z["serve_index"], z["n"], z["frames"], z["x"], z["y"], z["score"])
    ]


@dataclass
class SpeedResult:
    speed_torso: float   # torso-lengths/sec, camera-distance-free
    speed_ms: float | None    # None when px_per_m is not available
    frame_a: int
    frame_b: int


# Confidence floor for the two frames a speed is measured between.
MIN_SPEED_SCORE = 0.2

# Below this frame rate, peak racket-head speed is not a lower-precision
# version of the same measurement -- it is measuring something else. The true
# peak is a single-frame spike (see docstring below), so halving the sample
# rate does not add noise to it, it changes what gets sampled.
MIN_SPEED_FPS = 45.0


# A racket head cannot be faster than the ball it strikes, so nothing above the
# fastest ball `ballspeed` accepts is a racket. Such a value is flagged, not
# dropped: one alone is a bad pair of sightings, a whole session of them is a
# bad px/m, and either way whoever reads the number has to be told.
MAX_HEAD_KMH = MAX_SPEED_MS * 3.6


def head_speed_flag(kmh) -> str:
    """"" or how many of these head speeds are impossible, for a CSV cell."""
    v = [x for x in kmh if x is not None]
    n = sum(x > MAX_HEAD_KMH for x in v)
    return f"{n} of {len(v)} over {MAX_HEAD_KMH:.0f} km/h" if n else ""


def peak_head_speed(track: RacketTrack, fps: float, torso_px: float,
                    px_per_m: float | None = None) -> SpeedResult | None:
    """Peak racket-head speed near contact, from consecutive *raw*
    detections only (never `fill_gaps`'s interpolated points -- a straight
    line between two real sightings has no speed information of its own).

    Returns `None` outright below `MIN_SPEED_FPS` -- see its comment. This
    is not the same kind of gate as `MIN_RAW_FOR_DROP` or the confidence
    floor below, which withhold a measurement for lack of evidence; this
    withholds it because the footage cannot support the measurement at all,
    regardless of how much of it there is.
    """
    if fps < MIN_SPEED_FPS:
        return None
    order = np.argsort(track.frames)
    f, x, y, sc = (track.frames[order], track.x[order], track.y[order],
                  track.score[order])
    best = None
    for i in range(1, len(f)):
        if f[i] - f[i - 1] != 1:
            continue  # only truly consecutive frames carry a clean dt
        if sc[i - 1] < MIN_SPEED_SCORE or sc[i] < MIN_SPEED_SCORE:
            continue
        d_px = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
        if best is None or d_px > best[2]:
            best = (int(f[i - 1]), int(f[i]), d_px)

    if best is None:
        return None
    a, b, d_px = best
    d_px_per_s = d_px * fps
    return SpeedResult(
        speed_torso=d_px_per_s / torso_px,
        speed_ms=(d_px_per_s / px_per_m if px_per_m else None),
        frame_a=a, frame_b=b,
    )
