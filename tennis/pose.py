"""MediaPipe pose, run only inside short windows around detected serves.

Two passes per window: a cheap low-res frame-difference to find where the
player actually is, then full-res pose inside that ROI. Feeding the model a
tight crop is what makes a player occupying ~35% of frame height tractable --
run full-frame and the landmarks are mush, plus the detector can latch onto
people beyond the fence.
"""
from __future__ import annotations

import os
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .videoio import VideoInfo

# BlazePose 33-landmark indices we actually use.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

N_LANDMARKS = 33

SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

# The twelve landmarks the skeleton actually joins up, and the same edges
# re-indexed against that shorter list. The report ships landmarks per strip
# frame so the browser can draw the skeleton live, and sending all 33 when 12
# are drawn would have tripled that payload for nothing.
SKELETON_JOINTS = sorted({j for e in SKELETON for j in e})
SKELETON_EDGES = [(SKELETON_JOINTS.index(a), SKELETON_JOINTS.index(b))
                  for a, b in SKELETON]


def image_size(path) -> tuple[int, int] | None:
    """(width, height) of an image, from its header alone."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def strip_landmarks(xy: np.ndarray, start_frame: int, frames: list[int],
                    crop: tuple[int, int, int, int],
                    size: tuple[int, int] | None = None) -> dict:
    """Skeleton landmarks per frame, in one crop's own pixel space.

    Shipped with the HTML report so the browser can draw the skeleton over
    whichever frame is showing, and turn it off again. The alternative --
    burning it into the JPEGs, which is what `report.py --overlay` does --
    cannot be a toggle without keeping two copies of every strip frame, and it
    overwrites the plain frame it draws on.

    Coordinates are relative to the crop and rounded to whole pixels, so the
    canvas can adopt the frame's own dimensions as its coordinate system and
    needs no scaling arithmetic. Undetected joints are null rather than
    dropped, which keeps every row the same shape.

    Pass `size` measured from a written frame rather than letting it fall back
    to the crop box: ffmpeg rounds crop dimensions down to even numbers for
    chroma subsampling, so a 491-wide box yields a 490-wide JPEG and the
    canvas ends up fractionally out of register with the picture under it.
    """
    x0, y0, x1, y1 = crop
    w, h = size if size else (x1 - x0, y1 - y0)
    n = xy.shape[0]
    rows: list[list[int | None]] = []
    for f in frames:
        i = f - start_frame
        if not (0 <= i < n):
            rows.append([None] * (2 * len(SKELETON_JOINTS)))
            continue
        row: list[int | None] = []
        for j in SKELETON_JOINTS:
            x, y = xy[i, j]
            if np.isfinite(x) and np.isfinite(y):
                row += [int(round(x - x0)), int(round(y - y0))]
            else:
                row += [None, None]
        rows.append(row)
    return {"w": w, "h": h, "j": rows}


# Opt-in correct torso and body height, for measuring the comparability break
# before deciding on it (CLAUDE.md, "torso_length is not a torso"). Off by
# default, so no published number moves.
TRUE_TORSO = os.environ.get("TENNIS_TRUE_TORSO") == "1"


def _true_nanmean(a: np.ndarray) -> np.ndarray:
    """What `_nanmean` is meant to compute: the mean over the landmark axis,
    NaN where every landmark in the row is NaN, without a warning."""
    with np.errstate(invalid="ignore"):
        cnt = np.isfinite(a).sum(axis=1)
        tot = np.nansum(a, axis=1)
        out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out.astype(np.float32)


def _nanmean(a: np.ndarray) -> np.ndarray:
    """nanmean over axis 1 that returns NaN for all-NaN rows without warning.

    KNOWN BUG, left in place on purpose (CLAUDE.md, "torso_length is not a
    torso"). For a (T, 2, 2) input `valid` below is (T, 2), so `a[valid]`
    selects single landmarks and the mean averages each one's x with its own
    y, instead of averaging the two landmarks. `torso_length()` therefore
    reads ~0.68 of the true shoulder-to-hip distance. Fixing it moves every
    torso-normalised number in the repo; do that as a labelled comparability
    break, not in passing.
    """
    if TRUE_TORSO:
        return _true_nanmean(a)
    valid = np.isfinite(a).any(axis=1)
    out = np.full((a.shape[0], a.shape[2]), np.nan, np.float32)
    if valid.any():
        out[valid] = np.nanmean(a[valid], axis=1)
    return out


@dataclass
class PoseTrack:
    """Landmarks for one serve window, in full-frame pixel coordinates."""
    serve_index: int
    start_frame: int
    fps: float
    xy: np.ndarray          # (T, 33, 2) pixels; NaN where not detected
    visibility: np.ndarray  # (T, 33)
    roi: tuple[int, int, int, int]   # x0, y0, x1, y1 in full-frame pixels

    @property
    def n_frames(self) -> int:
        return self.xy.shape[0]

    @property
    def detection_rate(self) -> float:
        return float(np.isfinite(self.xy[:, 0, 0]).mean()) if self.n_frames else 0.0

    def torso_length(self) -> np.ndarray:
        """Shoulder-to-hip distance per frame; our scale-invariance unit."""
        with np.errstate(invalid="ignore"):
            sh = _nanmean(self.xy[:, [L_SHOULDER, R_SHOULDER]])
            hp = _nanmean(self.xy[:, [L_HIP, R_HIP]])
        return np.linalg.norm(sh - hp, axis=1)

    def body_height(self) -> np.ndarray:
        """Nose-to-ankle pixel height, used to normalise crop scale."""
        with np.errstate(invalid="ignore"):
            ank = _nanmean(self.xy[:, [L_ANKLE, R_ANKLE]])
        return np.abs(ank[:, 1] - self.xy[:, NOSE, 1])


def _decode_window(info: VideoInfo, start_frame: int, n_frames: int,
                   width: int | None = None) -> np.ndarray:
    """Decode a contiguous run of frames as RGB via one ffmpeg call.

    Buffers the lot, so only call it downscaled. Pass B streams instead --
    see `_iter_window_crop`.
    """
    w = width or info.width
    h = int(round(info.height * w / info.width))
    h -= h % 2

    proc = subprocess.run(
        ["ffmpeg", "-v", "error",
         "-ss", f"{start_frame / info.fps:.4f}", "-i", str(info.path),
         "-frames:v", str(n_frames),
         "-vf", f"scale={w}:{h}", "-pix_fmt", "rgb24",
         "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    )
    buf = np.frombuffer(proc.stdout, np.uint8)
    usable = (len(buf) // (w * h * 3)) * w * h * 3
    return buf[:usable].reshape(-1, h, w, 3)


def _iter_window_crop(info: VideoInfo, start_frame: int, n_frames: int,
                      crop: tuple[int, int, int, int]) -> Iterator[np.ndarray]:
    """Yield the ROI of each frame in a window, one at a time.

    Whole frames for a few seconds of 1080p run to hundreds of MB. `analyse_clip`
    already chunks for exactly this reason and says so in its docstring.

    Two changes, both of which only work because pass A has already found the
    ROI: ffmpeg does the crop, so what crosses the pipe is the box rather than
    the frame, and the frames are read one at a time rather than buffered.
    Resident memory becomes one crop -- a few hundred KB -- instead of the
    window.

    `-ss` before `-i` seeks on the input, the same as `_decode_window`, so the
    frame the first yield corresponds to is unchanged.

    The `scale` in front of the `crop` is not redundant and must not be
    dropped.

      - ffmpeg rounds a bare `crop` down to even dimensions for chroma
        alignment, so a 655x1029 box yields 654x1028. `strip_landmarks`
        already documents that rounding for JPEG output. Here it is worse than
        cosmetic: this reads fixed-size frames off a pipe, so a short frame
        slides every subsequent one and the landmarks turn to noise -- pose
        detection fell from 447 frames of a 449-frame window to 50, with the
        ROI identical, which is what caught it.
      - the pixels differ anyway, by a mean of 3.6/255, because a bare crop
        converts yuv420p to rgb24 through the plain format converter while
        `_decode_window` goes through swscale. With the scale in front the
        crop is pixel-identical to the numpy slice it replaced.
    """
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error",
         "-ss", f"{start_frame / info.fps:.4f}", "-i", str(info.path),
         "-frames:v", str(n_frames),
         "-vf", f"scale={info.width}:{info.height},crop={w}:{h}:{x0}:{y0}",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    frame_bytes = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


# How far the box pose works in reaches past what moved, as a multiple of it.
# 1.35 cut the hand off at full reach: what moves hardest is found by a
# percentile, and on the public side sample that box stopped at the forearm. The
# wrist was then guessed, and the arm at contact read 160 degrees for a picture
# that shows 148, anywhere from 145 to 169 as the framing changed. From about
# 1.6 up every size gives the same answer, to a degree, and it costs nothing: the
# model shrinks whatever it is given to the same few pixels.
ROI_PAD = 1.8

# From behind, the racket arm passes behind the head and the usual model then
# follows the tossing arm: on the three serves of the public rear sample, in 12
# to 18% of the pictures around the swing. MediaPipe's own larger model does so
# in 0 to 1%, and the arm it reads stays within 1 to 5 degrees between takes
# instead of up to 20. It takes about twice as long. From the side the two agree.
MODEL_OF_ANGLE = {"rear": "heavy"}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{0}/float16/1/pose_landmarker_{0}.task")
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def model_name(angle: str) -> str:
    return MODEL_OF_ANGLE.get(angle, "full")


def model_for(angle: str) -> Path:
    """The model file for footage from `angle`, fetched the first time."""
    name = model_name(angle)
    path = MODEL_DIR / f"pose_landmarker_{name}.task"
    if not path.exists():
        print(f"  downloading the {name} pose model, once", flush=True)
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL.format(name), part)
        part.replace(path)
    return path


def _motion_roi(frames: np.ndarray, pad: float = ROI_PAD) -> tuple[int, int, int, int]:
    """Bounding box of moving pixels across a window, expanded by `pad`.

    The expansion and the collapse check below follow the same shape as
    antoinekeller/tennis_shot_recognition's RoI handling.
    """
    gray = frames.mean(axis=3)
    diff = np.abs(np.diff(gray, axis=0)).max(axis=0)

    thresh = max(12.0, float(np.percentile(diff, 99.0)))
    ys, xs = np.nonzero(diff > thresh)

    h, w = diff.shape
    if len(xs) < 20:                       # nothing moved - fall back to full frame
        return 0, 0, w, h

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = (x1 - x0) * pad, (y1 - y0) * pad

    # A serve is tall and narrow; enforce a portrait-ish minimum so the racket
    # arm at full extension can't fall outside the crop.
    bh = max(bh, 120.0)
    bw = max(bw, bh * 0.55)

    return (max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2)),
            min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2)))


def analyse_windows(info: VideoInfo, windows: list[tuple[int, int, int]],
                    model_path: str | Path, progress=None,
                    checkpoint=None, checkpoint_every: int = 25
                    ) -> list[PoseTrack]:
    """Run pose over `windows` of (serve_index, start_frame, n_frames).

    `checkpoint(tracks)` is called periodically so a failure late in a long
    batch doesn't discard everything computed so far -- pose is by far the
    most expensive stage and re-running it is minutes, not seconds.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    tracks: list[PoseTrack] = []

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for n, (serve_index, start_frame, n_frames) in enumerate(windows):
            # Pass A: locate the player cheaply.
            small = _decode_window(info, start_frame, n_frames, width=320)
            if small.shape[0] == 0:
                continue
            sx0, sy0, sx1, sy1 = _motion_roi(small)

            scale = info.width / 320
            x0, y0 = int(sx0 * scale), int(sy0 * scale)
            x1, y1 = int(sx1 * scale), int(sy1 * scale)

            # Pass B: full-res pose inside the ROI, streamed a frame at a
            # time and cropped by ffmpeg. See `_iter_window_crop`.
            #
            # T is not known up front any more, so the arrays are grown to
            # `n_frames` and trimmed to what actually arrived -- ffmpeg
            # returns fewer frames than asked for at the end of a file, which
            # the old `full.shape[0]` picked up for free.
            xy = np.full((n_frames, N_LANDMARKS, 2), np.nan, np.float32)
            vis = np.zeros((n_frames, N_LANDMARKS), np.float32)

            crop_w, crop_h = x1 - x0, y1 - y0
            T = 0
            for t, crop in enumerate(
                    _iter_window_crop(info, start_frame, n_frames,
                                      (x0, y0, x1, y1))):
                if t >= n_frames:
                    break
                T = t + 1
                crop = np.ascontiguousarray(crop)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                # Timestamps must increase monotonically across the whole
                # landmarker lifetime, not just within one window.
                ts_ms = int((start_frame + t) / info.fps * 1000) + n * 1_000_000
                result = landmarker.detect_for_video(image, ts_ms)

                if not result.pose_landmarks:
                    continue
                for j, lm in enumerate(result.pose_landmarks[0]):
                    xy[t, j] = (x0 + lm.x * crop_w, y0 + lm.y * crop_h)
                    vis[t, j] = lm.visibility

            tracks.append(PoseTrack(
                serve_index=serve_index, start_frame=start_frame,
                fps=info.fps, xy=xy[:T], visibility=vis[:T],
                roi=(x0, y0, x1, y1),
            ))
            if progress:
                progress(n + 1, len(windows))
            if checkpoint and (n + 1) % checkpoint_every == 0:
                checkpoint(tracks)

    return tracks


def analyse_clip(info: VideoInfo, model_path: str | Path,
                 chunk_frames: int = 90, progress=None,
                 start: int = 0, n_frames: int | None = None) -> PoseTrack:
    """One continuous track over a whole video, or a segment of one.

    The serve pipeline knows where to look before it runs pose, because audio
    segmentation has already found the serves. A rally against a wall has no
    such structure -- the shots are what we are trying to find -- so pose has
    to cover everything.

    Chunked because `analyse_windows` decodes a whole window into memory at
    full resolution: 1704 frames of 1080p is 10.6 GB. Each chunk gets its own
    motion ROI, which is a feature here rather than a compromise, since a
    player working a wall moves around far more than a server does.
    """
    # `start`/`n_frames` select a segment, for reference clips where one
    # camera angle occupies a time range of a longer video.
    start = max(0, int(start))
    end = info.n_frames if n_frames is None else min(info.n_frames,
                                                     start + int(n_frames))
    windows = [(i, s, min(chunk_frames, end - s))
               for i, s in enumerate(range(start, end, chunk_frames))]
    windows = [w for w in windows if w[2] > 0]
    parts = analyse_windows(info, windows, model_path, progress=progress)
    if not parts:
        raise ValueError("pose found nothing in this clip")

    parts.sort(key=lambda t: t.start_frame)
    first = parts[0]
    n = parts[-1].start_frame + parts[-1].n_frames - first.start_frame
    xy = np.full((n, N_LANDMARKS, 2), np.nan, np.float32)
    vis = np.zeros((n, N_LANDMARKS), np.float32)
    for p in parts:
        o = p.start_frame - first.start_frame
        xy[o:o + p.n_frames] = p.xy
        vis[o:o + p.n_frames] = p.visibility

    rois = np.array([p.roi for p in parts])
    roi = (int(rois[:, 0].min()), int(rois[:, 1].min()),
           int(rois[:, 2].max()), int(rois[:, 3].max()))
    return PoseTrack(serve_index=0, start_frame=first.start_frame,
                     fps=info.fps, xy=xy, visibility=vis, roi=roi)


def save(tracks: list[PoseTrack], dest: Path, model: str = "full",
         mended: bool = False) -> Path:
    """Persist tracks, padding to a common length. `mended` when their legs have
    been told apart already (tennis/legs.py).

    Windows near either end of a video come back short -- a serve 0.4 s from
    the final frame cannot yield a full window -- so track lengths differ and
    a plain stack fails. Pad to the longest and record true lengths.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not tracks:
        np.savez_compressed(dest, serve_index=np.zeros(0, int))
        return dest

    max_t = max(t.n_frames for t in tracks)

    def pad(a: np.ndarray, fill: float) -> np.ndarray:
        if a.shape[0] == max_t:
            return a
        block = np.full((max_t - a.shape[0],) + a.shape[1:], fill, np.float32)
        return np.concatenate([a, block], axis=0)

    np.savez_compressed(
        dest,
        serve_index=np.array([t.serve_index for t in tracks]),
        start_frame=np.array([t.start_frame for t in tracks]),
        n_frames=np.array([t.n_frames for t in tracks]),
        roi=np.array([t.roi for t in tracks]),
        fps=tracks[0].fps, roi_pad=ROI_PAD, model=model, mended=mended,
        xy=np.stack([pad(t.xy, np.nan) for t in tracks]),
        visibility=np.stack([pad(t.visibility, 0.0) for t in tracks]),
    )
    return dest


def model_used(path: Path) -> str:
    """Which pose model these landmarks came from; "" when there are none."""
    if not path.exists():
        return ""
    z = np.load(path)
    return str(z["model"]) if "model" in z else "full"


def current(path: Path, angle: str = "side") -> bool:
    """Were these landmarks read the way footage from `angle` is read now?

    A narrower box (ROI_PAD) or another model (MODEL_OF_ANGLE) moves the numbers
    at contact, so a cache from before must not be mixed with new sessions.
    """
    if model_used(path) != model_name(angle):
        return False
    z = np.load(path)
    return "roi_pad" in z and float(z["roi_pad"]) == ROI_PAD


def mended(path: Path) -> bool:
    """Have the legs in this cache been through `legs.mend`?"""
    z = np.load(path)
    return "mended" in z and bool(z["mended"])


def load(path: Path) -> list[PoseTrack]:
    z = np.load(path)
    if z["serve_index"].size == 0:
        return []
    lengths = (z["n_frames"] if "n_frames" in z
               else np.full(len(z["serve_index"]), z["xy"].shape[1]))
    return [
        PoseTrack(serve_index=int(si), start_frame=int(sf), fps=float(z["fps"]),
                  xy=xy[:n], visibility=v[:n], roi=tuple(int(k) for k in roi))
        for si, sf, n, roi, xy, v in zip(
            z["serve_index"], z["start_frame"], lengths,
            z["roi"], z["xy"], z["visibility"])
    ]
