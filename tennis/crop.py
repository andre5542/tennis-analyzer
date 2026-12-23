"""Scale-normalised portrait crops.

Two clips shot from different distances must produce cells where the player
is the *same size*, or the contact sheet compares framing instead of
mechanics. So the crop is sized as a multiple of the player's measured pixel
height and then resampled to a fixed output -- position and scale both
normalised, not just position.

Consequence, as expected in the brief: footage shot from further back is
upscaled and looks softer. That is the correct trade. Comparability is the
point of the sheet; sharpness is not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import pose as P
from .pose import PoseTrack

OUTPUT_SIZE = (720, 960)     # w, h - 3:4 portrait


@dataclass
class CropBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1


def _valid(a: np.ndarray) -> np.ndarray:
    return a[np.isfinite(a)]


def compute(track: PoseTrack, frame_w: int, frame_h: int,
            frames: list[int] | None = None,
            height_factor: float = 1.55,
            head_bias: float = 0.85,
            aspect: float = OUTPUT_SIZE[0] / OUTPUT_SIZE[1]) -> CropBox:
    """Portrait box around the player, sized from their own pixel height.

    `frames` restricts the measurement to the checkpoint span. That matters:
    measuring over the whole window would include walking to collect balls,
    inflating the box and shrinking the player in the output.
    """
    xy = track.xy
    if frames:
        idx = [f - track.start_frame for f in frames
               if 0 <= f - track.start_frame < track.n_frames]
        if idx:
            xy = xy[idx]

    xs, ys = _valid(xy[:, :, 0]), _valid(xy[:, :, 1])
    if xs.size < 4 or ys.size < 4:
        side = int(min(frame_w, frame_h) * 0.6)
        return CropBox(0, 0, int(side * aspect), side)

    # Player height from the landmarks we trust most at distance, with the
    # racket arm's reach included via the topmost landmark seen.
    top = float(np.percentile(ys, 1))
    bottom = float(np.percentile(ys, 99))
    body_h = max(bottom - top, 40.0)

    box_h = body_h * height_factor
    box_w = box_h * aspect

    # Horizontal centre from the hips, which barely move during a serve;
    # the shoulders and arms swing a long way and would drag the box.
    hips = xy[:, [P.L_HIP, P.R_HIP], 0]
    cx = float(np.nanmedian(hips)) if np.isfinite(hips).any() else float(np.median(xs))

    # Landmarks stop at the wrist, but the racket reaches ~0.4 body-heights
    # past it. Everything that overflows a serve crop is above the player --
    # racket at extension, racket dropped behind the head -- never below, so
    # the spare height goes overwhelmingly up rather than being split evenly.
    extra = box_h - body_h
    x0, y0 = cx - box_w / 2, top - extra * head_bias

    # Slide back inside the frame rather than clipping, so the output keeps a
    # constant aspect and the player stays the same size in every cell.
    x0 = min(max(0.0, x0), max(0.0, frame_w - box_w))
    y0 = min(max(0.0, y0), max(0.0, frame_h - box_h))
    box_w = min(box_w, frame_w)
    box_h = min(box_h, frame_h)

    # One pixel is invisible, but the two sizes disagreeing at all is the kind
    # of thing that is only ever noticed once it has grown, so make the request
    # one ffmpeg can satisfy exactly.
    w = int(box_w) & ~1
    h = int(box_h) & ~1
    return CropBox(int(x0), int(y0), int(x0) + w, int(y0) + h)


def blur_score(image: np.ndarray, wrist_xy: tuple[float, float] | None = None,
               radius: int = 90) -> float:
    """Variance of Laplacian, restricted to a box around the wrist.

    Scored over the whole crop this is dominated by static background texture
    -- the fence here is a strong, permanently sharp grid -- and would happily
    rank a frame with a smeared arm as the sharpest of the set.
    """
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

    if wrist_xy is not None and np.all(np.isfinite(wrist_xy)):
        h, w = gray.shape
        cx, cy = int(wrist_xy[0]), int(wrist_xy[1])
        x0, x1 = max(0, cx - radius), min(w, cx + radius)
        y0, y1 = max(0, cy - radius), min(h, cy + radius)
        if x1 - x0 > 20 and y1 - y0 > 20:
            gray = gray[y0:y1, x0:x1]

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
