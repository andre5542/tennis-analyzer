"""Cheap whole-video motion signal, used to gate audio transients.

The camera is tripod-static, so frame differencing isolates the player almost
perfectly. This runs at 1/6 resolution over the full video and costs far less
than pose, which is what lets us confine pose to a few dozen short windows.

We track the bounding box of moving pixels rather than just a centroid. The
distinction matters: a centroid rewards anything that fills the frame, so
walking past the camera scores like a serve. The *top edge* of the motion box
is what a serve uniquely produces -- a racket at full extension, higher than
anything else in the session -- and the box height tells us how close the
player is, which lets us reject near-camera walk-bys outright.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .videoio import VideoInfo, iter_gray

DIFF_THRESHOLD = 12          # 8-bit levels; above sensor noise on this footage


@dataclass
class MotionTrace:
    energy: np.ndarray            # per-frame mean abs difference
    centroid_y: np.ndarray        # normalised 0..1, 0 = top of frame
    centroid_x: np.ndarray
    top_y: np.ndarray             # highest moving pixel, normalised 0..1
    bottom_y: np.ndarray
    box_h: np.ndarray             # motion box height, normalised; proximity proxy
    box_w: np.ndarray
    fps: float

    def window(self, t0: float, t1: float, field: str = "energy") -> np.ndarray:
        arr = getattr(self, field)
        a = max(0, int(t0 * self.fps))
        b = min(len(arr), int(t1 * self.fps))
        return arr[a:b] if b > a else np.zeros(0)

    def at(self, t: float, field: str = "top_y", radius: int = 2) -> float:
        arr = getattr(self, field)
        f = int(round(t * self.fps))
        lo, hi = max(0, f - radius), min(len(arr), f + radius + 1)
        return float(arr[lo:hi].mean()) if hi > lo else float("nan")


def compute(info: VideoInfo, width: int = 320, progress=None) -> MotionTrace:
    cols = {k: [] for k in
            ("energy", "cy", "cx", "top", "bottom", "bh", "bw")}
    prev: np.ndarray | None = None

    def push(energy, cy, cx, top, bottom, bh, bw):
        cols["energy"].append(energy)
        cols["cy"].append(cy)
        cols["cx"].append(cx)
        cols["top"].append(top)
        cols["bottom"].append(bottom)
        cols["bh"].append(bh)
        cols["bw"].append(bw)

    for i, frame in enumerate(iter_gray(info, width=width)):
        if prev is None:
            prev = frame.astype(np.int16)
            push(0.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0)
            continue

        cur = frame.astype(np.int16)
        diff = np.abs(cur - prev).astype(np.float32)
        prev = cur

        h, w = diff.shape
        moving = diff > DIFF_THRESHOLD
        weight = diff[moving]
        total = weight.sum()

        if total <= 0 or moving.sum() < 10:
            # Carry the previous geometry forward rather than emitting a
            # spurious box; a still frame has no meaningful extent.
            push(float(diff.mean()), cols["cy"][-1], cols["cx"][-1],
                 cols["top"][-1], cols["bottom"][-1], 0.0, 0.0)
            continue

        ys, xs = np.nonzero(moving)

        # Percentiles, not min/max: a single hot pixel or a shaking leaf
        # shouldn't define the top of the box.
        top = float(np.percentile(ys, 1.0)) / h
        bottom = float(np.percentile(ys, 99.0)) / h
        left = float(np.percentile(xs, 1.0)) / w
        right = float(np.percentile(xs, 99.0)) / w

        push(
            float(diff.mean()),
            float((ys * weight).sum() / total / h),
            float((xs * weight).sum() / total / w),
            top, bottom, max(0.0, bottom - top), max(0.0, right - left),
        )

        if progress and i % 500 == 0:
            progress(i)

    f32 = lambda k: np.asarray(cols[k], np.float32)  # noqa: E731
    return MotionTrace(
        energy=f32("energy"), centroid_y=f32("cy"), centroid_x=f32("cx"),
        top_y=f32("top"), bottom_y=f32("bottom"),
        box_h=f32("bh"), box_w=f32("bw"), fps=info.fps,
    )
