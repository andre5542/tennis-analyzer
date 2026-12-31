"""Check the audio-derived contact frame against the ball itself.

The audio-to-contact delay is per session, by the toss (`tennis/timing.py`) or set
by hand (`offset.txt`). This is how to tell whether it is right, without trusting
the thing being checked: it uses neither the audio nor the
pose, only the pixels.

The ball is in free flight either side of the strike, so its second difference
sits near gravity -- about 0.1 px/frame^2 on this footage. The strike reverses
its velocity inside a single frame, so |p[k+1] - 2p[k] + p[k-1]| jumps by more
than an order of magnitude at contact and nowhere else in the window. The peak
of that curve is contact.

It answers on well under half the serves, and that is the honest result rather
than a defect to tune away -- the ball has to be visible and moving against a
background it contrasts with. Under floodlights it answers on none at all,
because motion blur smears the ball into the sky. Read the median delta over
the serves it does answer on, and ignore the rest.

SIDE VIEWS ONLY, for the same reason ball speed is side-only: from behind, the
struck ball leaves along the camera's own axis, so the trajectory break that
this whole method rests on is barely in the image plane at all.

A positive delta means contact happens LATER than the pipeline thinks, so a
hand-set offset should be reduced by that many frames.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from tennis import videoio
from tennis.ball import BALL_HI, BALL_LO

ROOT = Path(__file__).resolve().parent

# BALL_LO/BALL_HI were measured here and now live in `tennis/ball.py`, which
# also uses them to find the tossed ball. One definition, because the two
# modules had drifted into contradicting each other: ball.py's docstring said
# colour could not separate the ball from the sky while this file had been
# doing exactly that for ten days.

# A ball is 6-400 px at these filming distances. Below that is sensor noise in
# the foliage; above it is a shirt, a ball basket or a court line.
MIN_AREA, MAX_AREA = 6, 400

# Frames either side of the nominal contact to search.
SPAN = 7

# The impact peak must stand this far above the median of its own window. Free
# flight is smooth, so a real strike clears this by 20x or more; the values
# just above 1 are windows where the ball was never really tracked and the
# "peak" is detection jitter.
# 17. The gate sits in that empty band.
MIN_PEAK_RATIO = 8.0

# Fewer ball fixes than this in a 15-frame window means it was never tracked.
MIN_BLOBS = 6


def ball_xy(bgr: np.ndarray) -> tuple[float, float]:
    """Centroid of the most ball-like blob in a frame, or NaN."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_LO, BALL_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    best, best_score = None, -1.0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (MIN_AREA <= a <= MAX_AREA) or w == 0 or h == 0:
            continue
        # Round, and among the round ones the biggest.
        score = a * min(w, h) / max(w, h)
        if score > best_score:
            best, best_score = cent[i], score
    return (float(best[0]), float(best[1])) if best is not None else (np.nan, np.nan)


def _decode(info, lo: int, count: int, crop) -> np.ndarray:
    """Decode a cropped run of frames in one pass, as BGR."""
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{lo / info.fps:.4f}",
           "-i", str(info.path), "-frames:v", str(count),
           "-vf", f"crop={w}:{h}:{x0}:{y0}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, np.uint8)[:n * w * h * 3].reshape(n, h, w, 3)


def contact_from_ball(info, contact: int, crop, span: int = SPAN):
    """(frame, n_blobs, peak_ratio). frame is None when nothing is trackable."""
    lo = max(0, contact - span)
    imgs = _decode(info, lo, 2 * span + 1, crop)
    pts = np.array([ball_xy(im) for im in imgs])
    seen = int(np.isfinite(pts[:, 0]).sum())

    acc = np.full(len(pts), np.nan)
    for k in range(1, len(pts) - 1):
        d = pts[k + 1] - 2 * pts[k] + pts[k - 1]
        acc[k] = float(np.hypot(*d))
    if seen < MIN_BLOBS or not np.isfinite(acc).any():
        return None, seen, 0.0

    fin = acc[np.isfinite(acc)]
    med = float(np.median(fin))
    ratio = float(np.nanmax(acc) / med) if med > 0 else float("inf")
    if ratio < MIN_PEAK_RATIO:
        return None, seen, ratio
    return lo + int(np.nanargmax(acc)), seen, ratio


def search_box(crop, width: int, height: int):
    """Where the ball can be around contact: above the player, wide."""
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    return (max(0, int(x0 - 0.30 * w)), max(0, int(y0 - 0.20 * h)),
            min(width, int(x1 + 0.30 * w)), min(height, int(y0 + 0.55 * h)))


def contacts(out_dir: Path) -> dict[int, tuple[int, tuple[int, ...]]]:
    """serve index -> (contact frame, crop box) from checkpoints.csv."""
    found = {}
    path = out_dir / "checkpoints.csv"
    if not path.exists():
        return found
    with path.open() as fh:
        for row in csv.DictReader(fh):
            if row["checkpoint"] == "contact" and row["is_primary"] == "1":
                found[int(row["serve"])] = (
                    int(row["frame"]),
                    tuple(int(v) for v in row["crop"].split(",")))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--verbose", action="store_true",
                    help="one line per serve, including the ones it cannot answer")
    ap.add_argument("--anyway", action="store_true",
                    help="run on a non-side angle regardless; see the module "
                         "docstring for why the answer will not mean anything")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    if info.angle != "side" and not args.anyway:
        print(f"{Path(args.video).stem} is a {info.angle} view.\n"
              "  From behind, the struck ball leaves along the camera's own "
              "axis, so the trajectory\n  break this measures is barely in "
              "the image plane. It still prints a confident-looking\n  "
              "number, and that number is wrong -- acting on it widened this "
              "session's contact\n  extension IQR from 32 to 43 degrees. "
              "Use --anyway if you know why you want it.")
        return 1
    out_dir = ROOT / "output" / Path(args.video).stem
    found = contacts(out_dir)
    if not found:
        print(f"no checkpoints.csv in {out_dir}; run pass2.py first")
        return 1

    deltas = []
    for idx, (frame, crop) in sorted(found.items()):
        box = search_box(crop, info.width, info.height)
        try:
            ball, seen, ratio = contact_from_ball(info, frame, box)
        except subprocess.CalledProcessError:
            ball, seen, ratio = None, 0, 0.0
        if ball is None:
            if args.verbose:
                print(f"  serve{idx:03d}  no answer     "
                      f"({seen} ball fixes, peak x{ratio:.1f})")
            continue
        deltas.append(ball - frame)
        if args.verbose:
            print(f"  serve{idx:03d}  audio f{frame}  ball f{ball}  "
                  f"delta {ball - frame:+d}  peak x{ratio:.0f}")

    print(f"\n{Path(args.video).stem}: answered on {len(deltas)} "
          f"of {len(found)} serves")
    if not deltas:
        print("  no serve had a trackable ball through contact -- on floodlit "
              "footage this is expected, and the offset cannot be checked "
              "this way.")
        return 0

    med = float(np.median(deltas))
    print(f"  median delta {med:+.1f} frames  "
          f"(mean {np.mean(deltas):+.2f}, {dict(sorted(Counter(deltas).items()))})")
    current = out_dir / "offset.txt"
    now = current.read_text().strip() if current.exists() else "by the toss, or the usual one"
    if abs(med) < 0.5:
        print(f"  offset {now} is right; contact lands on the ball.")
    else:
        print(f"  contact lands {med:+.1f} frames from the ball. The offset is "
              f"{now}; try {'reducing' if med > 0 else 'increasing'} it by "
              f"{abs(med):.0f}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
