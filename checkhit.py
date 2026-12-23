"""Check a groundstroke's contact frame against the ball itself.

`checkcontact.py` does this for serves. It cannot be pointed at a
groundstroke session: it reads `checkpoints.csv`, which `wall.py` never
writes, and it looks for the ball in a box above the player's head, which is
where a toss lives and a rally ball never goes.

The signal here is stronger than the serve one. A serve sends the ball away
from a standing start, so contact shows up as a break in an otherwise smooth
arc. A groundstroke *reverses* the ball: it arrives travelling one way across
the image and leaves travelling the other, and the sign flip is unmissable.

That reversal is also why this works from the one camera position the rest of
the pipeline distrusts. Ball speed and `checkcontact` are side-only because a
struck serve leaves down the lens; a fed ball comes *across* the picture and
goes back across it, so both legs are in the image plane by construction.

Two things it answers, from the same measurement:

  - **Is the contact frame right?** Median delta over the shots it can answer
    on. Positive means the ball turns over later than `wall.py` thinks.
  - **Is this a shot at all?** `strokes.py` finds shots from wrist-speed peaks
    and snaps them to audio, and a follow-through has both. A real strike has
    a ball reversing on it. Shots with a well-tracked ball and no reversal are
    reported separately, because that is the phantom-shot signature.

It answers on well under half the shots and that is the honest limit rather
than a defect to tune away -- the ball has to be visible, moving, and inside
the box, and it is none of those on a shot the player reaches for. Read the
median over the answers, not the count.

Needs `cache/<stem>/pose.npz`, which `wall.py` leaves behind, because the box
follows the hitting wrist. Run `wall.py` first.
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

from tennis import pose, videoio
from tennis.ball import BALL_LO, BALL_HI

ROOT = Path(__file__).resolve().parent

# Landmarks. Both wrists, because which one holds the racket is exactly the
# question `strokes.classify` answers with two disagreeing proxies -- the
# midpoint is within a hand's width of either and the box is far bigger.
L_WRIST, R_WRIST = 15, 16

# Half-window to search, in SECONDS. The frame-count version of this constant
# is the trap CLAUDE.md lists: 9 frames is 0.15 s at 60 fps and 0.30 s at 30,
# and the second one spans a whole backswing. The ball crosses the box in
# about 0.1 s either side of the strike.
SPAN_S = 0.15

# Sized from the ball, not from the player. It has to hold the whole approach
# and the first frames of the departure, and those are wildly different
# speeds: a struck ball can leave several times faster than it
# arrived.
#
# Wide, because the incoming ball spends its approach well away from the wrist.
# Too small a box looks identical to "the ball was not visible": 0 fixes, no
# complaint. Past about 9 torso, widening only costs decode time.
BOX_W_TORSO, BOX_H_TORSO = 12.0, 7.0

# A ball blob is this big. The ceiling keeps the racket, a shoe and a court
# line out. Both are generous because the linker, not the blob filter, is what
# decides which candidate is the ball.
MIN_AREA, MAX_AREA = 8, 600

# Frame-to-frame intensity change that counts as motion. Same value as
# `ball.DIFF_THRESHOLD`, and required against BOTH neighbours: a one-sided
# test passes on any edge the camera shakes across, and sunlit foliage is
# nothing but edges. This is what makes colour usable here at all -- ungated,
# the three biggest "balls" in a window were static leaf gaps at fixed
# coordinates, 300 px each, present in all 17 frames.
DIFF_THRESHOLD = 18

# Sightings a chain needs before it is a trajectory rather than a coincidence.
# Three, not four, because the two legs are wildly asymmetric: the fed ball
# arrives slowly and has many frames in the box, while the struck one is fast and
# crosses it in about four. At four the outgoing leg is the binding constraint.
MIN_CHAIN = 3

# How far a candidate may sit from the constant-velocity prediction, per frame
# of gap. The ball travels tens of px/frame here, so this is a tight tolerance
# in relative terms and it has to be: the whole job of the linker is to refuse
# the wrong blob.
LINK_TOL_PX = 22.0

# Frames a chain may coast without a sighting. The ball passes behind the
# racket and the player's own arm, and at contact it is briefly *inside* the
# strings and not a separate blob at all.
MAX_GAP = 3

# Slowest chain worth calling a ball, px/frame. Below this it is scenery
# drifting under camera shake.
MIN_SPEED_PX = 8.0

# The outgoing ball has to leave at least this fraction of the speed the
# incoming one arrived at. Otherwise a slow chain that creeps
# away after contact passes for the struck ball.
MIN_RETURN_RATIO = 0.5


def _decode(info, lo: int, count: int, box) -> tuple[np.ndarray, int, int]:
    """Decode a cropped run of frames as BGR, with the crop origin."""
    x0, y0, x1, y1 = box
    w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if w <= 0 or h <= 0:
        return np.empty((0, 0, 0, 3), np.uint8), x0, y0
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{lo / info.fps:.5f}",
           "-i", str(info.path), "-frames:v", str(count),
           "-vf", f"crop={w}:{h}:{x0}:{y0}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw, np.uint8)[:n * w * h * 3].reshape(n, h, w, 3), x0, y0


def candidates(imgs: np.ndarray) -> list[list[tuple[float, float]]]:
    """Ball-like blobs per frame: colour AND moving.

    Every surviving blob is returned rather than the biggest, because "biggest"
    is wrong exactly when it matters: widening the box to hold the approach
    also admitted a bigger non-ball, which then hid the real one.
    """
    n = len(imgs)
    if n < 3:
        return [[] for _ in range(n)]
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.int16) for im in imgs]
    kernel = np.ones((2, 2), np.uint8)
    out: list[list[tuple[float, float]]] = []
    for k in range(n):
        if k == 0 or k == n - 1:
            out.append([])
            continue
        moving = ((np.abs(gray[k] - gray[k - 1]) > DIFF_THRESHOLD)
                  & (np.abs(gray[k] - gray[k + 1]) > DIFF_THRESHOLD))
        hsv = cv2.cvtColor(imgs[k], cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv, BALL_LO, BALL_HI) > 0) & moving
        mask = cv2.morphologyEx(mask.astype(np.uint8) * 255,
                                cv2.MORPH_OPEN, kernel)
        cc, _, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        found = []
        for i in range(1, cc):
            a = int(stats[i, cv2.CC_STAT_AREA])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (MIN_AREA <= a <= MAX_AREA) or w == 0 or h == 0:
                continue
            # A struck ball smears, so roundness is a weak test here and the
            # aspect bound is loose on purpose.
            if min(w, h) / max(w, h) < 0.30:
                continue
            found.append((float(cent[i][0]), float(cent[i][1])))
        out.append(found)
    return out


def _chains(cands) -> list[list[tuple[int, float, float]]]:
    """Constant-velocity chains through the candidates, longest first.

    Seeded from every pair of candidates within `MAX_GAP` frames and extended
    by nearest-to-prediction. Overlapping chains are collapsed to the longest.
    """
    found = []
    for k0 in range(len(cands)):
        for a in cands[k0]:
            for k1 in range(k0 + 1, min(k0 + 1 + MAX_GAP, len(cands))):
                for b in cands[k1]:
                    v = np.array([(b[0] - a[0]) / (k1 - k0),
                                  (b[1] - a[1]) / (k1 - k0)])
                    if np.hypot(*v) < MIN_SPEED_PX / 2:
                        continue
                    chain = [(k0, a[0], a[1]), (k1, b[0], b[1])]
                    last_k, last_p = k1, np.array(b)
                    for k in range(k1 + 1, len(cands)):
                        pred = last_p + v * (k - last_k)
                        best = None
                        for c in cands[k]:
                            d = float(np.hypot(c[0] - pred[0], c[1] - pred[1]))
                            if d < LINK_TOL_PX * (k - last_k) and (
                                    best is None or d < best[0]):
                                best = (d, c)
                        if best is None:
                            if k - last_k > MAX_GAP:
                                break
                            continue
                        c = np.array(best[1])
                        # Ease the velocity rather than replace it: a single
                        # slightly-off centroid should bend the track, not
                        # redirect it.
                        v = 0.5 * v + 0.5 * (c - last_p) / (k - last_k)
                        last_k, last_p = k, c
                        chain.append((k, float(c[0]), float(c[1])))
                    if len(chain) >= MIN_CHAIN:
                        found.append(chain)
    found.sort(key=lambda c: -len(c))
    kept: list[list[tuple[int, float, float]]] = []
    for c in found:
        members = {k for k, _, _ in c}
        if not any(len(members & {k for k, _, _ in o}) > len(members) * 0.5
                   for o in kept):
            kept.append(c)
    return kept


def _speed(chain) -> float:
    """Mean horizontal px/frame, signed."""
    ks = np.array([k for k, _, _ in chain], float)
    xs = np.array([x for _, x, _ in chain], float)
    return float((xs[-1] - xs[0]) / (ks[-1] - ks[0]))


def reversal(cands) -> tuple[float | None, str, float, float]:
    """(contact index, why-not, incoming px/frame, outgoing px/frame).

    Contact is where the ball turns over: the last frame of the chain coming
    in and the first frame of the chain going out, which on this footage are
    adjacent or one apart. The answer is deliberately fractional -- the strike
    happens between two exposures, and rounding it here would hide that the
    two-frame cases are two-frame cases.
    """
    chains = _chains(cands)
    if not chains:
        return None, "no ball track", 0.0, 0.0
    incoming = [c for c in chains if abs(_speed(c)) >= MIN_SPEED_PX]
    if not incoming:
        return None, "no ball track", 0.0, 0.0

    best = None
    for a in incoming:
        for b in incoming:
            if a is b:
                continue
            va, vb = _speed(a), _speed(b)
            if va * vb >= 0:                       # not a reversal
                continue
            end_a, start_b = a[-1][0], b[0][0]
            if not (0 <= start_b - end_a <= MAX_GAP):
                continue
            if abs(vb) < MIN_RETURN_RATIO * abs(va):
                continue
            score = len(a) + len(b)
            if best is None or score > best[0]:
                best = (score, (end_a + start_b) / 2.0, va, vb)
    if best is None:
        # A tracked ball that never turns over. Distinguishing this from "no
        # ball" is the point: it is the phantom-shot signature.
        v = _speed(max(incoming, key=len))
        return None, "ball never reversed", v, 0.0
    return best[1], "", best[2], best[3]


def shots(out_dir: Path) -> list[tuple[int, int, str]]:
    """(index, contact frame, kind) for the shots `wall.py` kept."""
    path = out_dir / "shots.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        return [(int(r["shot"]), int(r["frame"]), r["kind"])
                for r in csv.DictReader(fh) if not r["rejected"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--verbose", action="store_true",
                    help="one line per shot, including the unanswerable ones")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N shots, for a quick look")
    ap.add_argument("--csv", action="store_true",
                    help="write output/<stem>/hitcheck.csv")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    stem = Path(args.video).stem
    out_dir = ROOT / "output" / stem
    found = shots(out_dir)
    if not found:
        print(f"no shots.csv in {out_dir}; run wall.py first")
        return 1

    pose_cache = ROOT / "cache" / stem / "pose.npz"
    if not pose_cache.exists():
        print(f"no {pose_cache}; run wall.py first")
        return 1
    track = pose.load(pose_cache)[0]
    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 0:
        print("pose track has no usable torso length")
        return 1

    span = max(4, int(round(SPAN_S * info.fps)))
    bw, bh = int(BOX_W_TORSO * torso), int(BOX_H_TORSO * torso)
    print(f"{stem}: {len(found)} shots, torso {torso:.0f} px, "
          f"box {bw}x{bh}, window +-{span} frames ({SPAN_S:.2f} s)")

    deltas: list[float] = []
    phantom: list[tuple[int, str, float]] = []
    rows: list[dict] = []
    for idx, frame, kind in (found[:args.limit] if args.limit else found):
        i = frame - track.start_frame
        w = (np.nanmean(track.xy[i, [L_WRIST, R_WRIST]], axis=0)
             if 0 <= i < track.n_frames else np.array([np.nan, np.nan]))
        if not np.isfinite(w).all():
            rows.append({"shot": idx, "kind": kind, "why": "no wrist"})
            if args.verbose:
                print(f"  shot{idx:03d}  no answer   (no pose at that frame)")
            continue
        box = (max(0, int(w[0] - bw / 2)), max(0, int(w[1] - bh / 2)),
               min(info.width, int(w[0] + bw / 2)),
               min(info.height, int(w[1] + bh / 2)))
        lo = max(0, frame - span)
        try:
            imgs, _, _ = _decode(info, lo, 2 * span + 1, box)
        except subprocess.CalledProcessError:
            rows.append({"shot": idx, "kind": kind, "why": "decode failed"})
            continue
        k, why, v_in, v_out = reversal(candidates(imgs))
        if k is None:
            if why == "ball never reversed":
                phantom.append((idx, kind, v_in))
            rows.append({"shot": idx, "kind": kind, "why": why,
                         "in": round(v_in, 1)})
            if args.verbose:
                extra = f", incoming {v_in:+.0f} px/frame" if v_in else ""
                print(f"  shot{idx:03d}  {kind:9s} no answer   ({why}{extra})")
            continue
        d = lo + k - frame
        deltas.append(d)
        rows.append({"shot": idx, "kind": kind, "delta": d,
                     "in": round(v_in, 1), "out": round(v_out, 1)})
        if args.verbose:
            print(f"  shot{idx:03d}  {kind:9s} f{frame}  ball turns at "
                  f"f{lo + k:.1f}  delta {d:+.1f}   "
                  f"{v_in:+.0f} -> {v_out:+.0f} px/frame")

    n = len(found[:args.limit] if args.limit else found)
    print(f"\n  answered on {len(deltas)} of {n} shots")
    if phantom:
        print(f"  {len(phantom)} tracked a ball that never reversed "
              f"-- candidate phantom shots, i.e. a wrist-speed peak and an "
              f"audio transient with no strike in between:")
        print("    " + ", ".join(f"#{i}" for i, _, _ in phantom[:30])
              + (" ..." if len(phantom) > 30 else ""))
    if not deltas:
        print("  no shot had a ball reversing through contact; the contact "
              "frames cannot be checked this way on this session.")
        return 0

    med = float(np.median(deltas))
    print(f"  median delta {med:+.1f} frames  (mean {np.mean(deltas):+.2f}, "
          f"{dict(sorted(Counter(deltas).items()))})")
    if abs(med) < 0.5:
        print("  contact lands on the ball; the timing is right.")
    else:
        late = "LATER" if med > 0 else "EARLIER"
        print(f"  the ball turns over {abs(med):.1f} frames {late} than the "
              f"reported contact ({abs(med) / info.fps * 1000:.0f} ms). "
              f"See strokes.AUDIO_OFFSET_S.")
    if args.csv:
        dest = out_dir / "hitcheck.csv"
        cols = ["shot", "kind", "delta", "in", "out", "why"]
        with dest.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, cols, extrasaction="ignore")
            wr.writeheader()
            wr.writerows(rows)
        print(f"\n  {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
