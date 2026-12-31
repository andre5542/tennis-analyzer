#!/usr/bin/env python
"""Verify MediaPipe runs, and measure this video's audio->video offset.

Two questions in one run:

  1. Does pose work on this footage at all, and how fast is it per frame?
  2. How late is the audio contact time relative to the visible swing?

We measure it rather than assume it, by comparing each audio peak against the
pose-derived peak wrist speed.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from tennis import pose, videoio

ROOT = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--n", type=int, default=6, help="serves to sample")
    ap.add_argument("--before", type=float, default=2.5, help="window seconds before")
    ap.add_argument("--after", type=float, default=1.0, help="window seconds after")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem

    with (out_dir / "serves.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh)]

    # Sample the highest-scoring serves spread across the video, so a bad
    # patch at one end can't skew the offset estimate.
    rows.sort(key=lambda r: -float(r["score"]))
    sample = sorted(rows[: args.n], key=lambda r: float(r["time"]))

    n_before = int(args.before * info.fps)
    n_total = int((args.before + args.after) * info.fps)

    windows = [(int(r["index"]), max(0, int(r["frame"]) - n_before), n_total)
               for r in sample]

    print(f"running pose on {len(windows)} windows "
          f"({n_total} frames each, {len(windows)*n_total} total)")
    print("first run also pays MediaPipe's model load; be patient\n")

    t0 = time.time()
    tracks = pose.analyse_windows(
        info, windows, args.model or pose.model_for(info.angle),
        progress=lambda i, n: print(f"  window {i}/{n}", flush=True),
    )
    elapsed = time.time() - t0

    total_frames = sum(t.n_frames for t in tracks)
    print(f"\n  {elapsed:.0f}s for {total_frames} frames "
          f"= {elapsed/max(total_frames,1)*1000:.0f} ms/frame")

    # A track whose torso is wildly off the session norm means MediaPipe
    # locked onto something else -- someone beyond the fence, or noise on an
    # empty court. Those must not pollute the offset estimate.
    torsos = np.array([float(np.nanmedian(t.torso_length())) for t in tracks])
    ref_torso = float(np.nanmedian(torsos))

    offsets = []
    print(f"\n  {'#':>3} {'det':>7} {'torso':>6} {'audio f':>8} "
          f"{'pose f':>7} {'offset':>7}  note")

    for tr, row, torso in zip(tracks, sample, torsos):
        detected = int(np.isfinite(tr.xy[:, 0, 0]).sum())
        audio_frame = int(row["frame"])
        head = f"  {row['index']:>3} {detected:>3}/{tr.n_frames:<3} {torso:>6.0f}"

        if tr.detection_rate < 0.8:
            print(f"{head} {audio_frame:>8} {'-':>7} {'-':>7}  sparse pose")
            continue
        if not (0.6 * ref_torso < torso < 1.6 * ref_torso):
            print(f"{head} {audio_frame:>8} {'-':>7} {'-':>7}  wrong subject")
            continue

        wrist = tr.xy[:, pose.R_WRIST]          # right-handed

        # Smooth before differentiating. At ~100 px torso a 3 px landmark
        # jitter becomes ~90 px/s of phantom speed, which easily outranks the
        # real swing peak.
        valid = np.isfinite(wrist[:, 0])
        if valid.sum() < 9:
            print(f"{head} {audio_frame:>8} {'-':>7} {'-':>7}  too few points")
            continue
        idx = np.arange(len(wrist))
        filled = np.column_stack([np.interp(idx, idx[valid], wrist[valid, k])
                                  for k in (0, 1)])
        sm = savgol_filter(filled, window_length=7, polyorder=2, axis=0)

        speed = np.linalg.norm(np.diff(sm, axis=0), axis=1) * info.fps / max(torso, 1e-6)

        # Only look near the audio time. Searching the full 3.5 s window lets
        # the pre-serve ball bounce or the follow-through win instead.
        centre = audio_frame - tr.start_frame
        radius = int(0.4 * info.fps)
        lo, hi = max(0, centre - radius), min(len(speed), centre + radius)
        if hi <= lo:
            print(f"{head} {audio_frame:>8} {'-':>7} {'-':>7}  window edge")
            continue

        peak = lo + int(np.argmax(speed[lo:hi]))
        pose_frame = tr.start_frame + peak
        offset = audio_frame - pose_frame
        offsets.append(offset)

        print(f"{head} {audio_frame:>8} {pose_frame:>7} {offset:>+7d}  "
              f"peak {speed[peak]:.1f} torso/s")

    if offsets:
        med = float(np.median(offsets))
        print(f"\n  median offset: {med:+.1f} frames "
              f"({med/info.fps*1000:+.0f} ms)")
        print(f"  spread: {np.percentile(offsets,25):+.1f} .. "
              f"{np.percentile(offsets,75):+.1f}")
        print(f"\n  -> audio contact is {med:+.1f} frames from peak wrist speed.")
        print(f"     Subtract this in pass 2 to land on the true contact frame.")
        if med > 0:
            dist = med / info.fps * 343.0
            print(f"     Consistent with ~{dist:.0f} m of sound travel "
                  f"and the wrist's own peak, which lands late.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
