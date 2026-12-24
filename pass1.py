#!/usr/bin/env python
"""Pass 1: find the serves. Audio + motion only, no pose.

Writes a per-video cache of the audio and motion traces, a CSV of detected
serve contacts, and a contact sheet of one frame per detection so you can
verify the count and timing by eye before we spend time on pose.

    .venv/bin/python pass1.py data/VIDEO.mp4
    .venv/bin/python pass1.py data/VIDEO.mp4 --min-score 0.40 --no-recompute
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from tennis import audio, motion, segment, sheets, videoio

ROOT = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--min-score", type=float, default=0.45,
                    help="detection threshold; lower finds more, noisier")
    ap.add_argument("--min-gap", type=float, default=0.0,
                    help="dedupe distance; off by default, clusters are disjoint")
    ap.add_argument("--min-strength", type=float, default=segment.MIN_STRENGTH,
                    help="onset floor below which a transient is court noise")
    ap.add_argument("--cluster-gap", type=float, default=segment.CLUSTER_GAP,
                    help="seconds of quiet separating one serve from the next")
    ap.add_argument("--no-recompute", action="store_true",
                    help="reuse cached traces and just re-threshold")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--left-handed", action="store_true",
                    help="only used on clips with no audio, to watch the "
                         "hitting arm rather than the tossing one")
    ap.add_argument("--model", default="",
                    help="pose model, only used on clips with no audio; "
                         "the one for the camera angle by default")
    args = ap.parse_args()

    if not args.video.exists():
        print(f"no such video: {args.video}", file=sys.stderr)
        return 1

    info = videoio.probe(args.video)
    print(f"{info.path.name}")
    print(f"  {info.width}x{info.height}  {info.fps:g} fps  "
          f"{info.duration/60:.1f} min  {info.n_frames} frames  "
          f"audio={'yes' if info.has_audio else 'NO'}")
    print(f"  angle: {info.angle}")
    if info.angle == "unknown":
        print("  (name it side_* or rear_* so pass 2 knows which "
              "checkpoints to extract)")

    cache_dir = ROOT / "cache" / info.stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "output" / info.stem

    if not info.has_audio:
        serves = _serves_without_audio(info, args, out_dir)
        if not serves:
            print("  No overhead swing of the hitting arm found.")
            return 1
        _write(serves, out_dir, info, args.cols, "pose, no audio")
        return 0
    trace_path = cache_dir / "traces.npz"
    wav_path = cache_dir / "audio.wav"

    if args.no_recompute and trace_path.exists():
        print("\n  reusing cached traces")
        z = np.load(trace_path, allow_pickle=True)
        trace = motion.MotionTrace(
            energy=z["energy"], centroid_y=z["centroid_y"],
            centroid_x=z["centroid_x"], top_y=z["top_y"],
            bottom_y=z["bottom_y"], box_h=z["box_h"], box_w=z["box_w"],
            fps=float(z["fps"]),
        )
        transients = [audio.Transient(*row) for row in z["transients"]]
    else:
        print("\n  [1/2] audio", end="", flush=True)
        t0 = time.time()
        if not wav_path.exists():
            videoio.extract_audio(info, wav_path)
        transients, diag = audio.find_transients(wav_path)
        print(f"  {len(transients)} transients  ({time.time()-t0:.0f}s)")

        est = info.n_frames / 900
        print(f"  [2/2] motion over {info.n_frames} frames "
              f"(~{est:.0f}s)", end="", flush=True)
        t0 = time.time()
        trace = motion.compute(info)
        print(f"  done ({time.time()-t0:.0f}s)")

        np.savez_compressed(
            trace_path,
            energy=trace.energy, centroid_y=trace.centroid_y,
            centroid_x=trace.centroid_x, top_y=trace.top_y,
            bottom_y=trace.bottom_y, box_h=trace.box_h, box_w=trace.box_w,
            fps=trace.fps,
            transients=np.array([(t.time, t.strength, t.hf_ratio)
                                 for t in transients], np.float32),
        )

    candidates = segment.score_transients(
        transients, trace, info.fps,
        min_strength=args.min_strength, cluster_gap=args.cluster_gap)
    serves = segment.select_serves(candidates, min_gap=args.min_gap,
                                   min_score=args.min_score)

    gated = [c for c in candidates if c.rejected]
    reasons: dict[str, int] = {}
    for c in gated:
        reasons[c.rejected] = reasons.get(c.rejected, 0) + 1

    print(f"\n  {len(serves)} serves detected "
          f"(from {len(candidates)} transients)")
    if reasons:
        print("  hard-gated: " + ", ".join(f"{k}={v}" for k, v in
                                           sorted(reasons.items())))
    print()
    if not serves:
        print("  Nothing passed the threshold. Try --min-score 0.35")
        return 1

    _write(serves, out_dir, info, args.cols, "pass 1")
    return 0


def _serves_without_audio(info, args, out_dir: Path) -> list:
    """Find serves from pose alone, for a clip whose audio was stripped.

    Every public stock clip of a serve found so far is silent (samples.py),
    and refusing them all left the pipeline with nothing anyone else could
    run it on. Pose over the whole clip costs ~90 s of CPU per 3 minutes;
    pass 2 runs pose again inside each window, which is the price of keeping
    pass 2 unchanged.
    """
    from tennis import pose

    print("\n  no audio track: finding serves from pose instead")
    print(f"  pose over {info.n_frames} frames", end="", flush=True)
    t0 = time.time()
    try:
        track = pose.analyse_clip(info, args.model or pose.model_for(info.angle))
    except ValueError as e:
        print(f"\n  {e}", file=sys.stderr)
        return []
    print(f"  done ({time.time()-t0:.0f}s)")
    serves = segment.serves_from_pose(
        track.xy, info.fps, info.height, right_handed=not args.left_handed,
        gap=args.cluster_gap, start_frame=track.start_frame)

    # Contact came straight from the pose, so there is no sound-to-contact
    # delay to subtract. offset.txt is the one place all five callers of
    # events.detect read it from (events.offset_for); a hand-set value is
    # left alone, but said out loud, since on a silent clip it can only be
    # a mistake.
    out_dir.mkdir(parents=True, exist_ok=True)
    offset = out_dir / "offset.txt"
    if not offset.exists():
        offset.write_text("0\n")
        print("  contact is read off the arm: offset.txt set to 0")
    elif offset.read_text().strip() not in ("0", "0.0"):
        print(f"  ! offset.txt says {offset.read_text().strip()} on a clip "
              "with no audio; contact here comes from pose, so 0 is right")
    print(f"\n  {len(serves)} overhead swings of the hitting arm")
    return serves


def _write(serves, out_dir: Path, info, cols: int, label: str) -> None:
    csv_path = out_dir / "serves.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(serves[0].as_row()))
        w.writeheader()
        w.writerows(s.as_row() for s in serves)

    gaps = np.diff([s.time for s in serves])
    print(f"  {'#':>3}  {'time':>8}  {'frame':>7}  {'score':>6}")
    for s in serves:
        m, sec = divmod(s.time, 60)
        print(f"  {s.index:>3}  {int(m):>3}:{sec:05.2f}  "
              f"{s.frame:>7}  {s.score:>6.2f}")
    if len(gaps):
        print(f"\n  gap between serves: median {np.median(gaps):.1f}s  "
              f"range {gaps.min():.1f}-{gaps.max():.1f}s")

    print("\n  extracting verification frames", end="", flush=True)
    frames_dir = out_dir / "verify"
    written = videoio.extract_frames(info, [s.frame for s in serves], frames_dir)
    sheet = sheets.contact_sheet(
        [(written[s.frame], f"#{s.index}  {s.time:.2f}s  score {s.score:.2f}")
         for s in serves],
        out_dir / "verify_sheet.jpg",
        cols=cols,
        title=f"{info.stem} - detected contacts ({label})",
    )
    print(" done")

    print(f"\n  {csv_path}")
    print(f"  {sheet}")
    print("\n  Check the sheet: every cell should show you at or near contact.")


if __name__ == "__main__":
    raise SystemExit(main())
