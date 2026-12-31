#!/usr/bin/env python
"""Say whether a phone recording mode is usable before you shoot a session on it.

Phones lie about frame rate in a specific way. A "slow motion" mode may record
at 120 fps and write a file that *plays* at 30, so the container reports 30 fps
and every duration is four times too long. None of that shows in a file
listing.

There are two kinds of retiming and only one of them is detectable from the
pixels:

  - **By repeating frames.** Common in re-encoded or downloaded video. Each
    distinct picture is held for several frames, so counting runs of identical
    frames recovers the factor exactly. `duplicate_factor` does this.
  - **By capturing faster.** What a phone's slow-motion mode actually does: 120
    genuinely different frames per second, written to play at 30. Every frame
    is distinct, so there is nothing to count and **this tool cannot detect
    it**.

For the second kind, film a digital clock for ten seconds. Count the frames
between two one-second ticks: 30 means real time, 120 means 4x slow. That is
the whole calibration, and it needs no equipment. Then pass the answer back in
with --slow so the consequences get worked out.

Shoot ten seconds in each mode you are considering, then:

    .venv/bin/python checkfootage.py test30.mp4 test120.mp4 test240.mp4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tennis import videoio

# Pose is the expensive stage and its cost is per frame analysed, not per
# second of footage.
POSE_MS_PER_FRAME = 48.0
SERVES = 80
WINDOW_S = 3.5


def has_audio(path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    return "audio" in out.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--at", type=float, default=2.0,
                    help="seconds into the clip to sample motion")
    ap.add_argument("--slow", type=float, default=0.0,
                    help="slowdown factor you measured by the clock test; "
                         "repeated-frame retiming is found automatically")
    args = ap.parse_args()

    for path in args.videos:
        if not path.exists():
            print(f"{path}: not found")
            continue
        info = videoio.probe(path)
        audio = has_audio(path)

        tmp = Path(tempfile.mkdtemp())
        try:
            start = int(args.at * info.fps)
            written = videoio.extract_range(info, start, 48, tmp,
                                            prefix="c_", quality=4)
            frames = [p for _, p in sorted(written.items())]
            dup = videoio.duplicate_factor(frames) if frames else 1.0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        real_fps = info.fps * dup
        size_mb = path.stat().st_size / 1e6
        per_min = size_mb / (info.duration / 60) if info.duration else 0
        # Windows are in real seconds, so a slowed clip needs proportionally
        # more frames to cover the same action -- pose cost scales with the
        # slowdown, not with the container rate.
        n_frames = SERVES * WINDOW_S * info.fps * max(1.0, args.slow or dup)
        pose_min = n_frames * POSE_MS_PER_FRAME / 1000 / 60

        print(f"\n{path.name}")
        print(f"  {info.width}x{info.height}, container says {info.fps:g} fps, "
              f"{info.duration:.1f}s, {size_mb:.0f} MB")
        slow = max(dup, args.slow)
        real_fps = info.fps * slow
        if dup > 1.5:
            print(f"  RETIMED {dup:g}x by repeated frames — each distinct "
                  f"picture is held for {dup:g} frames.")
        elif args.slow > 1.5:
            print(f"  {args.slow:g}x slow, as you measured. Every frame is "
                  f"distinct, so nothing here could have found that.")
        else:
            print(f"  No repeated frames. That rules out one kind of retiming "
                  f"and not the other —\n  a phone capturing at 120 fps to "
                  f"play at 30 leaves no repeats to count.\n  Film a clock "
                  f"and count frames between ticks, then re-run with --slow.")
        if slow > 1.5:
            print(f"  True capture rate {real_fps:g} fps; "
                  f"{info.duration / slow:.1f}s of real action in "
                  f"{info.duration:.1f}s of playback.")
        print(f"  Audio: {'present' if audio else 'MISSING'}"
              + (f", starting {info.audio_start*1000:.0f} ms after the video"
                 if audio else ""))
        print(f"  ~{per_min:.0f} MB per minute of footage")
        print(f"  pose over a {SERVES}-serve session: ~{pose_min:.0f} min")

        verdict = []
        if not audio:
            verdict.append("no audio, so serve segmentation cannot run — this "
                           "mode only works for clips you cut by hand")
        if audio and info.audio_start > videoio.AUDIO_START_MAX:
            verdict.append(
                f"audio declared {info.audio_start*1000:.0f} ms late, so every "
                f"checkpoint will sit about {info.audio_lag_frames:.0f} frames "
                "past where it belongs, unless the ball can be followed up to "
                "the strike or offset.txt is set by hand")
        if slow > 1.5 and audio:
            verdict.append(
                f"slowed {slow:g}x and still has audio, so check sync. If the "
                "sound was stretched to match, contact detection still works; "
                "if it plays at real time against a slowed picture, every "
                f"contact lands {slow:g}x too far in -- a silent, total "
                "failure. A stretched track keeps its full bandwidth but its "
                "envelope slows: speech normally modulates at 4-6 Hz, and "
                f"stretched {slow:g}x it drops to around {5/slow:.1f} Hz")
        elif slow > 1.5:
            verdict.append(f"retimed, so every duration is {dup:g}x wrong "
                           "unless corrected")
        if real_fps >= 100 and audio and slow > 1.5:
            verdict.append(f"{real_fps:g} fps of real capture with sound: "
                           "pronation becomes measurable, but every window in "
                           "the pipeline is in seconds and needs the factor "
                           "applied")
        if info.fps >= 100 and audio and slow <= 1.5:
            verdict.append("high frame rate with sound: the good case, "
                           "pronation becomes measurable")
        if pose_min > 40:
            verdict.append(f"pose would take ~{pose_min:.0f} min per session")
        print("  -> " + ("; ".join(verdict) if verdict else "usable"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
