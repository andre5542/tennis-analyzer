#!/usr/bin/env python
"""Export a slowed clip per serve, for looking at tempo.

Retimes by stretching presentation timestamps rather than interpolating new
frames: at 30 fps source there is nothing to interpolate from, and synthesised
frames would invent motion that never happened -- exactly the wrong thing when
the point is to judge the real rhythm of the swing.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from tennis import videoio

ROOT = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--serves", default="", help="serve numbers, e.g. 2,3,30")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--factor", type=float, default=4.0, help="slowdown factor")
    # Wide enough to contain the report's frame strip (contact-1.5s through
    # follow-through), so the clip and the scrubber show the same serve.
    ap.add_argument("--before", type=float, default=2.0,
                    help="seconds of source before contact")
    ap.add_argument("--after", type=float, default=1.2,
                    help="seconds of source after contact")
    ap.add_argument("--crop", action="store_true",
                    help="use each serve's crop box from checkpoints.csv")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    dest_dir = out_dir / "slowmo"
    dest_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "serves.csv"
    if not csv_path.exists():
        print(f"run pass1.py first: {csv_path} missing", file=sys.stderr)
        return 1

    with csv_path.open() as fh:
        serves = list(csv.DictReader(fh))

    wanted = {int(x) for x in args.serves.split(",") if x.strip()}
    if wanted:
        serves = [s for s in serves if int(s["index"]) in wanted]
    if args.limit:
        serves = serves[: args.limit]

    # Crop boxes, if pass 2 has run and produced them.
    crops: dict[int, str] = {}
    cp_path = out_dir / "checkpoints.csv"
    if args.crop and cp_path.exists():
        with cp_path.open() as fh:
            for row in csv.DictReader(fh):
                crops.setdefault(int(row["serve"]), row["crop"])

    print(f"{len(serves)} serves at {args.factor:g}x slower")

    for s in serves:
        idx = int(s["index"])
        start = max(0.0, float(s["time"]) - args.before)
        dur = args.before + args.after
        dest = dest_dir / f"serve{idx:03d}_slow.mp4"

        filters = []
        if idx in crops:
            x0, y0, x1, y1 = (int(v) for v in crops[idx].split(","))
            filters.append(f"crop={x1-x0}:{y1-y0}:{x0}:{y0}")
        filters.append(f"setpts={args.factor}*PTS")

        # -ss AND -t both before -i, so they bound the *source* range. With
        # -t after -i it caps output duration instead, and since setpts has
        # already stretched time by `factor` that silently keeps only
        # 1/factor of the serve -- a 4s window became 1s of footage.
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}",
             "-t", f"{dur:.3f}", "-i", str(info.path),
             "-vf", ",".join(filters), "-an",
             "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-y", str(dest)],
            check=True,
        )
        print(f"  {dest.name}")

    print(f"\n  {dest_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
