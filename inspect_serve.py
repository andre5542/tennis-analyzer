#!/usr/bin/env python
"""Dump a strip of consecutive full-res frames around a detected serve.

Used to check whether the audio-derived contact time actually lands on
contact, which a thumbnail sheet can't tell you.

    .venv/bin/python inspect_serve.py data/VIDEO.mp4 20 --before 4 --after 3
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tennis import sheets, videoio

ROOT = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("serves", type=int, nargs="+", help="serve numbers from serves.csv")
    ap.add_argument("--before", type=int, default=4)
    ap.add_argument("--after", type=int, default=3)
    ap.add_argument("--crop", default="", help="x0,y0,x1,y1 in full-res pixels")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem

    with (out_dir / "serves.csv").open() as fh:
        rows = {int(r["index"]): r for r in csv.DictReader(fh)}

    for n in args.serves:
        if n not in rows:
            print(f"serve {n} not in serves.csv")
            continue

        contact = int(rows[n]["frame"])
        indices = list(range(contact - args.before, contact + args.after + 1))
        strip_dir = out_dir / "inspect" / f"serve{n:02d}"
        written = videoio.extract_frames(info, indices, strip_dir)

        if args.crop:
            x0, y0, x1, y1 = (int(v) for v in args.crop.split(","))
            from PIL import Image
            for path in written.values():
                with Image.open(path) as im:
                    im.crop((x0, y0, x1, y1)).save(path, quality=95)

        labels = []
        for idx in indices:
            offset = idx - contact
            tag = "CONTACT" if offset == 0 else f"{offset:+d}"
            labels.append((written[idx], f"{tag}   f{idx}"))

        dest = sheets.contact_sheet(
            labels, out_dir / "inspect" / f"serve{n:02d}_strip.jpg",
            cols=len(indices), cell_width=420,
            title=f"serve #{n} @ {float(rows[n]['time']):.2f}s "
                  f"- frames around audio-detected contact",
        )
        print(dest)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
