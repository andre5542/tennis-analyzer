#!/usr/bin/env python
"""Which mechanics go with a faster ball?

Ball speed is the closest thing this pipeline has to an outcome, so it is the
only metric that can tell the others whether they matter. Everything else is
measured against your own median and assumed to be good or bad; this asks.

Read the caveats printed with the table. They are not boilerplate -- at these
sample sizes most of what looks like a finding is not one.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

from tennis import gesture

ROOT = Path(__file__).parent

# Text columns that have an order, which is all a rank correlation needs.
RANKS = {
    "outcome": {gesture.FAULT: 0.0, gesture.GOOD: 1.0, gesture.EXCEPTIONAL: 2.0},
    "shallow": {"False": 0.0, "True": 1.0},
}
TEXT = ("label", "warning")

# How the last column of the table is headed.
WITH = {"ball": "with faster balls",
        "outcome": "with better outcomes (fault, in, exceptional)",
        "shallow": "on shallow drops"}

FIELDS = [
    ("trophy_elbow", "trophy elbow height vs shoulder"),
    ("drop", "racket drop depth (elbow angle)"),
    ("drop_depth", "racket drop depth (racket, torso)"),
    ("drop_speed", "racket head speed (km/h)"),
    ("contact_ext", "arm extension at contact"),
    ("contact_h", "contact height vs shoulder"),
    ("toss", "toss apex above contact (m)"),
    ("speed", "peak wrist speed"),
]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation: robust to the one outlier a small sample always has."""
    def rank(a):
        order = a.argsort()
        r = np.empty(len(a), float)
        r[order] = np.arange(len(a), dtype=float)
        # average ties
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        for i, c in enumerate(counts):
            if c > 1:
                r[inv == i] = r[inv == i].mean()
        return r
    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    d = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry) / d if d else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--against", default="ball",
                    help="column of serve_metrics.csv to correlate against "
                         "(default ball speed), such as speed, outcome or "
                         "shallow")
    args = ap.parse_args()

    # Read from `serve_metrics.csv`, not by scraping the SERVES literal out of
    # report.html. That regex broke with an AttributeError on `m.group(1)` for
    # any change to how the literal is written, and a page meant to be looked
    # at is not an interchange format. See `report._write_serve_metrics`.
    src = ROOT / "output" / args.video.stem / "serve_metrics.csv"
    if not src.exists():
        print(f"run report.py first: {src} missing", file=sys.stderr)
        return 1
    with src.open() as fh:
        reader = csv.DictReader(fh)
        serves = [{k: (None if v == "" else v if k in TEXT
                       else RANKS[k].get(v) if k in RANKS else float(v))
                   for k, v in r.items()} for r in reader]
    known = [k for k in reader.fieldnames or [] if k not in TEXT]
    if args.against not in known:
        print(f"cannot correlate against {args.against!r}; choose from "
              f"{', '.join(known)}", file=sys.stderr)
        return 1

    target = [s for s in serves if s.get(args.against) is not None]
    print(f"{args.video.stem}: {len(target)} of {len(serves)} serves have "
          f"{args.against}\n")
    if len(target) < 8:
        print("Too few to say anything. Nothing below would mean much.")
        return 0

    y = np.array([s[args.against] for s in target], float)
    n = len(y)
    if np.unique(y).size < 2:
        print(f"{args.against} is the same on every one of them, so there is "
              "nothing to compare.")
        return 0

    def crit_for(k: int) -> float:
        """See the module docstring."""
        return 1.96 / math.sqrt(k - 1)

    print(f"  {'metric':38} {'rho':>6}  {'n':>3}   "
          f"{WITH.get(args.against, f'with higher {args.against}')}")
    rows = []
    for key, label in FIELDS:
        pairs = [(s[key], s[args.against]) for s in target
                 if s.get(key) is not None]
        if len(pairs) < 8:
            continue
        a = np.array([p[0] for p in pairs], float)
        b = np.array([p[1] for p in pairs], float)
        rows.append((abs(spearman(a, b)), spearman(a, b), key, label, len(a)))
    rows.sort(reverse=True)
    for _, rho, key, label, k in rows:
        mark = "  <-- beyond chance" if abs(rho) > crit_for(k) else ""
        arrow = "higher" if rho > 0 else "lower"
        print(f"  {label:38} {rho:+6.2f}  {k:3d}   {arrow}{mark}")

    print(f"\n  Each row is judged against its own n: |rho| above "
          f"{crit_for(n):.2f} at n={n}, {crit_for(8):.2f} at n=8.")
    print("  Caveats, all of which matter more than the numbers above:")
    if args.against == "ball":
        print("   - Ball speed is recovered for well under half the serves, and")
        print("     not at random: it needs the ball clear against sky, which")
        print("     favours higher contact. That alone can manufacture a")
        print("     correlation with contact height.")
    elif args.against == "outcome":
        print("   - Only the serves you signalled, or set by hand, are counted.")
        print("     If you signal some results more than others, that alone can")
        print("     manufacture a correlation.")
    print("   - Correlation across your own serves measures what varies on")
    print("     the day, not what would happen if you changed technique.")
    print(f"   - {len(FIELDS)} metrics tested at once: one crossing the line "
          f"by chance\n     is the expected result, not a surprise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
