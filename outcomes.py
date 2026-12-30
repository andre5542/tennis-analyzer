#!/usr/bin/env python
"""Read the post-serve hand signals out of a session.

Arm clearly above your head for half a second, held:

    racket arm    the serve went in
    both arms     one you would want to reproduce
    tossing arm   fault

Say nothing and the serve is simply not recorded. See `tennis/gesture.py` for
why these gestures and not thumbs, sideways arms or racket taps.

After the first session using them, run with --verbose and check the near
misses: a signal held for slightly under the threshold means the gesture is
being made too briefly or not high enough, and that is worth knowing before a
whole session of labels is quietly lost.

Writes outcomes.csv, which `report.py` shows and `review.py` can weight by.
A row corrected by hand in the report is kept: `source` says who decided, as in
labels.csv, and `read` is what the video said either way.
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

from tennis import gesture, pose, videoio

ROOT = Path(__file__).parent


def by_hand(row: dict) -> bool:
    """Did a person decide this row? Read the same way as in labels.csv: with no
    `source` it counts as the detector's."""
    return (row.get("source") or "auto").strip().lower() != "auto"


def corrections(path: Path, detected: dict[int, set[str]]) -> dict[int, str]:
    """serve -> outcome for the rows of an earlier outcomes.csv set by hand.

    The report used to download only serve and outcome, with nothing to say
    which rows were corrected. In such a file it is the ones that differ from
    what the detector reads.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    old_download = bool(rows) and "source" not in rows[0] \
        and "racket_arm_held_s" not in rows[0]
    out = {}
    for r in rows:
        n, label = int(r["serve"]), (r.get("outcome") or "").strip()
        if by_hand(r) or (old_download and n in detected
                          and label not in detected[n]):
            out[n] = label
    return out


def write_csv(dest: Path, results: list, mine: dict[int, str]) -> Path:
    """One row a serve, `mine` over what was read. A corrected serve this run
    did not see keeps its row, or it would be lost if the serve came back."""
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["serve", "outcome", "racket_arm_held_s",
                    "toss_arm_held_s", "both_arms_held_s", "rejected",
                    "source", "read"])
        for g in results:
            n = g.serve_index
            w.writerow([n, mine.get(n, g.label), round(g.held_s, 2),
                        round(g.toss_held_s, 2), round(g.both_held_s, 2),
                        g.rejected, "manual" if n in mine else "auto", g.label])
        for n in sorted(set(mine) - {g.serve_index for g in results}):
            w.writerow([n, mine[n], "", "", "", "", "manual", ""])
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--verbose", action="store_true")
    # Every other entry point takes this; without it `gesture.read` was
    # hard-coded right-handed and every outcome label inverted silently.
    ap.add_argument("--left-handed", action="store_true")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    cp_path = out_dir / "checkpoints.csv"
    if not cp_path.exists():
        print(f"run pass2.py first: {cp_path} missing", file=sys.stderr)
        return 1

    # `is_primary`: the rows are a window of stills around each checkpoint,
    # and contact's leans backwards, so taking the last one opened the gesture
    # window 4 frames late at 60 fps. See the same note in ballspeed.py.
    cp: dict[int, int] = {}
    for r in csv.DictReader(cp_path.open()):
        if r["checkpoint"] == "contact" and r["is_primary"] == "1":
            cp[int(r["serve"])] = int(r["frame"])

    tracks = {t.serve_index: t for t in
              pose.load(ROOT / "cache" / info.stem / "pose.npz")}

    hold = gesture.hold_for(info.angle)

    results = []
    detected: dict[int, set[str]] = {}
    # The next serve's contact bounds each window: its toss is an extended arm
    # over the head, which outscores any deliberate signal. See gesture.read.
    order = sorted(cp)
    following = {n: (cp[order[k + 1]] if k + 1 < len(order) else None)
                 for k, n in enumerate(order)}
    for n in order:
        tr = tracks.get(n)
        if tr is None:
            continue
        g = gesture.read(tr, cp[n], next_contact_frame=following[n],
                         angle=info.angle,
                         right_handed=not args.left_handed)
        results.append(g)
        # Right-handed as well, because analyse.py never passed the hand on, so
        # that is what a left-hander's older file holds.
        detected[n] = {g.label, gesture.read(
            tr, cp[n], next_contact_frame=following[n], angle=info.angle).label}
        if args.verbose and (g.label or g.rejected or g.closest_s > 0.1):
            what = g.label or g.rejected or "near miss"
            print(f"  serve {n:3d}: {what:16} held: racket {g.held_s:.2f}s  "
                  f"toss {g.toss_held_s:.2f}s  both {g.both_held_s:.2f}s"
                  f"   (need {hold:.2f}s)")

    counts = collections.Counter(g.label or "unknown" for g in results)
    short = sum(1 for g in results if g.rejected == "window-too-short")

    print(f"{info.path.name}   {len(results)} serves")
    for k in (gesture.EXCEPTIONAL, gesture.GOOD, gesture.FAULT, "unknown"):
        print(f"  {k:12} {counts.get(k, 0)}")
    near = [g for g in results if not g.label and not g.rejected
            and g.closest_s >= hold * 0.5]
    if near:
        print(f"\n  {len(near)} serve(s) came within half the required hold "
              f"without counting.\n  Run --verbose: if those were meant as "
              f"signals, hold them longer or higher.")
    if short:
        print(f"\n  {short} serves have no landmarks late enough to hold a "
              f"gesture.\n  Re-run pass2.py --after {gesture.END:.1f} to widen "
              f"the pose window;\n  footage shot before gestures were "
              f"introduced simply has none.")

    dest = out_dir / "outcomes.csv"
    mine = corrections(dest, detected)
    if mine:
        print(f"\n  {len(mine)} corrected by hand, kept: "
              + ", ".join(f"#{n} {mine[n] or 'no signal'}" for n in sorted(mine)))
    write_csv(dest, results, mine)
    print(f"\n  {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
