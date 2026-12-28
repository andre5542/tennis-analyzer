#!/usr/bin/env python
"""Compare metrics across sessions, so you can see whether work is landing.

Reads every output/<video>/metrics.csv (and toss.csv where present) and prints
each metric over time with the change from the first session.

Read median and IQR as separate results. They answer different questions:

    median moves   -> you changed the movement
    IQR shrinks    -> you made it repeatable

The second usually lags the first, and a session where the median improves
while the IQR widens is normal -- it means you are finding the new pattern
sometimes. That is worth seeing rather than guessing at.

    .venv/bin/python progress.py
    .venv/bin/python progress.py --metric "Trophy elbow height vs shoulder"
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import index
from tennis import ball, pose, provenance, stats

ROOT = Path(__file__).parent

# Metrics worth tracking, with the direction that counts as improvement.
# None means "no inherent better direction -- watch the spread instead".
TRACKED = {
    "Trophy elbow height vs shoulder": ("up", "elbow higher at trophy"),
    "Racket drop depth (elbow)": (None, "watch IQR: consistency"),
    "Racket drop depth (racket)": ("down", "racket tip reaching lower"),
    "Racket head speed (km/h)": ("up", "faster racket head"),
    "Contact arm extension": ("up", "straighter at contact"),
    "Contact wrist height vs shoulder": ("up", "reaching higher"),
    "Deepest knee bend": ("down", "more leg drive"),
    "Trophy knee angle": ("down", "more loaded at trophy"),
}

# The smallest change that gets called better or worse, the same bar as the
# front page. The knee has no entry on the front page and takes the arm's 5
# degrees.
WORTH = {
    "Trophy elbow height vs shoulder": index.DIRECTION["trophy_elbow"][1],
    "Racket drop depth (racket)": index.DIRECTION["drop_depth"][1],
    "Racket head speed (km/h)": index.DIRECTION["drop_speed"][1],
    "Contact arm extension": index.DIRECTION["contact_ext"][1],
    "Contact wrist height vs shoulder": index.DIRECTION["contact_h"][1],
    "Deepest knee bend": index.DIRECTION["contact_ext"][1],
    "Trophy knee angle": index.DIRECTION["contact_ext"][1],
}


def verdict(metric: str, now: dict, then: dict) -> str:
    """What a change is called: nothing, unless it is worth a name."""
    better = TRACKED[metric][0]
    if not better:
        return ""
    if min(now["n"], then["n"]) < index.MIN_N:
        return "  too few serves to say"
    if not stats.moved(now, then, WORTH[metric]):
        return "  about the same"
    delta = now["median"] - then["median"]
    return "  better" if (delta > 0) == (better == "up") else "  worse"


def _sessions(angle: str) -> list[tuple[str, Path]]:
    """Sessions for one camera angle only.

    Sessions marked set-aside are dropped for the same reason at one remove:
    this prints the change since the first session, and a single mistimed
    session in the middle of that line is a step that never happened.
    """
    from tennis import session

    out = ROOT / "output"
    if not out.is_dir():
        return []
    return [(d.name, d / "metrics.csv") for d in sorted(out.iterdir())
            if (d / "metrics.csv").exists() and d.name.startswith(angle + "_")
            and not session.set_aside(d)]


def _read(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            rows[r["metric"]] = {k: v if k in ("metric", "warning")
                                 else float(v or 0) for k, v in r.items()}
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="", help="show only this metric")
    args = ap.parse_args()

    any_shown = False
    for angle in ("side", "rear"):
        sessions = _sessions(angle)
        if not sessions:
            continue
        any_shown = True
        print(f"\n{'=' * 62}\n{angle.upper()} view - {len(sessions)} session(s)\n{'=' * 62}")
        if len(sessions) == 1:
            print(f"baseline only ({sessions[0][0]}); "
                  f"record another {angle} session to see change\n")
        _report(sessions, args)

    if not any_shown:
        print("no metrics.csv found - run metrics.py on a video first")
        print("videos must be named side_*.mp4 or rear_*.mp4")
        return 1
    return 0


def _report(sessions, args) -> None:

    data = {name: _read(path) for name, path in sessions}
    names = [n for n, _ in sessions]

    # Advisory, never a refusal -- during development every artefact is stale
    # by this test and that is the correct reading. See `tennis/provenance.py`.
    stale = [(n, provenance.outdated(p)) for n, p in sessions]
    stale = [(n, why) for n, why in stale if why]
    if stale:
        print(f"  ! {len(stale)} session(s) have a metrics.csv older than the "
              f"code that writes it.\n"
              f"    Re-run metrics.py on them before reading a change as the "
              f"player changing.")
        for n, why in stale:
            print(f"      {n:<24} predates {why}")
        print()

    width = max(len(n) for n in names) + 2
    for metric, (_, note) in TRACKED.items():
        if args.metric and args.metric.lower() not in metric.lower():
            continue
        present = [n for n in names if metric in data[n]]
        if not present:
            continue

        print(f"{metric}   ({note})")
        # A flagged value is shown with its reason and compared with nothing,
        # and it is never the session the others are compared with.
        # A session read before the wider crop (`pose.ROI_PAD`) has no `reading`
        # column, and its numbers at contact are off by more than any change.
        # Nor is one read by another pose model compared (`pose.MODEL_OF_ANGLE`).
        kind = {n: ("reading" in data[n][metric],
                    pose.model_used(ROOT / "cache" / n / "pose.npz"))
                for n in present}
        old = [n for n in present if kind[n] != kind[present[-1]]]
        sound = [n for n in present if not data[n][metric].get("warning")
                 and n not in old]
        first = data[sound[0]][metric]["median"] if sound else 0.0
        for n in present:
            row = data[n][metric]
            if row.get("warning"):
                print(f"   {n:<{width}} median {row['median']:>8.2f}   "
                      f"IQR {row['iqr']:>6.2f}   n={int(row['n']):<4}"
                      f"  ! {ball.how_sure(row['warning'])}: {row['warning']}")
                continue
            if n in old:
                change = "  (read by another version, not compared)"
            elif n == sound[0]:
                change = ""
            else:
                change = (f"  ({row['median'] - first:+.2f})"
                          + verdict(metric, row, data[sound[0]][metric]))
            pm = stats.margin(row["iqr"], row["n"], row.get("reading", 0))
            print(f"   {n:<{width}} median {row['median']:>8.2f} "
                  f"+/- {pm:<6.2f} "
                  f"IQR {row['iqr']:>6.2f}   n={int(row['n']):<4}{change}")
        print()

    # Toss, when it has been measured.
    toss_rows = []
    for n in names:
        p = ROOT / "output" / n / "toss.csv"
        if not p.exists():
            continue
        with p.open() as fh:
            rs = [r for r in csv.DictReader(fh)
                  if not r["rejected"] and r["apex_height_m"]
                  not in ("", "nan")]
        vals = [float(r["apex_height_m"]) for r in rs]
        if vals:
            vals.sort()
            mid = vals[len(vals) // 2]
            # `stats.iqr`, so this row is comparable with the ones
            # above it, which come from `metrics.csv`.
            why = next((r["warning"] for r in rs if r.get("warning")), "")
            toss_rows.append((n, mid, stats.iqr(vals), len(vals), why))

    if toss_rows:
        print("Toss apex above contact   (lower = less falling time to time)")
        base = next(((r[0], r[1]) for r in toss_rows if not r[4]), None)
        for n, mid, iqr, cnt, why in toss_rows:
            if why:
                change = f"  ! {ball.how_sure(why)}: {why}"
            else:
                change = "" if n == base[0] else f"  ({mid-base[1]:+.2f} m)"
            print(f"   {n:<{width}} median {mid:>8.2f} m  "
                  f"IQR {iqr:>6.2f}   n={cnt:<4}{change}")
        print()


if __name__ == "__main__":
    raise SystemExit(main())
