#!/usr/bin/env python
"""Rank serves by how far they deviate from your own median, and show them.

The summary in metrics.py tells you what your habit is. This tells you which
individual serves broke it, which is what you actually want to look at: five
frames chosen for being informative beats scrolling forty-three.

Deviation is measured against your own median, not any external ideal, so it
answers "which of these was unlike the rest of my session" rather than
"which was unlike a professional".

    .venv/bin/python review.py data/VIDEO.mp4                      # list metrics
    .venv/bin/python review.py data/VIDEO.mp4 --metric trophy_elbow
    .venv/bin/python review.py data/VIDEO.mp4 --metric drop_angle --worst 8
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from tennis import crop as cropmod
from tennis import events, overlay, pose, racket, session, sheets, stats, videoio
from metrics import _angle

ROOT = Path(__file__).parent

# Composite rankings. "quality" scores form; "typical" scores similarity to
# your own session. They answer different questions and often disagree.
#
# Caveat that bounds the whole idea: nothing here records whether a serve went
# in. There is no outcome data, so "best" means best on measurable mechanics,
# not most effective.
#
# Two terms are partly outcome-linked and carry double weight. Peak wrist
# speed, because a faster hand does mean a faster serve. And contact height,
# because serves struck low are more often faults. The rest are form proxies.
COMPOSITE = {
    "overall": ("contact", "overall mechanics score (higher = better)"),
    "typical": ("contact", "distance from your own median (lower = typical)"),
}

# What the two ends of each ranking should be called.
ENDS = {
    "typical": ("most unusual", "most typical"),
}
DEFAULT_ENDS = ("worst", "best")

# metric -> (sign, weight). Sign is +1 where larger is better.
QUALITY_TERMS = {
    "speed": (+1, 2.0),           # outcome-linked: faster hand, faster serve
    "contact_height": (+1, 2.0),  # outcome-linked: low contact -> often a fault
    "trophy_elbow": (+1, 1.0),
    "drop_angle": (-1, 1.0),      # smaller angle = deeper drop
    "contact_ext": (+1, 1.0),
}

# metric -> (checkpoint to display, human label, higher_is_better or None)
METRICS = {
    "trophy_elbow": ("trophy", "trophy elbow height vs shoulder (torso)", True),
    "drop_angle": ("racket_drop", "racket drop elbow angle (deg, lower=deeper)", False),
    "contact_ext": ("contact", "contact arm extension (deg)", True),
    "contact_height": ("contact", "contact wrist height vs shoulder (torso)", True),
    "toss_height": ("contact", "toss apex above contact (m)", None),
}


def _collect(rows, tracks, rh: bool, clock,
             racket_tracks: dict | None = None):
    """Per-serve metric values, keyed by serve index.

    Must agree with metrics.py serve for serve, because this ranks the serves
    that summary quotes a median of. Two things are needed for that and both
    were missing, silently:

    **Smooth first.** metrics.py smooths every joint it reads with
    `events._smooth`, the same filter `events.detect` acted on. Reading raw
    landmarks gives a different number for the same quantity -- which is what
    made rear drop angles read far beyond the 90 deg rejection gate,
    the note metrics.py carries at its own smoothing loop.

    **Take the racket's drop frame.** `racket.refine_drop` replaces the
    elbow-based `racket_drop` in pass2, metrics and the report. Without it
    `--metric drop_angle` ranked serves by the elbow angle at a frame no other
    consumer uses, and then extracted a still from that frame -- so the sheet
    showed a different picture from the report's, and the "your median" line
    printed above it was not the median in metrics.csv.
    """
    racket_tracks = racket_tracks or {}
    out: dict[int, dict] = {}
    W, E, S = ((pose.R_WRIST, pose.R_ELBOW, pose.R_SHOULDER) if rh
               else (pose.L_WRIST, pose.L_ELBOW, pose.L_SHOULDER))
    for tr in tracks:
        if tr.serve_index not in rows:
            continue
        ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                           right_handed=rh, audio_offset=0)
        if ev.rejected:
            continue
        torso = float(np.nanmedian(tr.torso_length()))
        if not np.isfinite(torso) or torso <= 1:
            continue

        if "racket_drop" in ev.frames:
            new_frame = racket.refine_drop(ev, racket_tracks.get(tr.serve_index))
            if new_frame is not None:
                ev.drop_seen(new_frame)

        xy = tr.xy.copy()
        for j in {S, E, W, *pose.SKELETON_JOINTS}:
            xy[:, j] = events._smooth(tr.xy[:, j])
        g = lambda n, j: (xy[ev.frames[n] - tr.start_frame, j]  # noqa: E731
                          if n in ev.frames and
                          0 <= ev.frames[n] - tr.start_frame < tr.n_frames
                          else np.full(2, np.nan))

        vals: dict[str, float] = {}
        ts, te = g("trophy", S), g("trophy", E)
        if np.all(np.isfinite([ts, te])):
            vals["trophy_elbow"] = (ts[1] - te[1]) / torso
        i = -1 if ev.fold is None else ev.fold - tr.start_frame
        ds, de, dw = (xy[i, j] if 0 <= i < tr.n_frames
                      else np.full(2, np.nan) for j in (S, E, W))
        if np.all(np.isfinite([ds, de, dw])):
            vals["drop_angle"] = _angle(ds, de, dw)
        cs, ce, cw = g("contact", S), g("contact", E), g("contact", W)
        if np.all(np.isfinite([cs, ce, cw])):
            vals["contact_ext"] = _angle(cs, ce, cw)
            vals["contact_height"] = (cs[1] - cw[1]) / torso

        vals["speed"] = float(ev.peak_speed)

        if vals:
            out[tr.serve_index] = {"vals": vals, "track": tr, "ev": ev,
                                   "xy": xy}
    return out


def _composite(data: dict, mode: str) -> dict[int, float]:
    """Score every serve against the session, not against an external ideal."""
    keys = [k for k in QUALITY_TERMS
            if sum(1 for d in data.values() if k in d["vals"]) >= 4]
    if not keys:
        return {}

    z: dict[str, dict[int, float]] = {}
    for k in keys:
        vals = {i: d["vals"][k] for i, d in data.items() if k in d["vals"]}
        a = np.array(list(vals.values()), float)
        med, sd = float(np.median(a)), float(np.std(a))
        sd = sd if sd > 1e-9 else 1.0
        z[k] = {i: (v - med) / sd for i, v in vals.items()}

    out: dict[int, float] = {}
    for i in data:
        parts, weights = [], []
        for k in keys:
            if i not in z[k]:
                continue
            sign, w = QUALITY_TERMS[k]
            parts.append((sign * z[k][i]) if mode == "overall" else abs(z[k][i]))
            weights.append(w if mode == "overall" else 1.0)
        if parts:
            out[i] = float(np.average(parts, weights=weights))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--metric", default="")
    ap.add_argument("--worst", type=int, default=6)
    ap.add_argument("--best", type=int, default=3,
                    help="also show this many of your best, for contrast")
    ap.add_argument("--reject", default="")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--no-overlay", action="store_true",
                    help="skip skeleton and reference geometry")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    clock = events.clock_for(out_dir, info.fps)
    rows = {int(r["index"]): r
            for r in csv.DictReader(open(out_dir / "serves.csv"))}
    tracks = pose.load(ROOT / "cache" / info.stem / "pose.npz")
    dropped = session.rejected(out_dir, args.reject)
    tracks = [t for t in tracks if t.serve_index not in dropped]
    racket_tracks = {t.serve_index: t for t in
                     racket.load(ROOT / "cache" / info.stem / "racket.npz")}

    data = _collect(rows, tracks, not args.left_handed, clock, racket_tracks)
    if not data:
        print("no usable serves", file=sys.stderr)
        return 1

    # Toss comes from its own CSV when toss.py has been run.
    toss_path = out_dir / "toss.csv"
    if toss_path.exists():
        with toss_path.open() as fh:
            for r in csv.DictReader(fh):
                i = int(r["serve"])
                if i in data and not r["rejected"]:
                    try:
                        data[i]["vals"]["toss_height"] = float(r["apex_height_m"])
                    except ValueError:
                        pass

    if not args.metric:
        print(f"{info.stem}   {len(data)} serves\n")
        print(f"{'metric':<16} {'n':>4} {'median':>9} {'IQR':>8}   shows")
        for key, (cp, label, _) in METRICS.items():
            v = np.array([d["vals"][key] for d in data.values()
                          if key in d["vals"]])
            if v.size < 3:
                continue
            print(f"{key:<16} {v.size:>4} {np.median(v):>9.2f} "
                  f"{stats.iqr(v):>8.2f}   {label}")
        print()
        for key, (_, label) in COMPOSITE.items():
            print(f"{key:<16} {'':>4} {'':>9} {'':>8}   {label}")
        print("\nPick one with --metric to see your worst serves for it.")
        print("Note: no serve outcome is recorded, so 'overall' ranks measurable")
        print("mechanics. Peak speed and contact height carry double weight as")
        print("the two terms with a real link to whether the serve works.")
        return 0

    key = args.metric
    if key in COMPOSITE:
        mode = key
        checkpoint, label = COMPOSITE[key]
        scores = _composite(data, mode)
        if len(scores) < 4:
            print("not enough serves to rank")
            return 1
        for i, v in scores.items():
            data[i]["vals"][key] = v
        METRICS[key] = (checkpoint, label, mode == "overall")

    if key not in METRICS:
        matches = [k for k in METRICS if args.metric.lower() in k]
        if len(matches) != 1:
            print(f"unknown metric {args.metric!r}; choose from "
                  f"{', '.join(METRICS)}")
            return 1
        key = matches[0]

    checkpoint, label, higher_better = METRICS[key]
    have = [(i, d["vals"][key], d) for i, d in data.items() if key in d["vals"]]
    if len(have) < 4:
        print(f"only {len(have)} serves have {key}")
        return 1

    vals = np.array([v for _, v, _ in have])
    median = float(np.median(vals))
    # Rank by signed badness where a direction exists, absolute deviation
    # otherwise. For consistency-only metrics (toss height) any deviation from
    # your own norm is what matters, in either direction.
    if higher_better is None:
        ranked = sorted(have, key=lambda t: -abs(t[1] - median))
    else:
        ranked = sorted(have, key=lambda t: (t[1] if higher_better else -t[1]))

    lo_name, hi_name = ENDS.get(key, DEFAULT_ENDS)
    width = max(len(lo_name), len(hi_name)) + 2
    print(f"{info.stem}   {label}")
    print(f"  your median {median:.2f}   n={len(have)}\n")
    print(f"  {lo_name:<{width}}", end="")
    for i, v, _ in ranked[: args.worst]:
        print(f"#{i}={v:.2f}  ", end="")
    print(f"\n  {hi_name:<{width}}", end="")
    for i, v, _ in ranked[-args.best:][::-1]:
        print(f"#{i}={v:.2f}  ", end="")
    print("\n")

    work = ROOT / "cache" / info.stem / "_review"
    groups: list[tuple[str, str, list]] = []
    for tag, group in ((lo_name.upper(), ranked[: args.worst]),
                       (hi_name.upper(), ranked[-args.best:][::-1])):
        items = []
        for i, v, d in group:
            tr, ev = d["track"], d["ev"]
            if checkpoint not in ev.frames:
                continue
            box = cropmod.compute(tr, info.width, info.height,
                                  frames=[f for _, f in ev.ordered()])
            w = videoio.extract_range(info, ev.frames[checkpoint], 1, work,
                                      prefix=f"{tag}_{i:03d}_",
                                      crop=box.as_tuple())
            if not w:
                continue
            path = list(w.values())[0]
            if not args.no_overlay:
                import cv2
                img = cv2.imread(str(path))
                fi = ev.frames[checkpoint] - tr.start_frame
                if img is not None and 0 <= fi < tr.n_frames:
                    # No audio_offset here: it belongs to events.detect(),
                    # which already placed ev.frames above. Passing it to the
                    # drawing call raised TypeError and broke --metric
                    # entirely, after the frames had been extracted.
                    #
                    # The smoothed copy, so the skeleton drawn here is the one
                    # the number beside it was measured from -- and the one
                    # report.py draws. Raw landmarks also visibly crawl frame
                    # to frame, which reads as detection failure when it is not.
                    cv2.imwrite(str(path), overlay.draw(
                        img, d["xy"][fi], box.as_tuple(), highlight=key,
                        right_handed=not args.left_handed))
            d_med = v - median
            items.append((path, f"#{i}   {v:.2f}   "
                                f"({d_med:+.2f} vs med)"))
        if items:
            groups.append((tag, f"{len(items)} serves", items))

    if not groups:
        print("  no frames to show")
        return 1

    dest = sheets.pair_sheet(
        groups, out_dir / "sheets" / f"_review_{key}.jpg", cell_width=340,
        title=f"{info.stem} - {label}   (your median {median:.2f})")
    print(f"  {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
