#!/usr/bin/env python
"""Measure how fast the ball leaves the racket, per serve.

Side footage only -- see the note in `tennis/ballspeed.py` for why a rear
camera cannot answer this.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np

from tennis import ball, ballspeed, events, pose, stats, videoio

ROOT = Path(__file__).parent


# Used only to print a km/h beside the coach clip, which has no metre scale.
# Torso lengths per second is the number to compare: it needs no such
# assumption on either side.
ASSUMED_TORSO_M = 0.38


def reference_mode(args) -> int:
    """Ball speed off a coach clip, which is retimed and has no metre scale."""
    meta_path = ROOT / "output" / "_reference" / args.reference / "reference.json"
    if not meta_path.exists():
        print(f"no such reference: {meta_path}", file=sys.stderr)
        return 1
    meta = json.loads(meta_path.read_text())
    if meta.get("angle") != "side":
        print("Rear reference: the struck ball moves down the camera axis.")
        return 1

    info = videoio.probe(ROOT / "reference" / meta["source"])
    track = pose.load(ROOT / "cache" / "_reference" / f"{args.reference}.npz")[0]
    slow = int(round(meta.get("slow", 1.0)))
    real_fps = meta.get("real_fps", info.fps * slow)
    torso = float(np.nanmedian(track.torso_length()))
    px_per_m = args.px_per_m or torso / ASSUMED_TORSO_M

    print(f"{args.reference}   retimed {slow}x   real {real_fps:g} fps   "
          f"torso {torso:.0f}px")
    if not args.px_per_m:
        print(f"  no metre scale for this footage, so km/h assumes a "
              f"{ASSUMED_TORSO_M} m torso;\n  torso lengths/sec is the "
              f"figure that compares cleanly.")

    W = pose.R_WRIST
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for rec in meta["serves"]:
            c = rec["checkpoints"].get("contact")
            if c is None:
                continue
            i = c - track.start_frame
            xy = events._smooth(track.xy[:, W])
            m = ballspeed.measure(info, rec["serve"], c, xy[i], torso,
                                  px_per_m, Path(tmp), step=slow,
                                  fps=real_fps)
            out.append(m)
            print(f"  serve {rec['serve']}: " + (m.rejected or
                  f"{m.speed_torso:5.1f} torso/s  (~{m.speed_kmh:.0f} km/h)  "
                  f"{m.n_points} pts  res {m.residual:.1f}px  "
                  f"dir {m.direction_deg:+.0f}deg"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--serves", default="", help="only these, e.g. 2,10,30")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--px-per-m", type=float, default=0.0,
                    help="override the scale from toss.csv")
    ap.add_argument("--debug", action="store_true",
                    help="print the rejection reason for every serve")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the table, leave ballspeed.csv alone -- for "
                         "sweeping a threshold without overwriting "
                         "the number the front page quotes")
    ap.add_argument("--reference", default="",
                    help="measure a coach clip instead, e.g. coach_side_flat")
    args = ap.parse_args()

    if args.reference:
        return reference_mode(args)

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    rh = not args.left_handed

    cp_path = out_dir / "checkpoints.csv"
    if not cp_path.exists():
        print(f"run pass2.py first: {cp_path} missing", file=sys.stderr)
        return 1

    if info.angle == "rear":
        print("This is rear footage. The struck ball travels away down the")
        print("camera's own axis, so its image motion is not its speed.")
        return 1

    cp: dict[int, dict[str, int]] = {}
    for r in csv.DictReader(cp_path.open()):
        cp.setdefault(int(r["serve"]), {})[r["checkpoint"]] = int(r["frame"])

    # Scale is a camera property, recovered from the curvature of the toss
    # arcs, so one value serves the whole video -- including serves whose own
    # toss fit was rejected.
    px_per_m = args.px_per_m
    if not px_per_m:
        toss_path = out_dir / "toss.csv"
        if not toss_path.exists():
            print(f"run toss.py first, or pass --px-per-m", file=sys.stderr)
            return 1
        px_per_m = ball.scale_from_toss_csv(toss_path)
        if not px_per_m:
            print("no toss arc fitted, so no scale; pass --px-per-m",
                  file=sys.stderr)
            return 1

    tracks = {t.serve_index: t for t in
              pose.load(ROOT / "cache" / info.stem / "pose.npz")}
    wanted = {int(x) for x in args.serves.split(",") if x.strip()}

    print(f"{info.path.name}   angle={info.angle}   {px_per_m:.0f} px/m")
    print(f"  {len(cp)} serves, ball tracked over "
          f"{ballspeed.TRAIL_S:.2f}s after contact")

    # Not a refusal. A session with no believable metre scale still has a
    # usable heading, a usable recession verdict and usable torso/s, and
    # `--px-per-m` is there for when the scale is known some other way.
    # A serve whose torso was never seen gives an all-NaN slice, which
    # np.nanmedian warns about on every one of them; drop those first.
    torsos = []
    for tr in pose.load(ROOT / "cache" / info.stem / "pose.npz"):
        lengths = tr.torso_length()
        if np.isfinite(lengths).any():
            torsos.append(float(np.nanmedian(lengths)))
    flag = ""
    if torsos and not args.px_per_m:
        # Saved on every measured row as well as printed: the CSV is what the
        # report and the front page read.
        flag = ball.scale_verdict(toss_path, float(np.median(torsos)), px_per_m)
        if flag == ball.FROM_HEIGHT:
            print("\n  metres come from your height, not from the toss: good to "
                  "about 8%")
        elif flag:
            print(f"\n  ! {flag}: distrust every figure below that is in m, "
                  "km/h or m/s")
    print()

    W = pose.R_WRIST if rh else pose.L_WRIST
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for n in sorted(cp):
            if wanted and n not in wanted:
                continue
            tr = tracks.get(n)
            if tr is None or "contact" not in cp[n]:
                continue
            c = cp[n]["contact"]
            i = c - tr.start_frame
            if not (0 <= i < tr.n_frames):
                continue
            xy = events._smooth(tr.xy[:, W])
            torso = float(np.nanmedian(tr.torso_length()))
            m = ballspeed.measure(info, n, c, xy[i], torso, px_per_m, work)
            results.append(m)
            if args.debug or not m.rejected:
                note = (m.rejected if m.rejected else
                        f"{m.speed_kmh:5.1f} km/h  {m.n_points} pts  "
                        f"res {m.residual:4.1f}px  anchor {m.anchor_err:.2f}t  "
                        f"dir {m.direction_deg:+.0f}deg")
                print(f"  serve {n:3d}: {note}")

    dropped = ballspeed.enforce_direction(results)
    if dropped:
        print(f"\n  {dropped} track(s) dropped for heading the wrong way")

    ok = [m for m in results if not m.rejected]
    print(f"\n  {len(ok)}/{len(results)} serves measured")
    if ok:
        v = sorted(m.speed_kmh for m in ok)
        q1, q3 = stats.quartiles(v)
        print(f"  ball speed   median {st.median(v):5.1f} km/h   "
              f"IQR {q1:.0f}-{q3:.0f}   range {v[0]:.0f}-{v[-1]:.0f}")
        t = sorted(m.speed_torso for m in ok)
        print(f"               median {st.median(t):5.1f} torso/s  "
              f"(comparable to a reference clip without a metre scale)")
        d = [m.direction_deg for m in ok]
        print(f"  direction    median {st.median(d):+.0f} deg   "
              f"spread {max(d) - min(d):.0f} deg  "
              f"(0 = horizontal, + = upward)")
        # Is this session's speed comparable with another's? The number above
        # is in-plane only, so it is understated by however much of the ball's
        # flight went away from the lens -- and the ball says so itself, by
        # how fast its image step shrinks. A session scattered around zero was
        # served across the camera; a consistently positive one was not.
        #
        # A sign test, deliberately, not the magnitude: see tennis/ballspeed.py
        # on why the per-serve v_z is too noisy to subtract.
        dec = [m.decay for m in ok if m.decay_points >= ballspeed.MIN_DECAY_POINTS]
        if len(dec) >= 5:
            pos = sum(1 for d in dec if d > 0)
            med = st.median(dec)
            vz = st.median([m.v_z_ms * 3.6 for m in ok
                            if m.decay_points >= ballspeed.MIN_DECAY_POINTS])
            verdict = ("served ACROSS the lens: speeds above are close to the "
                       "whole story" if pos <= 0.7 * len(dec) else
                       "served AWAY from the lens: speeds above are "
                       f"understated, by roughly {abs(vz):.0f} km/h in "
                       "quadrature")
            print(f"  recession    {pos}/{len(dec)} serves shrinking, "
                  f"median {med:+.4f}/frame")
            print(f"               {verdict}")
            print(f"               do not compare km/h with a session on the "
                  f"other side of this")

    if args.dry_run:
        print(f"\n  --dry-run: {out_dir/'ballspeed.csv'} left alone")
        return 0

    dest = out_dir / "ballspeed.csv"
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["serve", "speed_kmh", "speed_ms", "speed_torso_per_s",
                    "decay_per_frame", "decay_points", "v_z_ms",
                    "n_points",
                    "residual_px", "anchor_err_torso", "direction_deg",
                    "contact_lag_frames", "head_torso", "rejected",
                    "warning"])
        for m in results:
            w.writerow([m.serve_index, round(m.speed_kmh, 1),
                        round(m.speed_ms, 2), round(m.speed_torso, 1),
                        round(m.decay, 4), m.decay_points,
                        round(m.v_z_ms, 2),
                        m.n_points, round(m.residual, 2),
                        round(m.anchor_err, 2), round(m.direction_deg, 1),
                        round(m.contact_lag, 2), round(m.head_torso, 2),
                        m.rejected, "" if m.rejected else flag])
    print(f"\n  {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
