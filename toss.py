#!/usr/bin/env python
"""Measure toss height and placement by tracking the ball.

Runs off the pose cache, so no pose re-run is needed.

Which axis you get depends on the camera, and no single camera gives both:

    side-on   height + forward/back   (blind to left/right)
    rear      height + left/right     (blind to forward/back)

"Tossed behind the head" is invisible from behind -- it projects onto the same
point as a ball tossed straight up -- so full toss location needs both angles.

    .venv/bin/python toss.py data/VIDEO.mp4
    .venv/bin/python toss.py data/VIDEO.mp4 --limit 8 --debug
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from tennis import ball, events, pose, session, stats, stature, videoio

ROOT = Path(__file__).parent


def _write(out_dir: Path, results: list, detectors: dict,
           flag: str = "", body_scale: float | None = None,
           by_height: bool = False) -> Path:
    """`flag` goes on every measured row, whose metres all share one scale.

    The last two columns are there only when the player gave a height.
    """
    dest = out_dir / "toss.csv"
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["serve", "apex_frame", "apex_height_torso", "apex_height_m",
                    "apex_x_torso", "x_at_contact_torso", "rise_time_s",
                    "px_per_m", "n_points", "residual_px", "detector",
                    "rejected", "warning"]
                   + (["height_px_per_m", "scale_from"] if body_scale else []))
        for m in results:
            w.writerow([m.serve_index, round(m.apex_frame, 2),
                        round(m.apex_height, 3), round(m.apex_height_m, 3),
                        round(m.apex_x, 3), round(m.x_at_contact, 3),
                        round(m.rise_time, 3), round(m.px_per_m, 1),
                        m.n_points, round(m.residual, 2),
                        detectors.get(m.serve_index, ""), m.rejected,
                        "" if m.rejected else flag]
                       + ([round(body_scale, 1), "height" if by_height else "toss"]
                          if body_scale else []))
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reject", default="")
    ap.add_argument("--before", type=float, default=1.6,
                    help="seconds before contact to start looking")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the table, leave toss.csv alone -- for "
                         "sweeping a threshold without overwriting "
                         "the number the front page quotes")
    ap.add_argument("--ignore-still", action="store_true",
                    help="force the colour detector to skip yellow blobs "
                         "that sit still for half the window, on every serve; "
                         "by default that only fills in, see ball.resolve")
    ap.add_argument("--no-fill", action="store_true",
                    help="motion and colour only, as before the fill-in "
                         "detectors existed -- the 'before' of a comparison")
    ap.add_argument("--bright", action="store_true",
                    help="also try the bright-blob detector on night footage; "
                         "opt-in until measured, see ball.detect_bright")
    ap.add_argument("--height", type=stature.parse, default=None,
                    help="the player's height, 1.78 or 178, in place of the one "
                         "kept with the session (see analyse.py --height)")
    ap.add_argument("--debug", action="store_true",
                    help="keep extracted frames for inspection")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    clock = events.clock_for(out_dir, info.fps)
    rows = {int(r["index"]): r
            for r in csv.DictReader(open(out_dir / "serves.csv"))}
    tracks = pose.load(ROOT / "cache" / info.stem / "pose.npz")
    dropped = session.rejected(out_dir, args.reject)
    if args.limit:
        tracks = tracks[: args.limit]

    work = ROOT / "cache" / info.stem / "_toss_frames"
    results: list[ball.TossMeasurement] = []
    detections: list[tuple] = []
    torsos: list[float] = []          # for the scale check below
    bodies: list[float] = []          # the same check, when a height was given
    height_m = args.height or stature.read(out_dir)
    retime: list[float] = []          # duplicate_factor per serve window

    print(f"{info.stem}   angle={info.angle}   {len(tracks)} serves")
    print(f"  axis measured: "
          f"{'height + forward/back' if info.angle == 'side' else 'height + left/right'}\n")

    for tr in tracks:
        if tr.serve_index in dropped or tr.serve_index not in rows:
            continue
        ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                           right_handed=not args.left_handed,
                           audio_offset=0)
        if ev.rejected or "contact" not in ev.frames:
            continue

        ci = ev.frames["contact"] - tr.start_frame
        if not (0 <= ci < tr.n_frames):
            continue

        torso = float(np.nanmedian(tr.torso_length()))
        shoulders = tr.xy[ci, [pose.L_SHOULDER, pose.R_SHOULDER]]
        hips = tr.xy[ci, [pose.L_HIP, pose.R_HIP]]
        wrist = tr.xy[ci, pose.R_WRIST if not args.left_handed else pose.L_WRIST]
        if not (np.isfinite(shoulders).any() and np.isfinite(wrist).all()):
            continue

        if np.isfinite(torso):
            torsos.append(torso)
        bodies.append(stature.body_px(tr, ev.frames["contact"]))
        midline = float(np.nanmean(np.concatenate([shoulders, hips])[:, 0]))
        # Everything below the shoulders is body, court, hopper and loose
        # balls -- far more numerous than the one ball we want.
        search_below = int(np.nanmean(shoulders[:, 1]))

        start = max(0, ev.frames["contact"] - int(args.before * info.fps))
        n = ev.frames["contact"] - start + 3
        serve_work = work / f"s{tr.serve_index:03d}"

        # One decode, two detectors. See tennis/ball.py: they fail on
        # different footage -- motion loses the rear sessions to everything
        # else moving down the court, colour loses the floodlit one to motion
        # blur washing the saturation out of the ball.
        written = ball.frames_for(info, start, n, serve_work)
        # Slowed footage made by repeating frames breaks the gravity scale,
        # which assumes a frame is 1/fps of real time. See `videoio`.
        retime.append(videoio.duplicate_factor([written[k] for k in sorted(written)]))
        # `ball_tracks`, not `tracks`: the pose list being iterated is called
        # that, and rebinding it here works only because the for-loop holds its
        # own reference to the original list.
        found = {"motion": ball.detect(info, start, n, serve_work,
                                       search_below, written=written)}
        plain, moving = ball.detect_colour_both(written, search_below)
        found["colour"] = moving if args.ignore_still else plain
        if not args.no_fill:
            found["colour-still"] = moving
            if args.bright:
                found["bright"] = ball.detect_bright(written, search_below)
        ball_tracks = {k: ball._reject_outliers(t, fps=info.fps)
                       for k, t in found.items()}
        detections.append((ball_tracks, tr.serve_index, ev.frames["contact"],
                           torso, midline))

        if not args.debug:
            shutil.rmtree(serve_work, ignore_errors=True)

    if not args.debug:
        shutil.rmtree(work, ignore_errors=True)

    slowed = float(np.median(retime)) if retime else 1.0
    if slowed > 1.2:
        print(f"  ! frames repeat ({slowed:.1f}x): this footage is slowed, so a "
              "scale from gravity is wrong by that factor squared")
    # The scale, the refit at that scale and which detector to believe all
    # happen in `ball.resolve`.
    body_scale = stature.scale(bodies, height_m)
    if height_m and not body_scale:
        print("  ! the whole body, feet included, was never in the picture, so "
              "the height is no use here")
    r = ball.resolve(detections, info.fps, torsos, slowed, body_scale)
    results, detectors = r.results, r.detectors
    for note in r.notes:
        print(f"  {note}")
    if r.scale:
        print(f"  camera scale from {r.source}: {r.scale:.0f} px/m")

    ok = [m for m in results if not m.rejected]
    by_det = Counter(detectors[m.serve_index] for m in ok)
    print(f"  {len(ok)}/{len(results)} serves measured"
          + (f"  ({', '.join(f'{n} by {k}' for k, n in by_det.items())})"
             if ok else ""))

    # The scale is checkable without any outside measurement: px_per_m is a
    # camera fact and the player's torso is not, so torso_px / px_per_m has to
    # come out the same in every session.
    #
    # Taken from the surviving measurements rather than from `scale`, because
    # a session with fewer than three clean arcs never gets a `scale` -- and
    # that is exactly the session whose metres are least trustworthy.
    #
    # Flagged rather than enforced: it says which sessions not to trust a metre
    # figure from, and there is no honest correction to apply from one number.
    # The flag goes into toss.csv too, because a console line is gone by the
    # time anyone reads the numbers.
    warning = ""
    if ok and torsos:
        torso_px = float(np.median(torsos))
        scale_px_m = float(np.median([m.px_per_m for m in ok]))
        # `ball.scale_warning` rather than the band inline, because
        # `ballspeed.py` divides by this same number and has to apply the
        # same test -- see that function.
        if r.by_height:
            warning = ball.FROM_HEIGHT
        elif body_scale:
            warning = ("" if stature.agree(scale_px_m, body_scale)
                       else ball.disagreement(scale_px_m, body_scale))
            print(f"  scale check: {scale_px_m:.0f} px/m by the toss, "
                  f"{body_scale:.0f} by your height")
        else:
            warning = ball.scale_flag(torso_px, scale_px_m)
        flag = "" if not warning or r.by_height else \
            "   <-- implausible; distrust this session's metres"
        print(f"  scale check: torso reads {torso_px / scale_px_m:.2f} m "
              f"(expect 0.36-0.39 side, 0.41-0.44 rear){flag}")
    print()

    bad = Counter(m.rejected for m in results if m.rejected)
    if bad:
        print("  failures: " + ", ".join(f"{k}={v}" for k, v in bad.items()))

    # Write before the empty-result bail-out.
    if args.dry_run:
        print(f"  --dry-run: {out_dir/'toss.csv'} left alone")
    else:
        _write(out_dir, results, detectors, warning, body_scale, r.by_height)
    if not ok:
        print("  no toss arcs recovered" + (
            "; the metres come from your height" if r.by_height else ""))
        # With a scale, the stages after this one still have what they need.
        return 0 if r.by_height else 1

    def stat(name, vals, unit):
        v = np.array(vals)
        print(f"  {name:<32} median {np.median(v):>6.2f} {unit}   "
              f"IQR {stats.iqr(v):>5.2f}   range {v.min():>6.2f}..{v.max():.2f}")

    axis = "forward/back" if info.angle == "side" else "left/right"
    print()
    stat("toss apex above contact", [m.apex_height for m in ok], "torso")
    stat("toss apex above contact", [m.apex_height_m for m in ok], "m")
    stat(f"apex {axis} vs midline", [m.apex_x for m in ok], "torso")
    stat(f"at contact {axis} vs midline", [m.x_at_contact for m in ok], "torso")
    stat("rise time to apex", [m.rise_time for m in ok], "s")
    stat("fit residual", [m.residual for m in ok], "px")
    stat("scale (self-calibrated)", [m.px_per_m for m in ok], "px/m")

    if not args.dry_run:
        print(f"\n  {out_dir / 'toss.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
