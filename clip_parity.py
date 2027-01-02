#!/usr/bin/env python
"""Compare a session the Android app analysed with the desktop's own answer.

    python clip_parity.py out/parity/side_session clips/side_session.mp4

The emulator check in ANDROID.md. The app's AnalysisTest leaves a session folder;
this runs the desktop over the same clip and compares, stage by stage:

- the serves found (the set must match);
- the frame of each checkpoint (same frame, or one off);
- the scale by the player's height, when the session has one;
- every metric, per serve, against what the desktop itself reads when only the
  tracker's starting frame moves, plus a small tolerance.

The desktop side is the pipeline's real functions in the port's two known
departures: the true torso, with the two gates that are denominated in torsos
converted along with it, and a window that closes 1 s after contact instead of
5. Racket-drop frames come from the forearm on both sides, since the port has no
racket tracker.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import metrics
from tennis import (audio, ball, events, legs, motion, pose, segment, stature, timing,
                    videoio)

ROOT = Path(__file__).parent
BEFORE_S, AFTER_S = 2.5, 1.0          # Analysis.kt

# The lowest forearm hangs on contact, so it is off by contact's own frame and one
# of its own.
FRAME_TOL = {"racket_drop": 2}
UNIT_TOL = {"deg": 6.0, "torso": 0.06, "m": 0.03}
TOSS_UNITS = {"toss_height": "m", "toss_forward": "torso"}
TORSO_BAND = ball.PLAUSIBLE_TORSO_M
SCALE_TOL = 0.04                      # of the px/m by the player's height
CONTACT_TOL = 2                       # further apart, they are different serves


# How many frames later the desktop's window opens, on its extra passes. The
# pixels are the same and only the tracker's memory differs, so what moves
# between passes is measurement noise (CLAUDE.md, "Traps").
#
# With the box that cut the hand off (`pose.ROI_PAD`) seven passes read one
# contact arm of the 25 fps side sample anywhere from 131 to 176 deg. They stay
# within a few degrees now, the elbow at the drop within about 20. No port can be held closer to the desktop than the desktop is
# to itself, so the phone has to land inside what the passes gave, plus UNIT_TOL.
SHIFTS = (0, 3, 6, 9, 12, 15, 18)


def _values(tr, ev, right_handed: bool) -> dict[str, float]:
    m: dict[str, list] = {k: [] for k in metrics.METRIC_KEYS}
    if "trophy" in ev.frames:
        metrics.serve_values(tr, ev, right_handed, None, None, None, m)
    return {k: v[0] for k, v in m.items() if v}


def desktop(clip: Path, angle: str, right_handed: bool,
            phone: list[dict[str, int]], height_m: float | None = None
            ) -> tuple[dict[int, dict], dict, tuple]:
    """Accepted serves by contact frame, each one's values over every pass, and
    the scale by the player's height with whether the metres came from it."""
    pose.TRUE_TORSO = True             # what Pose.kt measures; the gates follow
    info = videoio.probe(clip)
    model = pose.model_for(angle)
    if info.has_audio:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            videoio.extract_audio(info, wav)
            transients, _ = audio.find_transients(wav)
        found = segment.select_serves(segment.score_transients(
            transients, motion.compute(info), info.fps))
    else:
        tr = pose.analyse_clip(info, model)
        found = segment.serves_from_pose(tr.xy, info.fps, info.height, right_handed)
    at = {c.index: c.frame for c in found}
    n0 = int(BEFORE_S * info.fps)
    total = int((BEFORE_S + AFTER_S) * info.fps)
    by = {c.index: c for c in found}
    out: dict[int, dict] = {}
    noise: dict[int, dict[str, list]] = {}
    ball_at: list[tuple[int, object, int, int]] = []
    of: dict[int, int] = {}                      # candidate -> contact, first pass
    for shift in SHIFTS:
        tracks = pose.analyse_windows(
            info, [(c.index, max(0, c.frame - n0) + shift, total - shift)
                   for c in found], model)
        tracks = [legs.mend(t) for t in tracks]
        if info.has_audio and not shift:
            heard = {c.index: c.time + info.audio_start for c in found}
            with tempfile.TemporaryDirectory() as tmp:
                d = timing.measure(info, tracks, heard, right_handed, Path(tmp))
            print(f"  the sound comes {d.seconds * 1000:.0f} ms after the strike, "
                  f"by the ball on {d.serves} of {d.of} tosses")
            at = {i: round((t - d.seconds) * info.fps) for i, t in heard.items()}
        for tr in tracks:
            ev = events.detect(tr, at[tr.serve_index],
                               right_handed=right_handed, audio_offset=0)
            if ev.rejected:
                if not shift:
                    print(f"  desktop rejects {by[tr.serve_index].time:.2f} s: "
                          f"{ev.rejected}")
                continue
            values = _values(tr, ev, right_handed)
            theirs = next((f for f in phone
                           if abs(f["contact"] - ev.contact) <= CONTACT_TOL), {})
            there = _values(tr, dataclasses.replace(
                ev, frames={**ev.frames, **theirs}), right_handed)
            if not shift:
                ball_at.append((ev.contact, tr, ev.contact,
                                theirs.get("contact", ev.contact)))
                of[tr.serve_index] = ev.contact
                out[ev.contact] = {"frames": ev.frames, "peak": ev.peak_speed,
                                   "values": values}
            if tr.serve_index in of:
                seen = noise.setdefault(of[tr.serve_index], {})
                for reading in (values, there):
                    for k, v in reading.items():
                        seen.setdefault(k, []).append(v)
    # Read at its own contact and at the phone's, like the pose: a frame later
    # the ball has fallen another 10 cm.
    own, ruler = tosses(info, [(k, tr, c) for k, tr, c, _ in ball_at],
                        right_handed, height_m)
    there, _ = tosses(info, [(k, tr, c) for k, tr, _, c in ball_at],
                      right_handed, height_m)
    for k in own:
        out[k]["values"].update(own[k])
        for reading in (own[k], there[k]):
            for name, v in reading.items():
                noise[k].setdefault(name, []).append(v)
    return out, noise, ruler


def tosses(info, serves: list, right_handed: bool, height_m: float | None
           ) -> tuple[dict[int, dict], tuple]:
    """`toss.py`'s numbers for `serves` (key, pose, contact frame), named as the
    app names them, and (px/m by the height, whether the metres came from it)."""
    # In true torsos, like everything here.
    ball.PLAUSIBLE_TORSO_M = tuple(v / events.LEGACY_TORSO_RATIO
                                   for v in TORSO_BAND)
    ball.INCUMBENTS = ("colour", "motion")      # Toss.kt says why
    hand = pose.R_WRIST if right_handed else pose.L_WRIST
    dets, went = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for k, tr, contact in serves:
            i = contact - tr.start_frame
            sh = tr.xy[i, [pose.L_SHOULDER, pose.R_SHOULDER]]
            hips = tr.xy[i, [pose.L_HIP, pose.R_HIP]]
            torso = float(np.nanmedian(tr.torso_length()))
            below = int(np.nanmean(sh[:, 1]))
            start = max(0, contact - int(1.6 * info.fps))
            work = Path(tmp) / f"{contact}"
            written = ball.frames_for(info, start, contact - start + 3, work)
            plain, moving = ball.detect_colour_both(written, below)
            found = {"motion": ball.detect(info, start, 0, work, below, written=written),
                     "colour": plain, "colour-still": moving}
            dets.append(({n: ball._reject_outliers(t, fps=info.fps)
                          for n, t in found.items()}, k, contact, torso,
                         float(np.nanmean(np.concatenate([sh, hips])[:, 0]))))
            went.append(tr.xy[i, hand, 0] - tr.xy[i - round(0.12 * tr.fps), hand, 0])
    body = stature.scale([stature.body_px(tr, c) for _, tr, c in serves], height_m)
    r = ball.resolve(dets, info.fps, [d[3] for d in dets], body_scale=body)
    ok = [m for m in r.results if not m.rejected]
    at = float(np.median([m.px_per_m for m in ok])) if ok else None
    metres = bool(ok) and (stature.agree(at, body) if body else
                           ball.scale_ok(float(np.median([d[3] for d in dets])), at))
    net = np.sign(np.nanmedian(went)) if went else 0
    print("  toss: scale", r.scale, "by height", body, r.by_height, "net", net, ", ".join(
        f"{m.serve_index} {m.rejected or f'{m.apex_height_m:.2f} m, {m.x_at_contact:.2f}'} "
        f"{r.detectors[m.serve_index]}" for m in r.results))
    return {m.serve_index: {} if m.rejected else
            {**({"toss_height": m.apex_height_m} if metres else {}),
             "toss_forward": m.x_at_contact * net} for m in r.results}, (body, r.by_height)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("clip", type=Path)
    ap.add_argument("--toss", action="store_true",
                    help="fail on the serves, their contact and the toss only: a clip "
                         "with sky added is posed differently, and side_session is "
                         "where the rest is held to the desktop")
    args = ap.parse_args()
    dev = json.loads((args.session / "session.json").read_text())
    desk, noise, (body, by_height) = desktop(
        args.clip, dev["angle"], dev["right_handed"],
        [s["frames"] for s in dev["serves"]], dev.get("height_m"))
    units = {k: v[1] for k, v in metrics.LABELS.items()} | TOSS_UNITS
    bad = []

    phone = {s["frames"]["contact"]: s for s in dev["serves"]}
    pairs = []
    for c, s in sorted(phone.items()):
        near = min(desk, key=lambda d: abs(d - c), default=None)
        if near is None or abs(near - c) > CONTACT_TOL:
            bad.append(f"the phone has a serve at frame {c} and the desktop does not")
        else:
            pairs.append((near, desk[near], s))
    for d in desk:
        if not any(p[0] == d for p in pairs):
            bad.append(f"the desktop has a serve at frame {d} and the phone does not")
    if body:
        with (args.session / "toss.csv").open() as fh:
            row = next(csv.DictReader(fh))
        theirs, from_height = float(row["height_px_per_m"]), row["scale_from"] == "height"
        print(f"  px/m by the height: {body:.1f} desktop, {theirs:.1f} phone; "
              f"used for the metres: {by_height} desktop, {from_height} phone")
        if abs(theirs / body - 1) > SCALE_TOL or from_height != by_height:
            bad.append(f"scale by the height {theirs:.1f} against {body:.1f}")
    print(f"{args.clip.name}: {len(phone)} serves on the phone, {len(desk)} on the desktop")

    for c, d, s in pairs:
        print(f"\n  serve at frame {c}   peak wrist speed {d['peak']:.1f} desktop, "
              f"{s['peak_speed']:.1f} phone")
        for name in events.CHECKPOINTS:
            a, b = d["frames"].get(name), s["frames"].get(name)
            ok = a is not None and b is not None and abs(a - b) <= FRAME_TOL.get(name, 1)
            ok = ok or a == b
            print(f"    {name:24} {a!s:>8} {b!s:>8}  {'ok' if ok else 'DIFFERS'}")
            if not ok and (name == "contact" or not args.toss):
                bad.append(f"serve {c}: {name} {a} against {b}")
        for k in sorted(set(d["values"]) | set(s["values"])):
            a, b = d["values"].get(k), s["values"].get(k)
            tol = UNIT_TOL[units[k]]
            seen = noise[c].get(k, [])
            lo, hi = (min(seen), max(seen)) if seen else (0.0, 0.0)
            ok = a is not None and b is not None and lo - tol <= b <= hi + tol
            fa, fb = (f"{v:.2f}" if v is not None else "-" for v in (a, b))
            print(f"    {k:24} {fa:>8} {fb:>8}  {'ok' if ok else 'DIFFERS':8}"
                  f"desktop {lo:.2f} to {hi:.2f}")
            if not ok and (k in TOSS_UNITS or not args.toss):
                bad.append(f"serve {c}: {k} {fb} against {lo:.2f} to {hi:.2f}")

    print()
    for b in bad:
        print(f"  ! {b}")
    print("  parity holds" if not bad else f"  {len(bad)} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
