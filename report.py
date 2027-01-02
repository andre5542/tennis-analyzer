#!/usr/bin/env python
"""Build a self-contained HTML report for a session.

No server, no dependencies beyond what the pipeline already uses. Open the
file in a browser.

Everything it shows already exists on disk after pass2/metrics/toss -- this is
a presentation layer, not new analysis. The one thing it can add is a dense
frame strip per serve (--frames), because scrubbing a JPEG sequence is exact
where frame-stepping an HTML <video> is not.

    .venv/bin/python report.py data/VIDEO.mp4
    .venv/bin/python report.py data/VIDEO.mp4 --frames        # add scrubbing
    .venv/bin/python report.py data/VIDEO.mp4 --frames --width 420
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tennis import crop as cropmod
from tennis import ball as ballmod
from tennis import (events, gesture, legs, overlay, pose, provenance, racket,
                    readings, serve_type, session, stats, videoio)
from metrics import _angle, deepest_knee
from outcomes import by_hand

ROOT = Path(__file__).parent


def _primary_still(out_dir: Path, paths: list[str], frame_no: int) -> Path | None:
    """The still for exactly `frame_no`, found by its name, not its position.

    This used to take the middle of the list, which is wrong twice over:

      - contact's window is deliberately asymmetric, (-4, +2) frames, because
        the audio pick errs late (pass2.py). The middle of seven stills is
        contact-1, so every annotated contact frame was rendered one frame
        early -- on footage where the ball crosses the strings in one frame.
      - a stale still from an earlier run widens the list further.

    Either way the skeleton came from ev.frames[name] while the pixels came
    from a different frame, so the overlay sat on a pose the player was not in
    yet. Match the frame number and the two cannot disagree.
    """
    want = f"_{frame_no:06d}.jpg"
    for rel in paths:
        if rel.endswith(want):
            return out_dir / rel
    return None


# What an annotated still is drawn from besides the still itself. Changing a
# marker, a target or a label rewrites no source frame, so mtime against `src`
# alone cannot see it: adding the `racket_drop` target left every existing
# racket-drop annotation on disk with no target on it and nothing saying so,
# which is the `contact`-declared-but-not-drawn failure arriving by a different
# route. Same question as `provenance.outdated`, asked of a JPEG.
_DRAWN_BY = ("tennis/overlay.py", "report.py")


def _stale(dst: Path, src: Path) -> bool:
    """Does `dst` need redrawing from `src`?

    Comparing mtimes ties the annotation to the still it was drawn from, so
    anything upstream that rewrites the stills invalidates them automatically
    -- and against `_DRAWN_BY` as well, so a change to the drawing does too.
    """
    if not dst.exists():
        return True
    made = dst.stat().st_mtime
    if src.exists() and made < src.stat().st_mtime:
        return True
    return any(made < (ROOT / m).stat().st_mtime for m in _DRAWN_BY
               if (ROOT / m).exists())


# Annotated copies: each checkpoint drawn with the geometry its own number
# describes. Only the values that checkpoint actually explains are printed on
# it -- listing all of them on every frame would say nothing about which one
# that frame is evidence for.
#
# Maps a serve record's field names to the names overlay.annotate knows. They
# differ, and a mismatch fails silently -- the value simply does not get drawn
# -- so keep the translation explicit rather than relying on the two sets of
# names happening to agree.
SHOW = {
    "trophy": {"trophy_elbow": "trophy_elbow"},
    "racket_drop": {"drop": "drop_angle",
                    "drop_depth": "racket_drop_depth"},
    "contact": {"contact_ext": "contact_ext",
                "contact_h": "contact_height",
                "toss": "toss_height"},
    "follow_through": {},
}


# Below this many measured drops, the "deepest quartile" is one or two serves
# and the target is drawn from noise. Same reasoning as index.MIN_N, which
# refuses to quote an IQR over fewer than five values.
MIN_TARGET_N = 5


def drop_depth_target(serves: list[dict]) -> float | None:
    """The racket-drop depth to draw a target at, from the session's own serves.

    `None` under MIN_TARGET_N, where a quartile is not a quartile.
    """
    v = [s["drop_depth"] for s in serves if s.get("drop_depth") is not None]
    if len(v) < MIN_TARGET_N:
        return None
    return stats.quartiles(v)[0]


def _annotate(pending: list[dict], out_dir: Path, serves: list[dict],
              right_handed: bool, rebuild: bool) -> None:
    """Draw the annotated checkpoint stills, after every serve is measured.

    A second pass rather than part of the main loop, because the racket-drop
    target is a session-level number (`drop_depth_target`) and the first serve
    cannot know it. Everything else was captured serve by serve where it
    already existed.
    """
    if not pending:
        return
    import cv2

    target_depth = drop_depth_target(serves)

    for job in pending:
        rec, ev = job["rec"], job["ev"]
        xy, box, torso = job["xy"], job["box"], job["torso"]
        adir = out_dir / "annotated" / f"serve{job['serve_index']:03d}"
        adir.mkdir(parents=True, exist_ok=True)
        rec["annotated"] = {}
        for name, paths in rec["frames"].items():
            src = _primary_still(out_dir, paths, ev.frames[name])
            if src is None:
                continue
            dst = adir / f"{name}.jpg"
            if _stale(dst, src) or rebuild:
                img = cv2.imread(str(src))
                i = ev.frames[name] - job["start_frame"]
                if img is None or not (0 <= i < job["n_frames"]):
                    continue
                vals = {dst_k: rec.get(src_k)
                        for src_k, dst_k in SHOW.get(name, {}).items()}
                ann = overlay.annotate(img, xy[i], box, name, vals,
                                       right_handed=right_handed)
                ann = overlay.draw_target(
                    ann, xy[i], box, name, right_handed=right_handed,
                    racket_tip=job["racket_tip"],
                    target_depth_torso=target_depth, torso_px=torso)
                if name == "racket_drop" and job["racket_tip"] is not None:
                    ann = overlay.draw_racket_tip(
                        ann, job["racket_tip"], box,
                        interpolated=job["tip_is_interpolated"])
                cv2.imwrite(str(dst), ann)
            if dst.exists():
                rec["annotated"][name] = str(dst.relative_to(out_dir))


def build(info, args) -> Path:
    out_dir = ROOT / "output" / info.stem
    clock = events.clock_for(out_dir, info.fps)
    rows = {int(r["index"]): r
            for r in csv.DictReader(open(out_dir / "serves.csv"))}
    tracks = pose.load(ROOT / "cache" / info.stem / "pose.npz")
    rh = not args.left_handed
    dropped = session.rejected(out_dir, args.reject)
    if dropped:
        print(f"  rejecting serve(s) {', '.join(str(n) for n in sorted(dropped))}")

    racket_tracks = {t.serve_index: t for t in
                     racket.load(ROOT / "cache" / info.stem / "racket.npz")}

    # Only labels a HUMAN set override the classifier. Re-deriving costs
    # nothing and is always current.
    #
    # See pass2.py for why a missing `source` counts as auto.
    labels = {}
    lp = out_dir / "labels.csv"
    if lp.exists():
        labels = {int(r["serve"]): (r.get("label") or "").strip()
                  for r in csv.DictReader(open(lp))
                  if (r.get("source") or "auto").strip().lower() != "auto"}

    toss, toss_x, apex_px = {}, {}, []
    met_x = {}                        # where the ball was at contact, sideways
    tp = out_dir / "toss.csv"
    if tp.exists():
        for r in csv.DictReader(open(tp)):
            if not r["rejected"]:
                try:
                    toss[int(r["serve"])] = float(r["apex_height_m"])
                    toss_x[int(r["serve"])] = float(r["apex_x_torso"])
                    apex_px.append(float(r["apex_height_m"]) *
                                   float(r["px_per_m"]))
                    met_x[int(r["serve"])] = float(r["x_at_contact_torso"])
                except (KeyError, ValueError):
                    pass
    # A camera property, recovered from the toss arc's own curvature -- one
    # value for the whole session, same source ballspeed.py already uses.
    px_per_m = ballmod.scale_from_toss_csv(tp)
    # Metric key -> why its values should not be believed. Filled from the two
    # CSVs here and from the scale once the serves are read, then written into
    # summary.json, serve_metrics.csv and the top of the page.
    suspect: dict[str, str] = {}
    torsos: list[float] = []
    ball_says = False                 # ballspeed.csv carries its own verdict

    # Outgoing ball speed and the post-serve hand signal, both optional -- the
    # first only exists for side footage, the second only for sessions filmed
    # after gestures were introduced.
    ball, outcome, corrected = {}, {}, {}
    bp = out_dir / "ballspeed.csv"
    if bp.exists():
        for r in csv.DictReader(open(bp)):
            if not r["rejected"]:
                try:
                    ball[int(r["serve"])] = float(r["speed_kmh"])
                    ball_says = "warning" in r
                    if r.get("warning"):
                        suspect["ball"] = r["warning"]
                except ValueError:
                    pass
    op = out_dir / "outcomes.csv"
    if op.exists():
        for r in csv.DictReader(open(op)):
            if r.get("outcome"):
                outcome[int(r["serve"])] = r["outcome"]
            if by_hand(r):            # kept: what the video said, to go back to
                corrected[int(r["serve"])] = r.get("read") or ""

    # How much sky the strip crop needs above the checkpoint crop for the ball
    # to stay in frame at apex. Measured, not guessed: toss.csv gives the apex
    # height in metres and the pixel scale recovered from the arc itself. One
    # value for the whole video so every strip shares an aspect ratio and the
    # scrubber does not jump between serves.
    toss_headroom = int(np.median(apex_px) * 1.15) if len(apex_px) >= 5 else 0

    W, E, S = ((pose.R_WRIST, pose.R_ELBOW, pose.R_SHOULDER) if rh
               else (pose.L_WRIST, pose.L_ELBOW, pose.L_SHOULDER))

    # Coach references, matched on angle first and serve type second. Angle is
    # non-negotiable: comparing a front-view trophy against a side-view one
    # compares projection, not technique. Serve type matters nearly as much,
    # since a kick and a flat legitimately differ at trophy and contact.
    refs = {}
    ref_root = ROOT / "output" / "_reference"
    if ref_root.is_dir():
        for meta_path in sorted(ref_root.glob("*/reference.json")):
            meta = json.loads(meta_path.read_text())
            if meta.get("angle") != info.angle or not meta.get("serves"):
                continue
            first = meta["serves"][0]
            base = Path("..") / "_reference" / meta_path.parent.name
            strip = first.get("strip")
            # Keyed by NAME, not by type. Keyed by type, a second flat
            # reference silently replaced the first: adding pro_side_flat
            # deleted coach_side_flat from every report, and the comparison
            # pane went on calling the result "coach".
            refs[meta["name"]] = {
                "name": meta["name"],
                "type": meta.get("type", ""),
                # A retiming this pipeline measured, versus one it could not.
                # duplicate_factor only sees frames repeated by an encoder; a
                # clip captured at a high rate has every frame distinct and
                # reads as real time. Where that is the case the rate cannot
                # be compared at all, and the UI has to say so instead of
                # implying a factor of 1.
                "slow_known": bool(meta.get("slow", 1.0) != 1.0),
                "caveat": meta.get("caveat", ""),
                "source": meta.get("source", ""),
                "note": meta.get("slow_motion_note", ""),
                "slow": meta.get("slow", 1.0),
                # Without it the two scrubbers would be comparable frame by
                # frame but not second by second.
                "real_fps": meta.get("real_fps", meta.get("fps", 30.0)),
                "checkpoints": first.get("checkpoints", {}),
                "strip": strip and {
                    "first": strip["first"],
                    "paths": [str(base / p) for p in strip["paths"]],
                    "pose": strip.get("pose")},
                "frames": {k: {"plain": str(base / v["plain"]),
                               "annotated": str(base / v["annotated"])}
                           for k, v in first["frames"].items()},
            }
    if refs:
        print(f"  coach references for {info.angle}: "
              f"{', '.join(k or 'untyped' for k in refs)}")

    strip_dir = out_dir / "strips"
    if args.frames:
        strip_dir.mkdir(parents=True, exist_ok=True)

    # Side-view classification is session-relative, so it needs every serve
    # before it can label any of them; gather evidence first.
    side_calls = {}
    net = 0                           # which way the net is, side view only
    if info.angle == "side":
        ev_list, upswings = [], []
        for tr in tracks:
            # Rejected serves must not vote here either: both classifiers are
            # session-relative, so a serve that is not a serve shifts the
            # baseline every other serve is judged against.
            if tr.serve_index in dropped or tr.serve_index not in rows:
                continue
            e = events.detect(tr, clock.contact(rows[tr.serve_index]),
                              right_handed=rh, audio_offset=0)
            if not e.rejected and "contact" in e.frames:
                upswings.append((tr, e.frames["contact"]))
            if e.rejected or "follow_through" not in e.frames:
                continue
            t = float(np.nanmedian(tr.torso_length()))
            gg = lambda n, j: tr.xy[e.frames[n] - tr.start_frame, j]  # noqa: E731
            cw, ch = gg("contact", W), gg("contact", pose.R_HIP if rh else pose.L_HIP)
            fw, fh = gg("follow_through", W), gg("follow_through",
                                                 pose.R_HIP if rh else pose.L_HIP)
            if not np.all(np.isfinite([cw, ch, fw, fh])):
                continue
            ev_list.append(serve_type.SideEvidence(
                tr.serve_index, float((cw[0] - ch[0]) / t),
                float((fw[0] - fh[0]) / t), toss_x.get(tr.serve_index)))
        side_calls = serve_type.classify_side(ev_list)
        net = ballmod.netward(upswings, rh)

    # The rear view needs the same treatment, for the same reason: how far the
    # finish sits from the body midline has a zero point that moves with the
    # camera, so a fixed threshold classifies the camera.
    rear_calls = {}
    if info.angle == "rear":
        raw = []
        for tr in tracks:
            # Rejected serves must not vote here either: both classifiers are
            # session-relative, so a serve that is not a serve shifts the
            # baseline every other serve is judged against.
            if tr.serve_index in dropped or tr.serve_index not in rows:
                continue
            e = events.detect(tr, clock.contact(rows[tr.serve_index]),
                              right_handed=rh, audio_offset=0)
            c = serve_type.classify(tr, e, right_handed=rh)
            if c is not None:
                raw.append(c)
        rear_calls = serve_type.classify_rear_session(raw)

    serves = []
    pending: list[dict] = []          # annotation work, drawn after the loop
    for tr in tracks:
        if tr.serve_index in dropped or tr.serve_index not in rows:
            continue
        ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                           right_handed=rh, audio_offset=0)
        if ev.rejected:
            continue

        # Same correction pass2.py and metrics.py apply -- the racket's own
        # frame in place of the elbow-based one, when there's enough
        # coverage to trust it. Applied before the crop box and the
        # checkpoint-still lookup below, so the picture and the number stay
        # in agreement (see _stale's docstring on what happens when they do
        # not).
        rk = racket_tracks.get(tr.serve_index)
        racket_frame = None
        if "racket_drop" in ev.frames:
            racket_frame = racket.refine_drop(ev, rk)
            if racket_frame is not None:
                ev.drop_seen(racket_frame)

        torso = float(np.nanmedian(tr.torso_length()))
        if np.isfinite(torso):
            torsos.append(torso)
        xy = tr.xy.copy()
        for j in {S, E, W, pose.L_SHOULDER, pose.R_SHOULDER,
                  pose.L_HIP, pose.R_HIP, pose.L_WRIST, pose.R_WRIST,
                  *pose.SKELETON_JOINTS}:
            xy[:, j] = events._smooth(tr.xy[:, j])
        for hip, knee, ankle in zip(*legs.PAIRS[:3]):
            legs.without_lost(xy, tr.xy, hip, knee, ankle)

        def at(name, j):
            if name not in ev.frames:
                return np.full(2, np.nan)
            i = ev.frames[name] - tr.start_frame
            return xy[i, j] if 0 <= i < tr.n_frames else np.full(2, np.nan)

        t_sh, t_el = at("trophy", S), at("trophy", E)
        # Where the elbow's fold is read, which without the racket's own frame
        # is a little before the drop: see `events.ServeEvents.fold`.
        i = -1 if ev.fold is None else ev.fold - tr.start_frame
        d_sh, d_el, d_wr = (xy[i, j] if 0 <= i < tr.n_frames
                            else np.full(2, np.nan) for j in (S, E, W))
        c_sh, c_el, c_wr = at("contact", S), at("contact", E), at("contact", W)

        # Position-based drop depth and racket-head speed, from the same
        # track the frame correction above came from. See metrics.py for
        # the identical computation and why `tip_at` (not a fresh guess) is
        # the right way to read a position off a frame `refine_drop` chose.
        racket_tip = None
        racket_depth = None
        racket_speed_kmh = None
        if rk is not None and "racket_drop" in ev.frames:
            # The tip, and the depth read off it, only when `refine_drop`
            # chose this frame -- see metrics.py for the measurement. The
            # marker matters as much as the number here: drawing a racket
            # tip on a frame the elbow picked puts a confident magenta dot
            # on a still where the racket is somewhere else entirely, which
            # is exactly what F9 was looking at.
            if racket_frame is not None:
                racket_tip = racket.tip_at(rk, ev.frames["racket_drop"])
            if racket_tip is not None and np.isfinite(d_sh[1]):
                racket_depth = float((d_sh[1] - racket_tip[1]) / torso)
        if rk is not None:
            # Outside the `racket_drop` guard, because `peak_head_speed` scans
            # the whole track and never looks at the drop frame -- the same
            # condition `metrics.py` applies. That is a fact about the current
            # drop gate, not about this code, and the gate is under active
            # work.
            speed = racket.peak_head_speed(rk, tr.fps, torso, px_per_m=px_per_m)
            if speed is not None and speed.speed_ms is not None:
                racket_speed_kmh = round(speed.speed_ms * 3.6, 1)

        box = cropmod.compute(tr, info.width, info.height,
                              frames=[f for _, f in ev.ordered()])

        # Only the two real classes reach the UI. "unclear" and
        # "arm-still-up" are the classifier declining to call it, which is a
        # diagnostic, not a serve type -- showing them as though they were
        # would imply a distinction that does not exist.
        kick = ""
        call = (rear_calls.get(tr.serve_index) if info.angle == "rear"
                else side_calls.get(tr.serve_index))
        if call and call.label in ("kick", "flat-or-slice"):
            kick = call.label

        rec = {
            "n": tr.serve_index,
            "t": float(rows[tr.serve_index]["time"]),
            "speed": round(ev.peak_speed, 1),
            "trophy_elbow": (float((t_sh[1] - t_el[1]) / torso)
                             if np.all(np.isfinite([t_sh, t_el])) else None),
            "drop": (_angle(d_sh, d_el, d_wr)
                     if np.all(np.isfinite([d_sh, d_el, d_wr])) else None),
            # The racket never got behind the back. Kept rather than rejected
            # -- see events.MIN_OVERHEAD_RISE -- so it has to be visible, or a
            # session with no drop at all reads as one with a shallow one.
            "shallow": bool(ev.shallow_drop),
            "drop_depth": racket_depth,
            "drop_speed": racket_speed_kmh,
            "contact_ext": (_angle(c_sh, c_el, c_wr)
                            if np.all(np.isfinite([c_sh, c_el, c_wr])) else None),
            "contact_h": (float((c_sh[1] - c_wr[1]) / torso)
                          if np.all(np.isfinite([c_sh, c_wr])) else None),
            # A knee bends towards the net, which from behind is towards the
            # lens: the angle hardly moves there, so it is left out.
            "knee": (deepest_knee(xy, ev.frames["contact"] - tr.start_frame,
                                  tr.fps, rh)
                     if info.angle == "side" and "contact" in ev.frames
                     else None),
            # One camera sees how far in front the ball was met, or how far
            # across, never both.
            "front": (met_x[tr.serve_index] * net
                      if info.angle == "side" and net
                      and tr.serve_index in met_x else None),
            "across": (met_x.get(tr.serve_index)
                       if info.angle == "rear" else None),
            # Trophy to contact, in seconds. The headline progress metric --
            # it cannot improve without the toss coming down, and comparing it
            # against the coach needs seconds rather than frames.
            "swing": (round((ev.frames["contact"] - ev.frames["trophy"]) /
                            info.fps, 3)
                      if "trophy" in ev.frames and "contact" in ev.frames
                      else None),
            "toss": toss.get(tr.serve_index),
            "ball": ball.get(tr.serve_index),
            "outcome": outcome.get(tr.serve_index, ""),
            # The signal as read, on a serve whose outcome was corrected by
            # hand; None on every other.
            "outcome_read": corrected.get(tr.serve_index),
            "label": labels.get(tr.serve_index, "") or kick,
            "checkpoints": {k: v for k, v in ev.ordered()},
            "frames": {},
            "annotated": {},
            "strip": None,
            "pose": None,
            "slowmo": None,
            "ref": None,
            "ref_group": "",
            "export": None,
            "coach": None,
        }

        # Prefer a coach clip of the same serve type; fall back to any clip
        # for this angle rather than to a different type, since angle is the
        # harder constraint.
        if refs:
            label = (labels.get(tr.serve_index, "") or kick or "").lower()
            # Store the key, not the clip. A coach clip carries a strip of
            # 150-odd paths, and inlining it into every serve record would
            # repeat the same list each time in the page source.
            pick = None
            for r in refs.values():
                t = r.get("type", "")
                if t and label and (t in label or label in t):
                    pick = r["name"]
                    break
            rec["coach"] = pick or next(iter(refs.values()))["name"]

        # Existing checkpoint stills, already on disk.
        # Iterate CHECKPOINTS, not ev.frames. detect() inserts contact first
        # because the drop and trophy are located relative to it, so the dict's
        # insertion order is contact -> drop -> trophy -> follow-through, which
        # is not the order the serve happens in.
        sd = out_dir / "frames" / f"serve{tr.serve_index:03d}"
        if sd.is_dir():
            for name in events.CHECKPOINTS:
                if name not in ev.frames:
                    continue
                hits = sorted(sd.glob(f"{name}_*.jpg"))
                if hits:
                    rec["frames"][name] = [
                        str(p.relative_to(out_dir)) for p in hits]
                    rec.setdefault("frame_no", {})[name] = ev.frames[name]

        # Annotation is deferred to a second pass over the whole session --
        # see `_annotate` -- because the racket-drop target is the player's own
        # deepest quartile, which is not known until every serve has been
        # measured. Everything the drawing needs is captured here, where it
        # exists, rather than recomputed there.
        if not args.no_annotate and rec["frames"]:
            pending.append({
                "rec": rec, "serve_index": tr.serve_index, "ev": ev,
                "xy": xy, "start_frame": tr.start_frame,
                "n_frames": tr.n_frames, "box": box.as_tuple(),
                "torso": torso, "racket_tip": racket_tip,
                "tip_is_interpolated": (
                    rk is None or ev.frames.get("racket_drop") not in rk.frames),
            })

        clip = out_dir / "slowmo" / f"serve{tr.serve_index:03d}_slow.mp4"
        if clip.exists():
            rec["slowmo"] = str(clip.relative_to(out_dir))

        # Dense strip for scrubbing. Anchored to contact, not to the first
        # checkpoint: trophy sits only ~20 frames before contact, so starting
        # there opens after the ball has already left the hand. The toss
        # becomes trackable around contact-30 and is released a little before
        # that, so the default lead has to clear roughly a second.
        # --frames asks for strips to be EXTRACTED. Strips that are already on
        # disk are used either way: re-running report.py without the flag used
        # to publish a page with no scrubber at all while 40 serve directories
        # of frames sat untouched next to it, and the page gave no sign. Same
        # family as `_stale` -- there, a cached file was trusted when it should
        # not have been; here, one was ignored when it should not have been.
        sdir = strip_dir / f"serve{tr.serve_index:03d}"
        if args.frames or any(sdir.glob("f_*.jpg")):
            first = ev.frames["contact"] - int(round(args.lead * info.fps))
            last = max(ev.frames.values()) + int(round(args.trail * info.fps))
            if args.rebuild and sdir.exists():
                shutil.rmtree(sdir)
            # Taller than the checkpoint crop, so the toss stays visible.
            sx0, sy0, sx1, sy1 = box.as_tuple()
            sy0 = max(0, sy0 - toss_headroom)
            # Even height, for the reason crop.compute already forces it on
            # the checkpoint box: ffmpeg rounds an odd crop dimension DOWN,
            # so the frame comes back a pixel shorter than the box it was
            # asked for. Adding the headroom here undoes that guarantee --
            # an odd headroom, or the clamp at the top of the frame biting,
            # flips the parity back. One pixel is invisible on screen and is
            # exactly the kind of drift that the box.json check below exists
            # to refuse, so fix it rather than widening the tolerance.
            if (sy1 - sy0) % 2:
                sy0 += 1
            # NOT widened, though it was tried. On the rear view the struck
            # ball leaves the strip a fraction of a second after contact, so a wider
            # box looks like the fix. It is not: what stays trackable afterwards is
            # something else, most likely the next ball being dropped.
            strip_box = (sx0, sy0, sx1, sy1)

            # The box the frames on disk were CUT with, recorded beside them.
            #
            # The crop is measured from the checkpoint frames, so it moves
            # whenever a checkpoint moves -- a corrected audio offset, the
            # racket-drop fix, the even-dimension change.
            #
            # A stale strip cannot be repaired from the JPEG, which knows its
            # size but not its origin, so a box that no longer matches means
            # re-extracting. Legacy strips have no box.json and are treated as
            # unknown for the same reason -- guessing here is what caused this.
            box_path = sdir / "box.json"
            saved = None
            if box_path.exists():
                try:
                    saved = tuple(json.loads(box_path.read_text()))
                except (ValueError, OSError):
                    saved = None
            if sdir.is_dir() and saved != strip_box:
                shutil.rmtree(sdir, ignore_errors=True)

            existing = sorted(sdir.glob("f_*.jpg")) if sdir.is_dir() else []
            if not existing:
                written = videoio.extract_range(
                    info, max(0, first), last - first + 1, sdir,
                    prefix="f_", quality=5, crop=strip_box)
                if args.overlay:
                    import cv2
                    for fno, path in written.items():
                        i = fno - tr.start_frame
                        if not (0 <= i < tr.n_frames):
                            continue
                        img = cv2.imread(str(path))
                        if img is None:
                            continue
                        img = overlay.draw(img, tr.xy[i], strip_box,
                                           right_handed=rh)
                        h, w = img.shape[:2]
                        scale = args.width / w
                        cv2.imwrite(str(path), cv2.resize(
                            img, (args.width, int(h * scale))))
                existing = sorted(sdir.glob("f_*.jpg"))
                if existing:
                    sdir.mkdir(parents=True, exist_ok=True)
                    box_path.write_text(json.dumps(list(strip_box)))
            if existing:
                rec["strip"] = {
                    "first": int(existing[0].stem.split("_")[1]),
                    "paths": [str(p.relative_to(out_dir)) for p in existing],
                }
                rec["pose"] = pose.strip_landmarks(
                    xy, tr.start_frame,
                    [int(p.stem.split("_")[1]) for p in existing], strip_box,
                    pose.image_size(existing[0]))

        serves.append(rec)

    _annotate(pending, out_dir, serves, right_handed=rh, rebuild=args.rebuild)

    serves.sort(key=lambda r: r["n"])
    # Ball speed keeps the verdict `ballspeed.py` saved with it when there is
    # one, because that script can be handed a scale measured some other way.
    flag = ballmod.scale_verdict(tp, float(np.median(torsos)), px_per_m) if torsos else ""
    if flag:
        suspect["toss"] = suspect["drop_speed"] = flag
        if not ball_says:
            suspect["ball"] = flag
    fast = racket.head_speed_flag([s["drop_speed"] for s in serves])
    if fast:
        suspect["drop_speed"] = "; ".join(
            w for w in (suspect.get("drop_speed"), fast) if w)
    suspect = {k: w for k, w in suspect.items()
               if any(s.get(k) is not None for s in serves)}
    for k, w in suspect.items():
        print(f"  ! {k} is {ballmod.how_sure(w)} here: {w}")
    _write_summary(info, out_dir, serves, suspect,
                   pose.ROI_PAD if pose.current(
                       ROOT / "cache" / info.stem / "pose.npz", info.angle)
                   else None)
    _write_serve_metrics(out_dir, serves, suspect)
    _pick_references(serves)
    if not args.no_export:
        _build_exports(info, out_dir, serves, medians_for_export(serves),
                       suspect)
    return _write_html(info, out_dir, serves,
                       {r["name"]: r for r in refs.values()}, suspect)


SUMMARY_METRICS = [
    ("trophy_elbow", "trophy elbow vs shoulder", "torso"),
    ("swing", "trophy to contact", "s"),
    ("drop", "racket drop", "deg"),
    ("drop_depth", "racket drop depth", "torso"),
    ("drop_speed", "racket head speed", "km/h"),
    ("contact_ext", "contact extension", "deg"),
    ("contact_h", "contact height", "torso"),
    ("front", "ball in front at contact", "torso"),
    ("across", "ball to the right at contact", "torso"),
    ("knee", "deepest knee bend", "deg"),
    ("toss", "toss above contact", "m"),
    ("ball", "ball speed", "km/h"),
    ("speed", "peak wrist speed", "torso/s"),
]


# The name `readings.csv` has for the metrics above that pose alone measures.
READING_OF = {"trophy_elbow": "trophy_elbow_h", "drop": "drop_elbow_ang",
              "contact_ext": "contact_elbow_ang", "contact_h": "contact_wrist_h",
              "knee": "min_knee_ang"}


# What each per-serve number means, for the popup on the serve detail panel.
# `what` is the measurement, `unit` its units, `better` which way is good --
# or None where there is no better direction and the number is context.
#
# `only` names the camera angle the metric is valid at; at any other angle the
# popup says so instead of quietly showing a number that cannot mean what it
# appears to. That is the same rule index.py enforces between sessions, moved
# down to the individual figure, because this panel is where someone actually
# reads one.
STAT_HELP = {
    "trophy_elbow": dict(
        title="trophy elbow vs shoulder", unit="torso lengths",
        what="Height of the hitting elbow above the shoulder line at the "
             "trophy position, divided by your own torso length so it does "
             "not change with how far away the camera was. Negative means "
             "the elbow is below the shoulder.",
        better="higher", only="",
        note="Measured against the camera's viewpoint, so a session shot "
             "from a different height is not comparable to this one."),
    "swing": dict(
        title="trophy to contact", unit="seconds",
        what="Elapsed time from the trophy position to contact.",
        better=None, only="",
        note="Shorter is not automatically better; it tracks rhythm, and it "
             "moves when the toss height moves."),
    "drop": dict(
        title="racket drop (elbow angle)", unit="degrees",
        what="Elbow angle at the racket-drop checkpoint. Where the racket "
             "itself was tracked and found (see 'racket drop depth' below), "
             "the checkpoint is the frame the racket is actually lowest, "
             "and this angle is usually close to straight. Where the racket was not found, this falls back to the "
             "old definition: the deepest elbow fold before contact, which "
             "typically sits some frames earlier than the racket's own low "
             "point.",
        better=None, only="side",
        note="Read 'racket drop depth' for how deep the drop actually was; "
             "read this for the arm shape at that moment."),
    "drop_depth": dict(
        title="racket drop depth", unit="torso lengths",
        what="How far below the shoulder line the racket tip sits at the "
             "racket-drop checkpoint, from tracking the racket itself "
             "(a general-purpose object detector, not a pose landmark -- "
             "MediaPipe has no racket keypoint). Negative means below the "
             "shoulder, which is normal at a real drop.",
        better="lower", only="side",
        note="Only present where the detector found the racket with enough "
             "confidence near this frame; blank is a missing measurement, "
             "not a shallow drop."),
    "drop_speed": dict(
        title="racket head speed", unit="km/h",
        what="Peak speed of the racket head itself in the frames around "
             "contact, from the same racket track as the depth figure "
             "above -- not the hitting wrist's speed, which is slower "
             "since the racket head is farther from the shoulder's axis "
             "of rotation.",
        better="higher", only="side",
        note="Needs a toss-arc scale (toss.csv) to convert to km/h; without "
             "one this is blank even when the racket was tracked."),
    "contact_ext": dict(
        title="contact extension", unit="degrees",
        what="Angle at the hitting elbow at contact. 180 is a perfectly "
             "straight arm.",
        better="higher", only="side",
        note="From behind, the same serve reads less extended than in the "
             "side view, purely from foreshortening. Never compare this "
             "figure with one from the other camera position."),
    "contact_h": dict(
        title="contact height", unit="torso lengths",
        what="Height of the hitting wrist above the shoulder line at "
             "contact, in torso lengths.",
        better="higher", only=""),
    "front": dict(
        title="ball in front at contact", unit="torso lengths",
        what="How far in front of the middle of your body the ball was when "
             "you met it, towards the net. Negative means it was behind you. "
             "It comes from the toss: its path, carried on to contact.",
        better=None, only="side",
        note="Blank when the toss was not tracked."),
    "across": dict(
        title="ball to the right at contact", unit="torso lengths",
        what="How far to the right of the middle of your body the ball was "
             "when you met it, seen from behind. Negative means to the left. "
             "It comes from the toss: its path, carried on to contact.",
        better=None, only="rear",
        note="Blank when the toss was not tracked."),
    "knee": dict(
        title="deepest knee bend", unit="degrees",
        what="The smallest angle at the knee on the hitting side, from 1.3 "
             "seconds before contact to half a second after. 180 is a "
             "straight leg.",
        better="lower", only="side",
        note="Side view only. From behind, the knee bends towards the camera "
             "and the angle hardly changes."),
    "toss": dict(
        title="toss above contact", unit="metres",
        what="How far the ball's apex sat above the point where you struck "
             "it -- so, how far it fell before contact.",
        better="lower", only="side",
        note="It falls whenever contact RISES, even with the toss unchanged, "
             "so it cannot separate the two on its own. The shoulder-"
             "referenced apex is the figure that answers 'did the toss come "
             "down'."),
    "ball": dict(
        title="ball speed", unit="km/h",
        what="Speed of the struck ball as it leaves the racket, from its "
             "track across the frame.",
        better="higher", only="side",
        note="Side view only. From behind, the ball flies down the camera's "
             "own axis and its image motion is not its speed."),
    "speed": dict(
        title="peak wrist speed", unit="torso lengths/second",
        what="Fastest the hitting wrist travels during the swing.",
        better=None, only="",
        note="The peak lands AFTER contact -- about 4 frames from the side, "
             "12 from behind -- so it is not a contact measurement."),
}


def _stat_help(angle: str, suspect: dict[str, str] | None = None) -> dict:
    """STAT_HELP with the angle rule and any warning for this session."""
    out = {}
    for key, h in STAT_HELP.items():
        d = dict(h)
        only = d.pop("only", "")
        d["valid"] = (not only) or only == angle
        d["onlyat"] = only
        if key in (suspect or {}):
            d["note"] = (f"Not believable in this session: {suspect[key]}. "
                         + d.get("note", ""))
        out[key] = d
    return out


def _write_summary(info, out_dir: Path, serves: list[dict],
                   suspect: dict[str, str] | None = None,
                   roi_pad: float | None = None) -> None:
    """One machine-readable block per session, for the index page.

    Written here rather than scraped back out of report.html, which embeds the
    same numbers but as a JavaScript literal inside a page that is meant to be
    looked at, not parsed.
    """
    import collections
    import re as _re

    m = _re.match(r"(?:side|rear)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})",
                  info.stem)
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""
    clock = f"{m.group(4)}:{m.group(5)}" if m else ""

    # Each metric's margin for one serve; see tennis/readings.py.
    reading = readings.read_csv(out_dir / "readings.csv",
                                {s["n"] for s in serves})
    metrics = {}
    for key, label, unit in SUMMARY_METRICS:
        v = sorted(s[key] for s in serves if s.get(key) is not None)
        if not v:
            continue
        # See the module docstring; `index.py` reads this field and nothing
        # else to decide whether a metric is "a habit" or "inconsistent".
        metrics[key] = {"label": label, "unit": unit, "n": len(v),
                        "median": float(np.median(v)), "iqr": stats.iqr(v),
                        "min": v[0], "max": v[-1]}
        # Only on a metric that has one, so a healthy session's block is
        # unchanged. `index.py` marks it and compares it with nothing.
        if key in (suspect or {}):
            metrics[key]["warning"] = suspect[key]
        if READING_OF.get(key) in reading:
            metrics[key]["reading"] = reading[READING_OF[key]]

    summary = {
        # Which code wrote this and when. `progress.py` and `index.py` read
        # the same question off mtimes via `provenance.outdated`; this is the
        # copy that survives the file being moved or looked at by hand.
        "provenance": provenance.stamp("summary.json", "report.py", out_dir),
        "stem": info.stem, "angle": info.angle, "date": date, "time": clock,
        "fps": info.fps, "width": info.width, "height": info.height,
        "n_serves": len(serves),
        "n_shallow_drop": sum(1 for s_ in serves if s_.get("shallow")),
        "types": dict(collections.Counter(
            s["label"] for s in serves if s["label"])),
        "outcomes": dict(collections.Counter(
            s["outcome"] or "unknown" for s in serves)),
        "metrics": metrics,
        "report": f"{info.stem}/report.html",
    }
    if roi_pad:
        summary["roi_pad"] = roi_pad
        summary["pose_model"] = pose.model_name(info.angle)
    aside = session.set_aside(out_dir)
    if aside:
        summary["set_aside"] = aside
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


# The per-serve numbers, as data rather than as a JavaScript literal inside a
# page meant to be looked at.
#
# `_write_summary`'s own docstring makes the argument against scraping the page
# for the *session* summary; it applies per serve for the same reason.
#
# Every scalar field, and nothing structural. `frames`, `strip`, `pose`,
# `annotated`, `export` and `checkpoints` are paths and landmark blobs for the
# page to render, which a CSV has no way to carry and no reader has wanted.
#
# `warning` names the columns not to believe on that row, and is empty on a
# healthy session.
SERVE_METRIC_FIELDS = ["n", "t", "label", "outcome", "shallow"] + \
    [k for k, _, _ in SUMMARY_METRICS] + ["warning"]


def _write_serve_metrics(out_dir: Path, serves: list[dict],
                         suspect: dict[str, str] | None = None) -> Path:
    dest = out_dir / "serve_metrics.csv"
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SERVE_METRIC_FIELDS)
        for s in sorted(serves, key=lambda r: r["n"]):
            s = {**s, "warning": "; ".join(
                f"{k}: {why}" for k, why in (suspect or {}).items()
                if s.get(k) is not None)}
            w.writerow(["" if s.get(k) is None else s.get(k)
                        for k in SERVE_METRIC_FIELDS])
    return dest


def medians_for_export(serves: list[dict]) -> dict:
    out = {}
    for k in ("trophy_elbow", "drop", "drop_depth", "contact_ext", "contact_h",
              "front", "across", "knee", "toss", "speed"):
        v = [s[k] for s in serves if s.get(k) is not None]
        if v:
            out[k] = float(np.median(v))
    return out


EXPORT_FIELDS = [
    ("trophy_elbow", "trophy elbow vs shoulder (torso lengths, + = above)"),
    ("drop", "racket drop elbow angle (deg, smaller = deeper)"),
    ("drop_depth", "racket tip vs shoulder at the drop (torso lengths, - = below)"),
    ("contact_ext", "arm extension at contact (deg, 180 = straight)"),
    ("contact_h", "contact wrist height vs shoulder (torso lengths)"),
    ("front", "ball in front of the body at contact (torso lengths, + = towards the net)"),
    ("across", "ball beside the body at contact (torso lengths, + = to the right)"),
    ("knee", "deepest knee bend (deg, 180 = straight)"),
    ("toss", "toss apex above contact (m)"),
    ("speed", "peak wrist speed (torso lengths/sec)"),
]


OUTCOME_WORDS = {gesture.GOOD: "it went in", gesture.FAULT: "fault",
                 gesture.EXCEPTIONAL: "one to reproduce"}


def _export_readme(info, rec: dict, med: dict,
                   suspect: dict[str, str] | None = None) -> str:
    """Context for whoever receives the zip, not just pictures.

    Without it the images are ambiguous: which frame is which moment, what the
    drawn lines mean, and which limitations the numbers carry.
    """
    L = [f"Tennis serve - {info.stem}, serve #{rec['n']} "
         f"at {rec['t']:.2f}s", ""]
    L.append("Frames are named for the moment they capture. Files ending")
    L.append("_annotated have the measured geometry drawn on: a green")
    L.append("horizontal through the shoulder, the arm chain in red, and a")
    L.append("blue target marker where a reference position exists.")
    L.append("")
    L.append("Measurements for this serve, against my own session median:")
    for k, desc in EXPORT_FIELDS:
        v = rec.get(k)
        if v is None:
            continue
        tail = f"   (session median {med[k]:.2f})" if k in med else ""
        if k in (suspect or {}):
            tail += "   NOT RELIABLE: the metre scale failed its check"
        L.append(f"  {desc}: {v:.2f}{tail}")
    if rec.get("label"):
        L.append(f"  serve type: {rec['label']}")
    said = OUTCOME_WORDS.get(rec.get("outcome"), rec.get("outcome"))
    hand = rec.get("outcome_read") is not None
    if said:
        L.append(f"  outcome: {said}, " + ("set by hand" if hand else
                 "from the player's hand signal on the video"))
    L.append("")
    L.append("Caveats worth knowing before advising:")
    L.append(f"- {info.fps:g} fps footage. Contact falls between frames, so the")
    L.append("  chosen frame is within about one frame "
             f"({1000 / info.fps:.0f} ms) of true contact.")
    L.append("- Single camera, so every measurement is a 2D projection:")
    L.append("  depth is invisible and angles are projected, not true 3D.")
    if rec.get("drop_depth") is not None:
        L.append("- The racket was tracked on this serve. The racket_drop frame is")
        L.append("  where its tip is lowest, and the elbow angle is taken there.")
    else:
        L.append("- The racket was not found at this serve's drop, so 'racket drop'")
        L.append("  is elbow flexion, not true racket-head depth.")
    if not said:
        L.append("- Nothing records whether this serve went in.")
    return "\n".join(L) + "\n"


def _export_stale(dest: Path, out_dir: Path, rec: dict) -> bool:
    """Same question as `_stale`, asked of the export zip."""
    if not dest.exists():
        return True
    made = dest.stat().st_mtime
    sources = [out_dir / "metrics.csv", out_dir / "checkpoints.csv",
               out_dir / "outcomes.csv"]
    for rel in (rec.get("annotated") or {}).values():
        sources.append(out_dir / rel)
    if rec.get("slowmo"):
        sources.append(out_dir / rec["slowmo"])
    return any(s.exists() and made < s.stat().st_mtime for s in sources)


def _build_exports(info, out_dir: Path, serves: list[dict], med: dict,
                   suspect: dict[str, str] | None = None) -> None:
    """Pre-build one zip per serve.

    Built here rather than in the browser: a page opened from disk cannot read
    its own files, so a client-side zip would have needed the folder served
    over HTTP. A file on disk needs nothing.
    """
    import zipfile

    edir = out_dir / "exports"
    edir.mkdir(parents=True, exist_ok=True)
    for rec in serves:
        dest = edir / f"{info.stem}_serve{rec['n']:03d}.zip"
        if not (_export_stale(dest, out_dir, rec) or args_rebuild.get("v")):
            rec["export"] = str(dest.relative_to(out_dir))
            continue
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for name, paths in rec["frames"].items():
                src = _primary_still(out_dir, paths, rec["frame_no"][name])
                if src is not None and src.exists():
                    z.write(src, f"{name}.jpg")
            for name, rel in (rec.get("annotated") or {}).items():
                src = out_dir / rel
                if src.exists():
                    z.write(src, f"{name}_annotated.jpg")
            if rec.get("slowmo"):
                src = out_dir / rec["slowmo"]
                if src.exists():
                    z.write(src, "slowmotion.mp4")
            z.writestr("README.txt", _export_readme(info, rec, med, suspect))
        rec["export"] = str(dest.relative_to(out_dir))


args_rebuild = {"v": False}


def _pick_references(serves: list[dict]) -> None:
    """Choose one reference serve per serve type, from the player's own data.

    Same type matters: a kick and a flat legitimately differ at trophy and at
    contact, so holding one up against the other would flag a deliberate
    difference as a fault. Serves whose type is unknown are compared against
    the whole session instead, which is the best available.

    The reference is the player's own best-scoring serve, not an external
    ideal — it is demonstrably reachable, since they already did it.
    """
    from review import QUALITY_TERMS
    keymap = {"speed": "speed", "contact_height": "contact_h",
              "trophy_elbow": "trophy_elbow", "drop_angle": "drop",
              "contact_ext": "contact_ext"}

    # Membership and candidate pool are separate. Unlabelled serves are
    # compared against the whole session, but that pool must not be written
    # back onto the labelled serves -- doing so overwrote their same-type
    # references with a session-wide one.
    members: dict[str, list[dict]] = {}
    for s in serves:
        members.setdefault(s["label"] or "", []).append(s)

    for tag, member_list in members.items():
        group = serves if tag == "" else member_list
        if len(group) < 4 or len(member_list) < 1:
            continue
        zs: dict[str, dict[int, float]] = {}
        for term, (sign, weight) in QUALITY_TERMS.items():
            k = keymap[term]
            vals = {s["n"]: s[k] for s in group if s.get(k) is not None}
            if len(vals) < 4:
                continue
            a = np.array(list(vals.values()), float)
            med, sd = float(np.median(a)), float(np.std(a))
            zs[term] = {i: sign * (v - med) / (sd if sd > 1e-9 else 1.0)
                        for i, v in vals.items()}
        if not zs:
            continue
        best, best_score = None, -1e9
        for s in group:
            parts = [(zs[t][s["n"]], QUALITY_TERMS[t][1])
                     for t in zs if s["n"] in zs[t]]
            if not parts:
                continue
            score = float(np.average([p for p, _ in parts],
                                     weights=[w for _, w in parts]))
            if score > best_score:
                best, best_score = s["n"], score
        if best is None:
            continue
        for s in member_list:
            if s["n"] != best:
                s["ref"] = best
                s["ref_group"] = tag or "session"


def _write_html(info, out_dir: Path, serves: list[dict],
                coaches: dict[str, dict] | None = None,
                suspect: dict[str, str] | None = None) -> Path:
    def med(key):
        v = [s[key] for s in serves if s[key] is not None]
        return float(np.median(v)) if v else None

    medians = {k: med(k) for k in
               ("trophy_elbow", "swing", "drop", "drop_depth", "drop_speed",
                "contact_ext", "contact_h", "front", "across", "knee",
                "toss", "ball")}

    # Each camera sees one of these and not the other: no empty columns.
    cols = ([("front", "in front", 2), ("knee", "knee&deg;", 0)]
            if info.angle == "side" else [("across", "to the right", 2)])
    contact_col = "\n  ".join(f'<th data-k="{k}">{h}</th>' for k, h, _ in cols)
    contact_js = "".join(f'["{k}","{k}",{dp}],' for k, _, dp in cols)

    # A set-aside session keeps its page, so the page has to say so itself --
    # otherwise the numbers on it read exactly like any other session's, which
    # is the whole failure being guarded against.
    aside = session.set_aside(out_dir)
    banner = ""
    if aside:
        lines = "".join(f"<p>{html.escape(p)}</p>" for p in
                        aside.split("\n\n") if p.strip())
        banner = (f'<div class="setaside"><strong>Set aside &mdash; these '
                  f'numbers are not counted anywhere.</strong>{lines}'
                  f'<p>The frames and clips below are still good; treat the '
                  f'measurements as indicative only.</p></div>')

    if suspect:
        labels = {k: lab for k, lab, _ in SUMMARY_METRICS}
        lines = "".join(f"<p>{html.escape(labels[k])}: {html.escape(w)}</p>"
                        for k, w in suspect.items())
        rough = all(ballmod.FROM_HEIGHT == w for w in suspect.values())
        banner += (f'<div class="setaside"><strong>Some numbers here are '
                   f'{"approximate" if rough else "not believable"}.</strong>'
                   f'{lines}<p>Everything in m or km/h comes from one scale, '
                   + ('here your own height because the toss gave none: good '
                      'to about 8%. ' if rough else 'measured off the toss. ')
                   + 'Angles, torso lengths and timings do not use it.</p></div>')

    # The set-aside banner is the one thing above the fold in BOTH views: it
    # says the numbers on the page do not count, which is as true of a single
    # serve's stats as of the table's. Everything else that used to sit here
    # -- title, sub, the two explanations -- lives inside #browse now, because
    # a detail view is opened dozens of times a session and every one of them
    # started with a scroll past prose that had already been read once.
    body = f"""{banner}
<div id="browse">
<p class="crumb"><a href="../index.html">&larr; all sessions</a></p>
<h1>{html.escape(info.stem)}</h1>
<p class="sub">{len(serves)} serves &middot; {info.angle} view &middot;
{info.width}&times;{info.height} &middot; {info.fps:g} fps</p>

<div class="helprow">
<details class="help" id="tablehelp">
<summary>reading this table</summary>
<div class="helpbody">Cells are shaded by distance from <em>your own</em> median
for that column &mdash; darker means further out. Click any row to open it.
{'Serve type is auto-detected from follow-through direction &mdash; from behind, left/right is the image x-axis. It is judged against <em>this session\'s</em> own centre, not a fixed line, because where the zero sits depends on where the camera stood. A basket that really is all one type will therefore still be split.' if info.angle == 'rear' else 'Serve type is inferred from how far <em>back</em> the serve happens (toss, contact and finish all further back = kick). That is an inference from mechanics, not ground truth &mdash; check a few and correct labels.csv if needed.'} Blank means the classifier declined to call it.</div>
</details>

<details class="help" id="signalhelp">
<summary>how to signal a serve</summary>
<div class="helpbody">
<p>After the serve, once you have recovered, put <em>one</em> hand up and hold
it still:</p>
<ul>
  <li><strong>racket hand</strong> &rarr; the serve went in</li>
  <li><strong>tossing hand</strong> &rarr; fault</li>
  <li><strong>both hands</strong> &rarr; one you would want to reproduce</li>
  <li><strong>nothing</strong> &rarr; not recorded &mdash; silence never means
      "fault", so skipping serves costs nothing</li>
</ul>
<p><strong>When.</strong> Between {gesture.START:.1f}&nbsp;s and
{gesture.END:.1f}&nbsp;s after contact. Before {gesture.START:.1f}&nbsp;s the
racket is often still up from the follow-through and reads as a signal you did
not make. After {gesture.END:.1f}&nbsp;s is where an <em>aborted toss</em>
lives &mdash; ball up, caught, no contact &mdash; which the pipeline never sees
as a serve and cannot tell from a raised arm. Signalling promptly is what keeps
those apart.</p>
<p><strong>How high, how long.</strong> Wrist at least
{gesture.min_raise_for(info.angle):.2f} torso lengths above your shoulder line
&mdash; roughly the top of your head &mdash; held for
{gesture.hold_for(info.angle):.2f}&nbsp;s
({int(round(gesture.hold_for(info.angle) * info.fps))} frames at
{info.fps:g}&nbsp;fps). It is
measured from the shoulders, not the head, so turning to watch the ball does
not change it. The arm does not need to be straight.</p>
<p><strong>Back-to-back serves.</strong> The window also closes
{gesture.NEXT_SERVE_GUARD:.1f}&nbsp;s before your next contact, because the
next toss is an arm over the head and outscores any signal. If you are serving
quickly, signal right after the follow-through or not at all.</p>
<p><strong>When it gets one wrong</strong> &mdash; a hand to your cap reads the
same as a fault &mdash; open the serve and press
<b>1</b>&nbsp;good, <b>2</b>&nbsp;fault, <b>3</b>&nbsp;exceptional,
<b>0</b>&nbsp;no&nbsp;signal, <b>9</b>&nbsp;back&nbsp;to&nbsp;auto, then
<em>download outcomes.csv</em>, drop it into this session's output folder and
run <code>analyse.py</code> again. The serves you corrected stay as you set
them; the others are read from the video again.
</p>
</div>
</details>
</div>

<div class="filters">
  <label>type <select id="ftype"><option value="">all</option></select></label>
  <span id="count"></span>
  <span class="spacer"></span>
  <span id="mycount" class="mine"></span>
  <span id="myocount" class="mine"></span>
  <button id="dl">download labels.csv</button>
  <button id="dlo">download outcomes.csv</button>
  <button id="clr" class="ghost">clear mine</button>
</div>

<table id="t">
<thead><tr>
  <th data-k="n">#</th><th data-k="t">time</th><th data-k="label">type</th>
  <th data-k="trophy_elbow">trophy elbow</th>
  <th data-k="swing">swing s</th>
  <th data-k="drop">drop&deg;</th>
  <th data-k="drop_depth">drop depth</th>
  <th data-k="drop_speed">racket spd</th>
  <th data-k="contact_ext">contact ext&deg;</th>
  <th data-k="contact_h">contact ht</th>
  {contact_col}
  <th data-k="toss">toss m</th>
  <th data-k="ball">ball km/h</th>
  <th data-k="speed">peak spd</th>
  <th data-k="outcome">outcome</th>
</tr></thead>
<tbody></tbody>
</table>
</div>

<div id="detail" class="hidden">
  <div class="dhead">
    <a id="dsession" href="#">{html.escape(info.stem)}</a>
    <span class="dsep">&middot;</span>
    <strong id="dtitle"></strong>
    <span id="dlabel" class="tag"></span>
    <span id="doutcome" class="tag"></span>
    <details class="help" id="keyshelp">
    <summary>keys</summary>
    <div class="helpbody">
      <b>k</b> kick &middot; <b>f</b> flat &middot; <b>s</b> slice &middot;
      <b>x</b> clear &middot; <b>[</b>/<b>]</b> serve &middot; <b>space</b> play
      <br>outcome: <b>1</b> good &middot; <b>2</b> fault &middot;
      <b>3</b> exceptional &middot; <b>0</b> no signal &middot;
      <b>9</b> back to auto
    </div>
    </details>
    <span class="dspacer"></span>
    <a id="dexport" download>export for review</a>
    <button id="dprev" onclick="step(-1)">&larr; prev</button>
    <button id="dnext" onclick="step(1)">next &rarr;</button>
  </div>
  <div id="dstats" class="dstats"></div>
  <div id="statpop" class="statpop hidden">
    <button id="statclose" class="statclose" aria-label="close">&times;</button>
    <h4 id="statpoptitle"></h4>
    <p id="statpopunit" class="statpopunit"></p>
    <p id="statpopwhat"></p>
    <p id="statpopdelta" class="statpopdelta"></p>
    <p id="statpopnote" class="statpopnote"></p>
  </div>
  <div id="dstrip"></div>
  <label class="anno"><input type="checkbox" id="anno" checked>
    show what was measured</label>
  <span class="anno-hint">click any frame to open it full size in a new tab</span>
  <label class="anno">compare against
    <select id="cmp">
      <option value="">nothing</option>
      <option value="mine">my best <span></span>serve</option>
    </select>
    <span class="anno-hint">&mdash; also puts it beside the scrubber above,
      lined up checkpoint to checkpoint</span>
    <span id="cmpnote" class="anno-hint"></span></label>
  <div id="dshots" class="shots"></div>
  <div id="dclip"></div>
</div>

<script>
const SERVES = {json.dumps(serves)};
const COACH = {json.dumps(coaches or {})};
const FPS = {info.fps:.6f};
const VIDEO = {json.dumps(info.stem)};
const LS = "labels:" + VIDEO;
// Manual labels live in localStorage: the report is a static file and cannot
// write labels.csv itself. The download button hands back a CSV to drop into
// the output folder, where pass2 and report both already read it.
let MINE = JSON.parse(localStorage.getItem(LS) || "{{}}");
// Outcomes are corrected the same way and kept apart from serve type, because
// they are a different judgement with a different source of truth: the type is
// inferred from mechanics, the outcome is a signal you made and either it was
// read correctly or it was not. Some are genuinely
// unreadable -- a hand put up to fix a cap is the same landmarks as a fault
// signal -- so the classifier is a first pass and this is the correction.
const LSO = "outcomes:" + VIDEO;
let MYOUT = JSON.parse(localStorage.getItem(LSO) || "{{}}");
let current = null;

function saveMine() {{
  localStorage.setItem(LS, JSON.stringify(MINE));
  const n = Object.values(MINE).filter(Boolean).length;
  document.getElementById("mycount").textContent =
    n ? `${{n}} labelled by you` : "";
}}
function saveOut() {{
  localStorage.setItem(LSO, JSON.stringify(MYOUT));
  const n = SERVES.filter(outcomeByHand).length;
  document.getElementById("myocount").textContent =
    n ? `${{n}} outcome${{n === 1 ? "" : "s"}} corrected` : "";
}}
function labelOf(s) {{ return MINE[s.n] || s.label || ""; }}
// "none" is a real correction, not an absence: it is how you say the detector
// invented a signal. Stored as the string and only mapped to empty on the way
// out, so it survives a reload instead of reverting to the auto label.
function outcomeOf(s) {{
  const mine = MYOUT[s.n];
  if (mine === "none") return "";
  if (mine === "auto") return (s.outcome_read ?? s.outcome) || "";
  return mine || s.outcome || "";
}}
// Corrected in this browser, or in the outcomes.csv this page was built from.
// "auto" undoes the second: there is nothing here to delete, so it is said.
function outcomeByHand(s) {{
  const mine = MYOUT[s.n];
  return mine ? mine !== "auto" : typeof s.outcome_read === "string";
}}
const MED = {json.dumps(medians)};
const STATHELP = {json.dumps(_stat_help(info.angle, suspect))};
const COLS = [
  ["n",null,0],["t",null,1],["label",null,null],
  ["trophy_elbow","trophy_elbow",2],["swing","swing",2],["drop","drop",0],
  ["drop_depth","drop_depth",2],["drop_speed","drop_speed",0],
  ["contact_ext","contact_ext",0],["contact_h","contact_h",2],
  {contact_js}
  ["toss","toss",2],["ball","ball",0],["speed",null,1],
  ["outcome",null,null]
];

// The stat popup. Rebuilt on every serve open, because dstats is replaced
// wholesale by innerHTML and any handler bound to the old nodes goes with it
// -- the quiet failure this project has had before is a handler that exists
// but is attached to an element no longer in the document.
function showStatHelp(k) {{
  const h = STATHELP[k];
  const pop = document.getElementById("statpop");
  if (!h) {{ pop.classList.add("hidden"); return; }}
  document.getElementById("statpoptitle").textContent = h.title;
  document.getElementById("statpopunit").textContent = "measured in " + h.unit;
  document.getElementById("statpopwhat").textContent = h.what;
  const med = MED[k];
  document.getElementById("statpopdelta").textContent =
    med === null || med === undefined
      ? "There is no session median for this metric, so no comparison is shown."
      : "\\u201cvs med\\u201d is this serve minus the median of every serve in "
        + "this session (" + Number(med).toFixed(2) + " " + h.unit + "), not a "
        + "target and not a comparison with any other session."
        + (h.better ? " " + h.better.charAt(0).toUpperCase() + h.better.slice(1)
                      + " is better." : " There is no better direction here.");
  const note = document.getElementById("statpopnote");
  let text = h.note || "";
  if (!h.valid) {{
    text = "This figure is only meaningful from the " + h.onlyat + " camera, "
         + "and this session is not that angle. Treat it as unreliable. "
         + text;
  }}
  note.textContent = text;
  note.style.display = text ? "" : "none";
  pop.classList.remove("hidden");
}}
function wireStatHelp() {{
  document.querySelectorAll("#dstats .stat").forEach(el => {{
    el.onclick = () => showStatHelp(el.dataset.k);
    el.onkeydown = e => {{
      if (e.key === "Enter" || e.key === " ") {{
        e.preventDefault();
        showStatHelp(el.dataset.k);
      }}
    }};
  }});
  const close = document.getElementById("statclose");
  if (close) close.onclick = () =>
    document.getElementById("statpop").classList.add("hidden");
}}

// The same quartile numpy's default gives, so the shading agrees with the
// IQR the session summary quotes. This was Math.floor(n*0.75), a third
// estimator alongside the two in Python -- nearest-rank overstates the spread
// (2.33x at n=4, 1.20x at n=11) and here that reads as a table with less
// colour in it than the data warrants.
function quantile(sorted, p) {{
  const h = (sorted.length - 1) * p;
  const lo = Math.floor(h), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}}

function shade(v, key) {{
  if (v === null || MED[key] === null || MED[key] === undefined) return "";
  const all = SERVES.map(s => s[key]).filter(x => x !== null);
  if (all.length < 4) return "";
  const sorted = [...all].sort((a,b)=>a-b);
  const iqr = Math.max(quantile(sorted,0.75) - quantile(sorted,0.25), 1e-9);
  const d = Math.min(Math.abs(v - MED[key]) / (1.5*iqr), 1);
  return d < 0.15 ? "" : `background:rgba(220,90,70,${{(d*0.42).toFixed(3)}})`;
}}

function render(rows) {{
  const tb = document.querySelector("#t tbody");
  tb.innerHTML = "";
  for (const s of rows) {{
    const tr = document.createElement("tr");
    tr.onclick = () => openDetail(s.n);
    tr.innerHTML = COLS.map(([k, shadeKey, dp]) => {{
      let v = s[k];
      let txt = v === null || v === undefined ? "-"
              : (dp === null ? v : Number(v).toFixed(dp));
      if (k === "t" && v !== null) {{
        const m = Math.floor(v/60), sec = (v%60).toFixed(1);
        txt = `${{m}}:${{sec.padStart(4,"0")}}`;
      }}
      if (k === "outcome") {{
        const oc = outcomeOf(s);
        const mine = outcomeByHand(s);
        return `<td class="oc ${{oc || ""}}${{mine ? " mine" : ""}}">` +
               `${{oc || "-"}}${{mine ? " *" : ""}}</td>`;
      }}
      if (k === "label") {{
        const mine = MINE[s.n];
        txt = mine || s.label || "-";
        return `<td class="${{mine ? "mine" : ""}}">${{txt}}${{mine ? " *" : ""}}</td>`;
      }}
      const st = shadeKey ? shade(v, shadeKey) : "";
      return `<td style="${{st}}">${{txt}}</td>`;
    }}).join("");
    tb.appendChild(tr);
  }}
}}

const types = [...new Set(SERVES.map(s => s.label).filter(Boolean))].sort();
const sel = document.getElementById("ftype");
types.forEach(t => {{
  const o = document.createElement("option"); o.value = t; o.textContent = t;
  sel.appendChild(o);
}});
if (!types.length) sel.parentElement.style.display = "none";
sel.onchange = () => applyView();

let sortKey = "n", sortAsc = true;
function applyView() {{
  let rows = SERVES.filter(s => !sel.value || labelOf(s) === sel.value);
  rows = rows.sort((a,b) => {{
    const x = a[sortKey], y = b[sortKey];
    if (x === null || x === undefined) return 1;
    if (y === null || y === undefined) return -1;
    return (x > y ? 1 : x < y ? -1 : 0) * (sortAsc ? 1 : -1);
  }});
  document.getElementById("count").textContent =
    `${{rows.length}} of ${{SERVES.length}} serves, click one to see its frames`;
  render(rows);
}}
document.querySelectorAll("#t th").forEach(th => {{
  th.onclick = () => {{
    const k = th.dataset.k;
    sortAsc = (k === sortKey) ? !sortAsc : true;
    sortKey = k;
    applyView();
  }};
}});

let stepSize = 1, playTimer = null;
const CPORDER = ["trophy", "racket_drop", "contact", "follow_through"];
const EDGES = {json.dumps(pose.SKELETON_EDGES)};
const SKEL_KEY = "skeleton";
function fmtS(v) {{ return (v >= 0 ? "+" : "") + v.toFixed(2) + "s"; }}

// Draws over the frame rather than into it. The canvas adopts the crop's own
// pixel dimensions, so the landmarks go on unscaled and CSS stretches the
// result with the image however wide the pane happens to be.
function drawSkeleton(canvas, pose, i) {{
  const on = document.getElementById("skel").checked;
  const row = pose && pose.j[i];
  if (!on || !row) {{
    if (canvas.width) canvas.getContext("2d").clearRect(
      0, 0, canvas.width, canvas.height);
    canvas.style.display = "none";
    return;
  }}
  canvas.style.display = "";
  if (canvas.width !== pose.w || canvas.height !== pose.h) {{
    canvas.width = pose.w; canvas.height = pose.h;
  }}
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, canvas.width, canvas.height);
  // Thickness scales with the crop, or the same stroke reads as a hairline on
  // a 1080-wide reference and a slab on a 466-wide serve.
  const u = Math.max(2, Math.round(pose.w / 190));
  g.lineWidth = u;
  g.lineCap = "round";
  g.strokeStyle = "rgb(255,200,90)";
  g.fillStyle = "rgb(255,200,90)";
  for (const [a, b] of EDGES) {{
    const ax = row[2*a], ay = row[2*a+1], bx = row[2*b], by = row[2*b+1];
    if (ax == null || bx == null) continue;
    g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke();
  }}
  for (let k = 0; k < row.length; k += 2) {{
    if (row[k] == null) continue;
    g.beginPath(); g.arc(row[k], row[k+1], u * 1.2, 0, 6.284); g.fill();
  }}
}}

// A reference's display name. The clip's own name carries who it is, which
// matters now that there is more than one source: calling every reference
// "coach" was fine with one and wrong the moment a second was added.
function refLabel(c) {{
  const who = (c.name || "").split("_")[0];
  return who.charAt(0).toUpperCase() + who.slice(1)
         + (c.type ? " (" + c.type + ")" : "");
}}

// What can and cannot be compared against this clip.
//
// A measured retiming is recoverable: divide durations by the factor. An
// UNMEASURED one is not, and that is a clip -- every frame is
// distinct, so duplicate_factor reports 1x, but the footage is plainly slowed
// and nothing here knows by how much. Positions and angles are still exact,
// because they are per-frame geometry and do not care about the clock.
function rateNote(c) {{
  if (c.caveat) return c.caveat;
  if (c.slow_known) {{
    return `retimed ${{c.slow}}x by repeated frames: positions and angles `
      + `compare directly, durations after dividing by ${{c.slow}}, `
      + `peak speed not at all`;
  }}
  return "slow motion of an unmeasured factor: positions and angles compare "
    + "directly, but nothing timed does -- not tempo, not durations, not the "
    + "playback rate below";
}}

// What the scrubber's right-hand pane is showing, or null. Same choice as the
// checkpoint stills below, so one control drives both.
function cmpTarget(s) {{
  const mode = document.getElementById("cmp").value;
  if (mode === "mine" && s.ref) {{
    const m = SERVES.find(x => x.n === s.ref);
    // Rate 1 against your own serves: same camera, same frame rate, so any
    // difference in tempo is real and worth seeing rather than warping away.
    // The landmarks hang off the serve, not off its strip -- only coach refs
    // carry pose inside `strip`. Passing m.strip straight through left
    // CT.strip.pose undefined, so the skeleton toggle silently did nothing on
    // the right-hand pane whenever you compared against your own serve.
    if (m && m.strip) return {{
      strip: {{first: m.strip.first, paths: m.strip.paths, pose: m.pose}},
      cps: m.checkpoints, realFps: FPS, fixedRate: 1,
      cap: `your best ${{s.ref_group && s.ref_group !== "session"
                        ? s.ref_group + " " : ""}}serve #${{m.n}}`}};
  }}
  if (mode.startsWith("ref:")) {{
    const c = COACH[mode.slice(4)];
    if (c && c.strip) return {{
      strip: c.strip, cps: c.checkpoints, realFps: c.real_fps, slow: c.slow,
      slowKnown: c.slow_known, cap: refLabel(c)}};
  }}
  return null;
}}

const SPAN_PAIRS = [["trophy", "contact"], ["racket_drop", "contact"],
                    ["trophy", "follow_through"], ["contact", "follow_through"]];
const SPAN_CACHE = {{}};
function medianSpan(p, q) {{
  const k = p + ">" + q;
  if (SPAN_CACHE[k] === undefined) {{
    const v = SERVES.map(s => (s.checkpoints[p] != null && s.checkpoints[q] != null)
                              ? s.checkpoints[q] - s.checkpoints[p] : null)
                    .filter(x => x != null).sort((a, b) => a - b);
    SPAN_CACHE[k] = v.length ? v[Math.floor(v.length / 2)] : null;
  }}
  return SPAN_CACHE[k];
}}

// Comparison frames per player frame, matched on phase rather than on elapsed
// time: two serves of the same technique take different lengths of time, and
// the point of the side-by-side is to see the same moment of the motion in
// both. So the rate comes from the gap between two checkpoints they share.
//
// The player's side of that gap is the session median, not this serve's own.
// Per serve it swings widely against the same fixed coach clip,
// which is trophy-detection noise rather than real tempo, and it threw the
// mapping far enough to be useless. The rate box overrides it when a serve
// genuinely is slower.
function autoRate(b) {{
  for (const [p, q] of SPAN_PAIRS) {{
    const da = medianSpan(p, q);
    if (da != null && Math.abs(da) >= 3 && b[p] != null && b[q] != null) {{
      const db = b[q] - b[p];
      if (Math.abs(db) >= 3) return db / da;
    }}
  }}
  return 1;
}}

function shotSrc(s, name, anno) {{
  // Null when this serve has no such checkpoint. The grid iterates over the
  // checkpoints of the serve being viewed and asks the REFERENCE serve for
  // the same ones, and the two sets need not match: a serve can
  // have a trophy when its own best serve has none. Indexing straight
  // into s.frames[name] threw there and took the entire checkpoint grid down
  // with it -- no stills at all, for a mismatch on one of four. The caller
  // already draws a single pane when the reference has nothing to show.
  const a = s.annotated && s.annotated[name];
  if (anno && a) return a;
  const f = s.frames && s.frames[name];
  return (f && f.length) ? f[Math.floor(f.length/2)] : null;
}}
function drawShots(s) {{
  const anno = document.getElementById("anno").checked;
  const mode = document.getElementById("cmp").value;
  const mine = s.ref ? SERVES.find(x => x.n === s.ref) : null;
  const note = document.getElementById("cmpnote");

  // Only offer what exists for this serve.
  const sel = document.getElementById("cmp");
  sel.querySelector('option[value="mine"]').disabled = !mine;
  if (mode === "mine" && !mine) sel.value = "";
  if (mode.startsWith("ref:") && !COACH[mode.slice(4)]) sel.value = "";

  let refFrames = null, caption = "";
  if (sel.value === "mine" && mine) {{
    refFrames = name => shotSrc(mine, name, anno);
    caption = `your best ${{s.ref_group && s.ref_group !== "session"
                            ? s.ref_group + " " : ""}}serve #${{mine.n}}`;
    note.textContent = "";
  }} else if (sel.value.startsWith("ref:") && COACH[sel.value.slice(4)]) {{
    const c = COACH[sel.value.slice(4)];
    refFrames = name => c.frames[name]
      ? (anno ? c.frames[name].annotated : c.frames[name].plain) : null;
    caption = refLabel(c);
    note.textContent = rateNote(c);
  }} else {{
    note.textContent = "";
  }}

  document.getElementById("dshots").innerHTML =
    Object.entries(s.frames).map(([name, paths]) => {{
      const src = shotSrc(s, name, anno);
      const cell = `<a href="${{src}}" target="_blank" rel="noopener"
        title="open full size"><img src="${{src}}"></a>`;
      const rsrc = refFrames ? refFrames(name) : null;
      if (!rsrc) {{
        return `<figure>${{cell}}
          <figcaption>${{name}} &middot; f${{s.checkpoints[name]}}</figcaption></figure>`;
      }}
      return `<figure class="pair">
        <div class="pairimgs">${{cell}}
          <a href="${{rsrc}}" target="_blank" rel="noopener"
             title="open full size"><img src="${{rsrc}}" class="refimg"></a></div>
        <figcaption>${{name}} &middot; you (left) vs ${{caption}} (right)
        </figcaption></figure>`;
    }}).join("");
}}
function setLabel(v) {{
  if (current === null) return;
  if (v) MINE[current] = v; else delete MINE[current];
  saveMine();
  applyView();
  showLabel();
}}
function setOutcome(v) {{
  if (current === null) return;
  const s = SERVES.find(x => x.n === current);
  if (!v && s && typeof s.outcome_read === "string") v = "auto";
  if (v) MYOUT[current] = v; else delete MYOUT[current];
  saveOut();
  applyView();
  showLabel();
}}
function showLabel() {{
  const s = SERVES.find(x => x.n === current);
  if (!s) return;
  const mine = MINE[s.n];
  const el = document.getElementById("dlabel");
  el.textContent = mine ? mine + " (yours)" : (s.label ? s.label + " (auto)" : "unlabelled");
  el.className = "tag" + (mine ? " mine" : "");
  const oel = document.getElementById("doutcome");
  if (oel) {{
    const mo = outcomeByHand(s), oc = outcomeOf(s);
    oel.textContent = mo ? (oc || "none") + " (yours)"
                         : (oc ? oc + " (auto)" : "no signal read");
    oel.className = "tag oc " + (oc || "") + (mo ? " mine" : "");
  }}
}}
function step(dir) {{
  const rows = [...document.querySelectorAll("#t tbody tr")];
  const ns = rows.map(r => +r.children[0].textContent);
  const i = ns.indexOf(current);
  const j = Math.max(0, Math.min(ns.length - 1, (i < 0 ? 0 : i + dir)));
  if (ns[j] !== undefined) openDetail(ns[j]);
}}
function openDetail(n, push) {{
  if (window.stopPlay) stopPlay();
  const s = SERVES.find(x => x.n === n);
  if (!s) return;
  current = n;
  // The serve number lives in the URL so a serve can be linked to, opened in
  // its own tab, and reached with the browser's own back button. Guarded
  // because openDetail is also what a hashchange calls, and writing the hash
  // again there would loop.
  if (push !== false && location.hash !== "#serve" + n) location.hash = "serve" + n;
  document.getElementById("browse").classList.add("hidden");
  document.getElementById("detail").classList.remove("hidden");
  document.getElementById("dtitle").textContent =
    `serve #${{s.n}} at ${{s.t.toFixed(2)}}s`;
  showLabel();
  const ex = document.getElementById("dexport");
  if (s.export) {{ ex.href = s.export; ex.style.display = ""; }}
  else {{ ex.removeAttribute("href"); ex.style.display = "none"; }}

  document.getElementById("dstats").innerHTML = COLS
    .filter(([k,sk]) => sk).map(([k]) => {{
      const v = s[k], m = MED[k];
      if (v === null) return "";
      const d = m === null ? "" :
        ` <span class="delta">(${{(v-m>=0?"+":"")}}${{(v-m).toFixed(2)}} vs med)</span>`;
      const h = STATHELP[k];
      const warn = (h && !h.valid) ? ' <span class="statwarn">!</span>' : "";
      return `<div class="stat" data-k="${{k}}" role="button" tabindex="0"
                   title="what is this?">
              <span class="lbl">${{k.replace(/_/g," ")}}</span>
              <span class="val">${{Number(v).toFixed(2)}}</span>${{d}}${{warn}}</div>`;
    }}).join("");

  wireStatHelp();

  const strip = document.getElementById("dstrip");
  if (s.strip) {{
    const cps = Object.entries(s.checkpoints)
      .map(([k,f]) => `<a href="#" data-f="${{f}}" class="cp">${{k}}</a>`).join(" ");
    strip.innerHTML = `
      <div class="scrub">
        <div class="panes">
          <figure><div class="frame"><a id="simlink"
             href="${{s.strip.paths[0]}}" target="_blank"
             rel="noopener" title="open this frame full size"><img id="sim"
             src="${{s.strip.paths[0]}}"></a><canvas id="scan"></canvas></div>
            <figcaption id="scap">you</figcaption></figure>
          <figure id="cpane" class="hidden"><div class="frame"><a id="cimlink"
             href="#" target="_blank" rel="noopener"
             title="open this frame full size"><img id="cim"></a><canvas
             id="ccan"></canvas></div>
            <figcaption id="ccap"></figcaption></figure>
        </div>
        <input id="ssl" type="range" min="0" max="${{s.strip.paths.length-1}}" value="0">
        <div class="fno">
          <button id="splay">&#9654; play</button>
          <label>speed <select id="sspd">
            <option value="2">2 fps</option>
            <option value="5" selected>5 fps</option>
            <option value="10">10 fps</option>
            <option value="15">15 fps</option>
            <option value="30">30 fps (real time)</option>
          </select></label>
          <label><input type="checkbox" id="skel"> skeleton</label>
          <span id="sfn"></span> <span class="cps">${{cps}}</span>
          <span class="hint">space play &middot; &larr;/&rarr; step &middot;
            +/&minus; size <b id="sstep">1</b> &middot; [ ] serve &middot;
            <b>o</b> skeleton</span>
        </div>
        <div class="fno sync hidden" id="syncbar">
          <label>line up at <select id="sanchor"></select></label>
          <!-- max 12, not 3: a slow-motion reference needs a rate well above
               1, and a heavily slowed clip needs more. At max=3 the stepper and
               any validation clamped it. -->
          <label>rate <input id="srate" type="number" step="0.05" min="0.2"
                 max="12"></label>
          <label>nudge <input id="soff" type="number" step="1"></label>
          <button id="sauto">reset</button>
          <span class="hint">, / . nudge</span>
          <span id="srt" class="hint rt"></span>
          <span id="ssecs"></span>
        </div>
      </div>`;
    const im = document.getElementById("sim"), sl = document.getElementById("ssl");
    const cim = document.getElementById("cim");

    // Warp state: comparison frame = CA + RATE * (playerFrame - PA) + OFF.
    let CT = null, PA = 0, CA = 0, RATE = 1, OFF = 0;

    const upd = () => {{
      const i = +sl.value;
      im.src = s.strip.paths[i];
      document.getElementById("simlink").href = s.strip.paths[i];
      const pf = s.strip.first + i;
      document.getElementById("sfn").textContent = "frame " + pf;
      drawSkeleton(document.getElementById("scan"), s.pose, i);
      if (!CT) return;
      const cf = Math.round(CA + RATE * (pf - PA)) + OFF;
      const ci = Math.max(0, Math.min(CT.strip.paths.length - 1,
                                      cf - CT.strip.first));
      cim.src = CT.strip.paths[ci];
      document.getElementById("cimlink").href = CT.strip.paths[ci];
      drawSkeleton(document.getElementById("ccan"), CT.strip.pose, ci);
      // Seconds each side of its own contact, in real time. This is the only
      // honest way to put the two clocks side by side: the reference may be
      // retimed, so its frames are not the player's frames.
      const pc = s.checkpoints.contact, cc = CT.cps.contact;
      let txt = "";
      if (pc != null && cc != null) {{
        const pt = (pf - pc) / FPS;
        const ct = (CT.strip.first + ci - cc) / CT.realFps;
        txt = `${{fmtS(pt)}} vs ${{fmtS(ct)}} from contact`;
      }}
      document.getElementById("ssecs").textContent = txt;
    }};

    function autoSync() {{
      const a = document.getElementById("sanchor").value;
      PA = s.checkpoints[a]; CA = CT.cps[a];
      RATE = CT.fixedRate !== undefined ? CT.fixedRate : autoRate(CT.cps);
      OFF = 0;
      document.getElementById("srate").value = RATE.toFixed(2);
      showRealTime();
      document.getElementById("soff").value = 0;
      upd();
    }}

    // How fast each pane is actually moving, as a fraction of real time.
    //
    // The player: "It'd be helpful to be able to display the rate of play for the
    // reference compared to real time, to get a feel for what the real speed
    // of that serve is." The panes are phase-matched, not time-matched, so
    // the reference's own tempo is otherwise invisible -- it looks like it is
    // playing at whatever speed yours is.
    //
    // Your pane steps one frame of your footage per tick, so it runs at
    // spd/FPS of real time. The reference steps RATE frames of ITS footage
    // per tick, and its frames stand for 1/realFps of real time each.
    window.showRealTime = () => {{
      const el = document.getElementById("srt");
      if (!el) return;
      const spdEl = document.getElementById("sspd");
      if (!CT || !spdEl) {{ el.textContent = ""; return; }}
      const spd = +spdEl.value;
      const you = spd / FPS;
      const ref = CT.realFps ? (RATE * spd) / CT.realFps : null;
      let t = `playing at ${{you.toFixed(2)}}x real time; ` +
              (ref ? `${{CT.cap}} at ${{ref.toFixed(2)}}x` : "");
      // A slowdown this pipeline never measured makes the reference's figure
      // an estimate, and it must not be printed as though it were not. The
      // clip's caveat says why; this just marks the number.
      if (ref && CT.slowKnown === false) t += " (estimated)";
      el.textContent = t;
    }};

    // Rebuilt whenever the comparison target changes, hence on window.
    window.syncSetup = () => {{
      CT = cmpTarget(s);
      const bar = document.getElementById("syncbar");
      const pane = document.getElementById("cpane");
      if (!CT) {{
        bar.classList.add("hidden"); pane.classList.add("hidden");
        document.getElementById("scap").textContent = "you";
        showRealTime(); upd(); return;
      }}
      bar.classList.remove("hidden"); pane.classList.remove("hidden");
      document.getElementById("scap").textContent = "you";
      document.getElementById("ccap").textContent = CT.cap +
        (CT.slow && CT.slow !== 1 ? ` (${{CT.slow}}x slow)` : "");
      const anchors = CPORDER.filter(
        k => s.checkpoints[k] != null && CT.cps[k] != null);
      const asel = document.getElementById("sanchor");
      asel.innerHTML = anchors.map(
        k => `<option value="${{k}}">${{k.replace(/_/g, " ")}}</option>`).join("");
      // Contact by default. It is the checkpoint measured most accurately in
      // both views, whereas trophy and racket drop are weak from behind --
      // the fold happens along the camera's axis and barely shows.
      asel.value = anchors.indexOf("contact") >= 0 ? "contact" : anchors[0];
      CT.strip.paths.forEach(p => {{ const i = new Image(); i.src = p; }});
      autoSync();
    }};

    document.getElementById("sanchor").onchange = () => {{
      PA = s.checkpoints[document.getElementById("sanchor").value];
      CA = CT.cps[document.getElementById("sanchor").value];
      OFF = 0; document.getElementById("soff").value = 0; upd();
    }};
    document.getElementById("srate").oninput = e => {{
      const v = parseFloat(e.target.value);
      if (isFinite(v) && v > 0) {{ RATE = v; showRealTime(); upd(); }}
    }};
    document.getElementById("soff").oninput = e => {{
      const v = parseInt(e.target.value, 10);
      OFF = isFinite(v) ? v : 0; upd();
    }};
    document.getElementById("sauto").onclick = () => autoSync();
    window.nudge = d => {{
      if (!CT) return;
      OFF += d; document.getElementById("soff").value = OFF; upd();
    }};

    sl.oninput = () => {{ stopPlay(); upd(); }};

    // Persisted, because openDetail rebuilds this control for every serve and
    // an unremembered checkbox would switch itself off each time you moved on.
    const skel = document.getElementById("skel");
    skel.checked = localStorage.getItem(SKEL_KEY) === "1";
    skel.onchange = () => {{
      localStorage.setItem(SKEL_KEY, skel.checked ? "1" : "0");
      upd();
    }};
    window.toggleSkeleton = () => {{
      skel.checked = !skel.checked;
      skel.onchange();
    }};

    window.syncSetup();

    // Preload, or playback stutters on first pass while each frame fetches.
    s.strip.paths.forEach(p => {{ const i = new Image(); i.src = p; }});

    const playBtn = document.getElementById("splay");
    const spd = document.getElementById("sspd");
    playBtn.onclick = () => togglePlay();
    spd.onchange = () => {{
      if (playTimer) {{ stopPlay(); startPlay(); }}
      showRealTime();
    }};

    window.startPlay = () => {{
      const fps = +spd.value;
      playTimer = setInterval(() => {{
        let v = +sl.value + 1;
        if (v > +sl.max) v = 0;          // loop
        sl.value = v; upd();
      }}, 1000 / fps);
      playBtn.innerHTML = "&#10073;&#10073; pause";
    }};
    window.stopPlay = () => {{
      if (playTimer) clearInterval(playTimer);
      playTimer = null;
      if (playBtn) playBtn.innerHTML = "&#9654; play";
    }};
    window.togglePlay = () => playTimer ? stopPlay() : startPlay();

    // Jump straight to a checkpoint rather than hunting for it.
    strip.querySelectorAll("a.cp").forEach(a => {{
      a.onclick = e => {{
        e.preventDefault();
        stopPlay();
        sl.value = Math.max(0, Math.min(+sl.max, +a.dataset.f - s.strip.first));
        upd();
      }};
    }});

    // One handler, checked in order. An earlier version guarded on
    // left/right before reaching the other branches, which made them dead
    // code -- the keys simply did nothing with no error to notice.
    document.onkeydown = e => {{
      // Typing a rate or a nudge into a field must not also fire the
      // single-key shortcuts; "." would jump the comparison while you type.
      if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
      const k = e.key;
      const lower = k.toLowerCase();

      if (k === " " || k === "Spacebar") {{ e.preventDefault(); togglePlay(); return; }}

      const lab = {{k: "kick", f: "flat", s: "slice"}}[lower];
      if (lab) {{ e.preventDefault(); setLabel(lab); step(1); return; }}
      if (lower === "x") {{ e.preventDefault(); setLabel(null); return; }}

      // Digits for outcomes: every mnemonic letter (g, f, e, n) already means
      // something here, and correcting an outcome is a different action from
      // typing a serve type, so it gets its own row of keys. 0 records "the
      // detector was wrong, there was no signal"; 9 drops the correction and
      // goes back to whatever was detected.
      const oc = {{"1": "good", "2": "fault", "3": "exceptional",
                   "0": "none"}}[k];
      if (oc) {{ e.preventDefault(); setOutcome(oc); return; }}
      if (k === "9") {{ e.preventDefault(); setOutcome(null); return; }}

      // Several bindings for serve navigation: bracket keys are unambiguous,
      // n/b are mnemonic, arrows are the obvious guess.
      if (k === "]" || lower === "n" || k === "ArrowDown" || k === "PageDown") {{
        e.preventDefault(); stopPlay(); step(1); return;
      }}
      if (k === "[" || lower === "b" || k === "ArrowUp" || k === "PageUp") {{
        e.preventDefault(); stopPlay(); step(-1); return;
      }}

      if (lower === "o") {{
        e.preventDefault();
        if (window.toggleSkeleton) toggleSkeleton();
        return;
      }}

      if (k === "," || k === ".") {{
        e.preventDefault();
        if (window.nudge) nudge(k === "," ? -1 : 1);
        return;
      }}

      if (["+", "=", "-", "_"].includes(k)) {{
        e.preventDefault();
        const steps = [1, 2, 3, 5, 10];
        let i = steps.indexOf(stepSize);
        if (i < 0) i = 0;
        i = Math.max(0, Math.min(steps.length - 1,
                                 i + (k === "+" || k === "=" ? 1 : -1)));
        stepSize = steps[i];
        document.getElementById("sstep").textContent = stepSize;
        return;
      }}

      if (k === "ArrowLeft" || k === "ArrowRight") {{
        e.preventDefault(); stopPlay();
        const d = (k === "ArrowLeft" ? -1 : 1) * stepSize;
        sl.value = Math.max(0, Math.min(+sl.max, +sl.value + d));
        upd();
      }}
    }};
  }} else {{
    window.syncSetup = null;
    strip.innerHTML = `<p class="note">Run with <code>--frames</code> for
      frame-by-frame scrubbing.</p>`;
  }}

  drawShots(s);

  document.getElementById("dclip").innerHTML = s.slowmo
    ? `<video src="${{s.slowmo}}" controls loop></video>`
    : `<p class="note">No slow-motion clip. Generate with
       <code>slowmo.py --serves ${{s.n}} --crop</code></p>`;
  // The table is hidden, so the detail is the page: go to the top of it
  // rather than to an offset measured against content that is no longer there.
  window.scrollTo({{top: 0}});
}}
function closeDetail() {{
  if (window.stopPlay) stopPlay();
  document.getElementById("detail").classList.add("hidden");
  document.getElementById("browse").classList.remove("hidden");
  document.onkeydown = null;
  current = null;
  if (location.hash) location.hash = "";
}}
// Deep link in, and keep the back button working. A hash of #serve24 opens
// serve 24 directly; anything else falls back to the table.
function fromHash() {{
  const m = /^#serve([0-9]+)$/.exec(location.hash || "");
  if (m) {{
    const n = +m[1];
    if (n !== current) openDetail(n, false);
  }} else if (current !== null) {{
    closeDetail();
  }}
}}
window.addEventListener("hashchange", fromHash);
// The session name in the detail header is the way back to the table -- the
// separate "back to all serves" button it replaces sat at the end of a row
// that already wrapped. preventDefault, then close by hand: relying on the
// href alone would only work while the hash happens to be #serveN, and it is
// not when the page was opened straight into a serve.
document.getElementById("dsession").onclick = (e) => {{
  e.preventDefault();
  closeDetail();
}};
document.getElementById("anno").onchange = () => {{
  const s = SERVES.find(x => x.n === current);
  if (s) drawShots(s);
}};
document.getElementById("cmp").onchange = () => {{
  const s = SERVES.find(x => x.n === current);
  if (s) drawShots(s);
  if (window.syncSetup) window.syncSetup();
}};
document.getElementById("dl").onclick = () => {{
  // `source` marks which rows you decided, so report.py can keep those and
  // re-derive the rest. Without it the whole file reads as hand-set and the
  // classifier can never improve on a session you have opened once.
  const rows = [["serve","label","source"]].concat(
    SERVES.map(s => [s.n, labelOf(s), MINE[s.n] ? "manual" : "auto"]));
  const csv = rows.map(r => r.join(",")).join(String.fromCharCode(10)) +
              String.fromCharCode(10);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{type:"text/csv"}}));
  a.download = "labels.csv";
  a.click();
}};
document.getElementById("dlo").onclick = () => {{
  // `source` as in labels.csv: outcomes.py keeps the rows marked manual and
  // reads the others from the video again. `read` lets report.py, run on this
  // file as it is, still offer the way back.
  const rows = [["serve","outcome","source","read"]].concat(
    SERVES.map(s => outcomeByHand(s)
      ? [s.n, outcomeOf(s), "manual", s.outcome_read ?? s.outcome]
      : [s.n, outcomeOf(s), "auto", outcomeOf(s)]));
  const csv = rows.map(r => r.join(",")).join(String.fromCharCode(10)) +
              String.fromCharCode(10);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {{type:"text/csv"}}));
  a.download = "outcomes.csv";
  a.click();
}};
document.getElementById("clr").onclick = () => {{
  if (!confirm("Discard your manual labels and outcome corrections?")) return;
  MINE = {{}}; MYOUT = {{}}; saveMine(); saveOut(); applyView();
  if (current !== null) showLabel();
}};
// One option per reference clip. Built here rather than written into the
// markup so a new reference appears without touching the HTML.
{{
  const sel = document.getElementById("cmp");
  for (const [name, c] of Object.entries(COACH)) {{
    const o = document.createElement("option");
    o.value = "ref:" + name;
    o.textContent = refLabel(c);
    sel.appendChild(o);
  }}
}}
saveMine();
saveOut();
applyView();
// Last, so the table exists: step() walks the rendered rows, and a deep link
// straight to #serve24 has to be able to page forward from it.
fromHash();
</script>"""

    css = """
:root { color-scheme: light dark; }
body { font: 14px/1.5 system-ui, sans-serif; margin: 0 auto; padding: 24px;
       max-width: 1180px; }
h1 { margin: 0 0 4px; font-size: 20px; }
/* Up to output/index.html, which analyse.py rebuilds on every run, so the
   link is there whenever a report is. It rides inside #browse with the
   heading: the detail view has its own crumb back to the session and the
   point of that header is that it is one line. */
.crumb { margin: 0 0 6px; font-size: 12px; }
.crumb a { color: inherit; opacity: .65; }
.crumb a:hover { opacity: 1; }
.sub { margin: 0 0 16px; opacity: .65; }
.filters { display: flex; gap: 16px; align-items: center; margin: 0 0 12px;
            font-size: 13px; }
.filters select, .filters button { font: inherit; padding: 2px 8px; }
.filters .spacer { flex: 1; }
.filters .ghost { opacity: .6; }
td.mine, .mine { color: #d9822b; font-weight: 600; }
.tag { font-size: 12px; padding: 2px 8px; border: 1px solid #8886;
       border-radius: 10px; opacity: .8; }
.tag.mine { border-color: #d9822b; opacity: 1; }
#count { opacity: .65; }
/* Help is a chip until it is asked for. All of this text was worth writing
   and none of it is worth re-reading on every visit, so collapsed it costs
   one line shared between all of them, and open it takes the full row rather
   than squeezing whatever it sits beside. */
.helprow { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 12px;
           align-items: center; }
details.help > summary { cursor: pointer; list-style: none; display: inline-block;
    font-size: 12px; padding: 2px 10px; border: 1px solid #8886;
    border-radius: 10px; opacity: .7; user-select: none; }
details.help > summary::-webkit-details-marker { display: none; }
details.help > summary::before { content: "? "; font-weight: 700; }
details.help > summary:hover { opacity: 1; }
details.help[open] { flex: 1 0 100%; }
details.help[open] > summary { margin-bottom: 6px; opacity: 1; }
.helpbody { padding: 8px 12px; border-left: 3px solid #888; opacity: .8;
            font-size: 13px; }
.helpbody b { font-weight: 700; opacity: .9; }
.setaside { margin: 0 0 18px; padding: 10px 14px; font-size: 13px;
            border-left: 4px solid #d9534f; background: #d9534f18; }
.setaside p { margin: 6px 0 0; }
.setaside strong { color: #d9534f; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 5px 9px; text-align: right; border-bottom: 1px solid #8883; }
th { cursor: pointer; user-select: none; text-align: right; font-weight: 600;
     position: sticky; top: 0; backdrop-filter: blur(6px); }
th:hover { text-decoration: underline; }
th:nth-child(-n+3), td:nth-child(-n+3) { text-align: left; }
tbody tr { cursor: pointer; }
tbody tr:hover td { background: #8882 !important; }
.hidden { display: none; }
/* The detail replaces the table rather than appending below it, so it is the
   page now: no top margin pushing it down, and the header wraps instead of
   squeezing the buttons once prev/next joined it. */
#detail { margin-top: 8px; border: 1px solid #8886; border-radius: 8px;
          padding: 16px; }
.dhead { display: flex; align-items: center;
         gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
.dhead #dprev, .dhead #dnext { font: inherit; }
/* The crumb back to the session, and the only thing left of the h1 that used
   to sit above every detail view. */
#dsession { color: inherit; opacity: .7; }
#dsession:hover { opacity: 1; }
.dsep { opacity: .4; }
/* Pushes the actions right, the job justify-content: space-between used to do
   before the header grew a help chip in the middle of it. An element rather
   than margin-left:auto on #dexport, which is display:none on any serve with
   no export clip and would take the spacing with it. */
.dspacer { flex: 1; }
.dstats { display: flex; flex-wrap: wrap; gap: 8px 22px; margin-bottom: 14px;
          font-size: 13px; }
.dstats .lbl { opacity: .65; }
.dstats .val { font-weight: 600; }
.delta { opacity: .6; }
/* Each stat opens its own explanation. The dotted underline is the only hint
   that it is clickable, so it stays on the label rather than the number. */
.dstats .stat { cursor: pointer; border-radius: 4px; padding: 1px 3px; }
.dstats .stat:hover, .dstats .stat:focus { background: #8882; outline: none; }
.dstats .stat:hover .lbl { opacity: .95; }
.dstats .stat .lbl { text-decoration: underline dotted #8887; }
.statwarn { color: #d9822b; font-weight: 700; }
.statpop { position: relative; border: 1px solid #8884; border-radius: 8px;
           background: #8881; padding: 12px 34px 12px 14px; margin: 0 0 14px;
           font-size: 13px; line-height: 1.5; max-width: 62ch; }
.statpop.hidden { display: none; }
.statpop h4 { margin: 0 0 2px; font-size: 14px; }
.statpop p { margin: 6px 0 0; }
.statpopunit { opacity: .6; margin-top: 0 !important; }
.statpopdelta { opacity: .8; }
.statpopnote { border-left: 2px solid #d9822b; padding-left: 9px; opacity: .9; }
.statclose { position: absolute; top: 6px; right: 8px; background: none;
             border: 0; color: inherit; font-size: 18px; line-height: 1;
             opacity: .55; cursor: pointer; }
.statclose:hover { opacity: 1; }
.scrub img { max-width: 100%; border-radius: 6px; display: block; }
.scrub input[type=range] { width: 100%; margin: 8px 0 2px; }
/* Bottom-aligned, not top-aligned. The two clips rarely share an aspect
   ratio -- the coach footage is a different phone in a different orientation
   -- so at equal pane widths one image is simply taller. Aligned at the top,
   the players' feet sit at different heights and the eye has to correct for
   it on every frame; aligned at the bottom they stand on the same line, which
   is what the comparison is actually about.
   stretch + margin-top:auto rather than align-items:flex-end, so it is the
   IMAGES that line up and not the figures: a caption that wraps to two lines
   would otherwise push its own frame up and undo the whole thing. */
.panes { display: flex; gap: 10px; align-items: stretch; }
.panes figure { margin: 0; flex: 1 1 0; min-width: 0;
                display: flex; flex-direction: column; }
.panes figure .frame { margin-top: auto; }
.frame { position: relative; line-height: 0; }
/* The canvas is sized off .frame, so the image must fill .frame exactly or
   the skeleton lands somewhere else entirely. .frame is a block and takes the
   whole pane; a crop narrower than the pane -- 466 px against a 1158 px pane
   with the comparison hidden -- left the image at its natural width while the
   canvas stretched 2.5x, throwing the skeleton clear of the photo. Forcing
   width here also makes both panes render at the same width, which is what a
   side-by-side wanted anyway. */
.frame img { width: 100%; height: auto; }
.frame canvas { position: absolute; left: 0; top: 0; width: 100%;
                height: 100%; pointer-events: none; }
/* Reserve the same caption box on both sides. Without it a caption that wraps
   makes its own image sit higher, which is exactly the misalignment the
   bottom-align above exists to remove. */
.panes figcaption { font-size: 12px; opacity: .7; margin-top: 4px;
                    min-height: 2.4em; }
.sync { margin-top: 6px; padding-top: 6px; border-top: 1px dashed #8884; }
.sync input { width: 68px; font: inherit; padding: 2px 4px; }
/* The real-time readout. Set apart from the other hints because it is a
   measurement, not an instruction. */
.rt { margin-left: auto; opacity: .95; font-variant-numeric: tabular-nums; }
.sync label { opacity: .8; }
#ssecs { opacity: .7; font-variant-numeric: tabular-nums; }
.fno { font-size: 12px; opacity: .85; display: flex; gap: 12px;
       flex-wrap: wrap; align-items: center; }
.fno button, .fno select { font: inherit; padding: 2px 8px; }
.fno button { min-width: 78px; }
.cps { opacity: .85; }
.cp { color: inherit; text-decoration: underline dotted; cursor: pointer;
      margin-right: 6px; }
.cp:hover { text-decoration: underline; }
.hint { margin-left: auto; opacity: .55; }
.shots { display: flex; gap: 10px; flex-wrap: wrap; margin: 16px 0; }
.shots figure { margin: 0; }
.anno { display: block; font-size: 12px; opacity: .75; margin-top: 14px; }
.anno input { vertical-align: -1px; margin-right: 4px; }
.anno-hint { font-size: 12px; opacity: .55; }
.shots img { height: 300px; border-radius: 6px; display: block;
             transition: transform .08s; }
.shots a { display: block; }
.shots a:hover img { transform: scale(1.02); outline: 2px solid #8886; }
.scrub a { display: block; }
.shots figcaption { font-size: 11px; opacity: .7; margin-top: 3px; }
video { max-width: 100%; border-radius: 6px; }
.note { font-size: 13px; opacity: .7; }
code { background: #8882; padding: 1px 5px; border-radius: 3px; }
@media (max-width: 700px) { .shots img { height: 180px; } }
"""

    doc = (f"<!doctype html><html><head><meta charset='utf-8'>"
           f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{html.escape(info.stem)}</title><style>{css}</style></head>"
           f"<body>{body}</body></html>")

    dest = out_dir / "report.html"
    dest.write_text(doc)
    _check_js(doc)
    return dest


def _check_js(doc: str) -> None:
    """Syntax-check the emitted JavaScript if node is available.

    Worth the check because the failure mode is silent and total: the whole
    script sits in one block, so a single syntax error renders a blank page
    with no clue why. The trap here is that this JS is built inside a Python
    f-string, where an escape like backslash-n is consumed by Python before
    the browser ever sees it.
    """
    node = shutil.which("node")
    if not node:
        return
    js = doc.split("<script>")[1].split("</script>")[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
        fh.write(js)
        tmp = fh.name
    try:
        r = subprocess.run([node, "--check", tmp], capture_output=True, text=True)
        if r.returncode != 0:
            err = r.stderr.strip().splitlines()
            print("  ! emitted JavaScript does not parse — the page will be "
                  "blank:", file=sys.stderr)
            for line in err[:6]:
                print("    " + line, file=sys.stderr)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", action="store_true",
                    help="extract a dense frame strip per serve for scrubbing")
    ap.add_argument("--overlay", action="store_true",
                    help="draw the skeleton on strip frames")
    ap.add_argument("--width", type=int, default=380,
                    help="strip frame width in px (only with --overlay)")
    ap.add_argument("--lead", type=float, default=1.5,
                    help="seconds before contact the strip starts; needs to "
                         "cover the ball leaving the hand")
    # Long enough to hold the finish of the swing.
    ap.add_argument("--trail", type=float, default=0.6,
                    help="seconds after the last checkpoint the strip ends")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-extract strips and annotations even if present")
    ap.add_argument("--no-annotate", action="store_true",
                    help="skip drawing measured geometry on checkpoint stills")
    ap.add_argument("--no-export", action="store_true",
                    help="skip pre-building the per-serve export zips")
    ap.add_argument("--left-handed", action="store_true")
    # Five scripts took this and the one that writes the front page did not,
    # so a serve everything else excluded still appeared in the report and in
    # the summary the index reads. It is unioned with the session's own
    # reject.txt -- see tennis/session.rejected.
    ap.add_argument("--reject", default="",
                    help="serve numbers to leave out, e.g. 36,50")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    args_rebuild["v"] = args.rebuild
    dest = build(info, args)
    size = sum(f.stat().st_size for f in dest.parent.rglob("*")
               if f.is_file()) / 1e6
    print(f"  {dest}")
    print(f"  output dir is {size:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
