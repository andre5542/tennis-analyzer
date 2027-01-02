#!/usr/bin/env python
"""Pass 2: pose, checkpoints and stills for each serve.

The landmark cache is the point: pose is the only slow step, so once it has
run you can retune crop size, checkpoint offsets or the reject list and
regenerate everything in seconds with --no-pose.

    .venv/bin/python pass2.py data/VIDEO.mp4 --limit 3     # try a few first
    .venv/bin/python pass2.py data/VIDEO.mp4
    .venv/bin/python pass2.py data/VIDEO.mp4 --no-pose --height-factor 1.5
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import metrics
from tennis import crop as cropmod
from tennis import (events, legs, pose, provenance, racket, readings, serve_type,
                    session, sheets, timing, videoio)

ROOT = Path(__file__).parent


def clock_of(info, tracks, serves, args, out_dir, work) -> events.Clock:
    """Which frame each serve's sound says contact is at.

    By hand when someone set it, and otherwise by the tossed ball of this very
    video (`tennis/timing.py`), kept beside the serves for the later stages.
    """
    if args.audio_offset is not None:
        return events.Clock(info.fps, args.audio_offset)
    by_hand = events.offset_for(out_dir)
    if by_hand is not None:
        print(f"  audio offset {by_hand} frames (from offset.txt)")
    elif info.has_audio:
        have = out_dir / timing.FILE
        if not (args.no_pose and have.exists() and not provenance.outdated(have)):
            d = timing.measure(info, tracks, {
                int(s["index"]): float(s["time"]) + info.audio_start
                for s in serves}, not args.left_handed, work)
            timing.write(out_dir, d, info.audio_start)
            print(f"  the sound comes {d.seconds * 1000:.0f} ms after the strike, "
                  + (f"by the ball on {d.serves} of {d.of} tosses" if d.serves else
                     "as usual: the ball could not be followed to the strike"))
    return events.clock_for(out_dir, info.fps)


def read_again(info, tracks, serves, args, clock, dest) -> list:
    """`tracks` with each accepted serve as its most central reading has it."""
    contact = {int(s["index"]): clock.contact(s) for s in serves}
    rh = not args.left_handed

    def values(tr):
        ev = events.detect(tr, contact[tr.serve_index], right_handed=rh,
                           audio_offset=0,
                           min_peak_speed=args.min_peak_speed)
        if ev.rejected or "trophy" not in ev.frames:
            return None, ev.contact
        m = {k: [] for k in metrics.METRIC_KEYS}
        metrics.serve_values(tr, ev, rh, None, None, None, m)
        return {k: v[0] for k, v in m.items() if v}, ev.contact

    full = {tr.serve_index: tr for tr in tracks}
    first = {i: values(tr) for i, tr in full.items()}
    seen = {i: [v] for i, (v, _) in first.items() if v}
    parts = {i: [full[i]] for i in seen}
    print(f"  reading {len(seen)} serves again", flush=True)
    for k in range(len(readings.OPENS_S)):
        again = [i for i in seen
                 if k == 0 or readings.disagree(seen[i][0], seen[i][-1])]
        if k:
            print(f"    {len(again)} did not agree and are read a third time",
                  flush=True)
        for part in pose.analyse_windows(
                info, [(i, *readings.window(first[i][1], info.fps, k))
                       for i in again], args.model):
            whole = readings.splice(full[part.serve_index], legs.mend(part))
            v, _ = values(whole)
            if v:
                seen[part.serve_index].append(v)
                parts[part.serve_index].append(whole)
    kept = {i: readings.central(v) for i, v in seen.items()}
    readings.write_csv(dest, seen, kept)
    return [parts[i][kept[i]] if i in kept else full[i] for i in full]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="only first N serves")
    ap.add_argument("--reject", default="", help="serve numbers to skip, e.g. 3,17,22")
    ap.add_argument("--audio-offset", type=int, default=None,
                    help="frames to subtract from the audio time to reach contact")
    ap.add_argument("--min-peak-speed", type=float, default=events.MIN_PEAK_SPEED)
    ap.add_argument("--height-factor", type=float, default=1.55,
                    help="crop height as a multiple of player pixel height")
    ap.add_argument("--head-bias", type=float, default=0.85,
                    help="fraction of spare crop height placed above the player")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--before", type=float, default=2.5)
    # 1.0 s covers the follow-through, which was all this needed until
    # outcome gestures arrived: those are made *after* the recovery step, so
    # the window has to outlast it. See tennis/gesture.py.
    #
    # Too short a window fails silently: the signal is cut off, which reads as a
    # hold just under the requirement and as a bent elbow.
    ap.add_argument("--after", type=float, default=5.0)
    ap.add_argument("--no-pose", action="store_true", help="reuse cached landmarks")
    ap.add_argument("--model", default="",
                    help="pose model; the one for the camera angle by default")
    ap.add_argument("--no-racket", action="store_true",
                    help="reuse cached racket tracks")
    ap.add_argument("--racket-model", default="models/efficientdet_lite0.tflite")
    ap.add_argument("--cols", type=int, default=6)
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    cache_dir = ROOT / "cache" / info.stem
    pose_cache = cache_dir / "pose.npz"

    csv_path = out_dir / "serves.csv"
    if not csv_path.exists():
        print(f"run pass1.py first: {csv_path} missing", file=sys.stderr)
        return 1

    with csv_path.open() as fh:
        serves = list(csv.DictReader(fh))

    rejected = session.rejected(out_dir, args.reject)
    serves = [s for s in serves if int(s["index"]) not in rejected]
    if args.limit:
        serves = serves[: args.limit]

    print(f"{info.path.name}   angle={info.angle}   {len(serves)} serves")

    n_before = int(args.before * info.fps)
    n_total = int((args.before + args.after) * info.fps)

    # ---- pose ----------------------------------------------------------
    if args.no_pose and pose_cache.exists():
        print("  reusing cached landmarks")
        if not pose.current(pose_cache, info.angle):
            print("  ! from an older version, so not comparable with new "
                  "sessions; run without --no-pose")
        tracks = pose.load(pose_cache)
        if pose.current(pose_cache, info.angle) and not pose.mended(pose_cache):
            # Read before legs.py was there. Nothing has to be read again for it.
            tracks = [legs.mend(t) for t in tracks]
            pose.save(tracks, pose_cache, pose.model_used(pose_cache), mended=True)
        wanted = {int(s["index"]) for s in serves}
        tracks = [t for t in tracks if t.serve_index in wanted]
        clock = clock_of(info, tracks, serves, args, out_dir, cache_dir / "_ball")
    else:
        args.model = args.model or pose.model_for(info.angle)
        model = Path(args.model).stem.rsplit("_", 1)[-1]
        est = len(serves) * n_total * (0.1 if model == "heavy" else 0.048)
        print(f"  pose on {len(serves)} windows x {n_total} frames "
              f"(~{est/60:.1f} min)")
        windows = [(int(s["index"]), max(0, int(s["frame"]) - n_before), n_total)
                   for s in serves]
        t0 = time.time()
        tracks = pose.analyse_windows(
            info, windows, args.model,
            progress=lambda i, n: print(f"\r    {i}/{n}", end="", flush=True),
            checkpoint=lambda ts: pose.save(ts, pose_cache, model))
        print(f"\r    done in {time.time()-t0:.0f}s")
        tracks = [legs.mend(t) for t in tracks]
        clock = clock_of(info, tracks, serves, args, out_dir, cache_dir / "_ball")
        t0 = time.time()
        tracks = read_again(info, tracks, serves, args, clock,
                            out_dir / "readings.csv")
        print(f"    done in {time.time()-t0:.0f}s")
        pose.save(tracks, pose_cache, model, mended=True)

    if not tracks:
        print("  no pose tracks", file=sys.stderr)
        return 1

    # ---- checkpoints ---------------------------------------------------
    by_index = {int(s["index"]): s for s in serves}
    all_events, accepted = [], []

    for tr in tracks:
        row = by_index.get(tr.serve_index)
        if row is None:
            continue
        ev = events.detect(tr, clock.contact(row),
                           right_handed=not args.left_handed,
                           audio_offset=0,
                           min_peak_speed=args.min_peak_speed)
        all_events.append((tr, ev))
        if not ev.rejected:
            accepted.append((tr, ev))

    n_rej = len(all_events) - len(accepted)
    print(f"\n  {len(accepted)} serves kept, {n_rej} rejected by pose")
    for tr, ev in all_events:
        if ev.rejected:
            print(f"    #{ev.serve_index:<3} {ev.rejected}")

    if not accepted:
        print("\n  Nothing survived. Try --min-peak-speed 5", file=sys.stderr)
        return 1

    speeds = np.array([ev.peak_speed for _, ev in accepted])
    print(f"  peak wrist speed: median {np.median(speeds):.1f} "
          f"range {speeds.min():.1f}-{speeds.max():.1f} torso/s")

    # ---- racket drop, from the racket itself rather than the elbow ------
    # Side angle only: this is validated only there. `ev.frames` is mutated in
    # place, so every later stage in this script -- frame extraction, sheets --
    # sees the corrected checkpoint without knowing anything changed.
    racket_cache = cache_dir / "racket.npz"
    if info.angle == "side":
        if args.no_racket and racket_cache.exists():
            print("  reusing cached racket tracks")
            racket_tracks = {t.serve_index: t for t in racket.load(racket_cache)}
        else:
            print(f"\n  racket detection on {len(accepted)} serves")
            racket_tracks = {}
            wrist_j = pose.L_WRIST if args.left_handed else pose.R_WRIST
            t0 = time.time()
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                for i, (tr, ev) in enumerate(accepted):
                    win = racket.search_window(tr, info, ev)
                    if win is None:
                        continue
                    start_frame, n_frames, box = win
                    torso_px = float(np.nanmedian(tr.torso_length()))
                    lo = start_frame - tr.start_frame
                    wrist_xy = tr.xy[lo:lo + n_frames, wrist_j]
                    rk = racket.detect(info, start_frame, n_frames, work,
                                       wrist_xy, torso_px,
                                       serve_index=ev.serve_index,
                                       model_path=args.racket_model,
                                       crop=box.as_tuple())
                    racket_tracks[ev.serve_index] = rk
                    print(f"\r    {i+1}/{len(accepted)}", end="", flush=True)
            print(f"\r    done in {time.time()-t0:.0f}s          ")
            racket.save(list(racket_tracks.values()), racket_cache)

        n_refined, deltas = 0, []
        for tr, ev in accepted:
            # Only where the elbow already found a drop, as metrics.py,
            # report.py and reference.py all do. `refine_drop` reads
            # `ev.contact` and not `ev.frames`, so on a serve whose elbow angle
            # was unmeasurable it will happily return a frame -- and the delta
            # line below then reads a key that is not there. It is the only one
            # of the four call sites that was unguarded.
            if "racket_drop" not in ev.frames:
                continue
            new_frame = racket.refine_drop(ev, racket_tracks.get(ev.serve_index))
            if new_frame is not None:
                deltas.append(new_frame - ev.frames["racket_drop"])
                ev.drop_seen(new_frame)
                n_refined += 1
        print(f"  racket-based drop frame on {n_refined}/{len(accepted)} serves "
              f"(elbow fallback on {len(accepted) - n_refined})")
        if deltas:
            d = np.array(deltas)
            print(f"    delta vs elbow-based frame: median {np.median(d):+.1f}  "
                  f"IQR {np.percentile(d, 25):+.1f}..{np.percentile(d, 75):+.1f}  "
                  f"range {d.min():+d}..{d.max():+d}")
    else:
        racket_tracks = {}

    # ---- extract frames -------------------------------------------------
    frames_dir = out_dir / "frames"
    # Rear gives toss placement at contact, and -- because left/right is the
    # image x-axis from behind -- it is the only angle where the kick serve's
    # follow-through direction is directly measurable. Side-on sees that as
    # depth, foreshortened to nothing.
    wanted_checkpoints = (("trophy", "contact", "follow_through")
                          if info.angle == "rear" else events.CHECKPOINTS)

    print(f"\n  extracting {'/'.join(wanted_checkpoints)}")

    per_checkpoint: dict[str, list] = {k: [] for k in wanted_checkpoints}
    manifest = []

    for tr, ev in accepted:
        box = cropmod.compute(tr, info.width, info.height,
                              frames=[f for _, f in ev.ordered()],
                              height_factor=args.height_factor,
                              head_bias=args.head_bias)

        for name in wanted_checkpoints:
            if name not in ev.frames:
                continue
            frame_no = ev.frames[name]
            # Contact's window leans backwards, because the audio pick errs
            # late. Scaled with the frame rate like window_frames' own
            # default, or at 60 fps it would cover half the real time.
            k = max(1, round(info.fps / 30))
            span = (-4 * k, 2 * k) if name == "contact" else None
            picks = events.window_frames(frame_no, info.fps, info.n_frames, span)
            if not picks:
                continue

            serve_dir = frames_dir / f"serve{ev.serve_index:03d}"
            # Drop this checkpoint's previous stills first. They are named by
            # frame number, so a checkpoint that moves -- a corrected audio
            # offset, a changed threshold -- leaves the old frames on disk
            # beside the new ones, and anything globbing the directory then
            # sees a window wider than the one just written.
            for old in serve_dir.glob(f"{name}_*.jpg"):
                old.unlink()
            # Crop at native resolution: every box has the same aspect by
            # construction, so the sheet can resize them to uniform cells
            # without distortion, while the saved frames keep full detail.
            written = videoio.extract_range(
                info, picks[0], len(picks), serve_dir,
                prefix=f"{name}_", quality=2, crop=box.as_tuple())

            best = written.get(frame_no) or next(iter(written.values()))
            per_checkpoint[name].append(
                (best, f"#{ev.serve_index}  {name}  f{frame_no}"))

            for f, path in written.items():
                manifest.append({
                    "serve": ev.serve_index, "checkpoint": name,
                    "frame": f, "is_primary": int(f == frame_no),
                    "path": str(path.relative_to(ROOT)),
                    "crop": ",".join(str(v) for v in box.as_tuple()),
                    "peak_speed": round(ev.peak_speed, 2),
                })

    with (out_dir / "checkpoints.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    # ---- serve-type labels ----------------------------------------------
    # A basket can't be pre-sorted, so labelling happens after extraction:
    # fill in labels.csv by eye, then re-run with --no-pose to regroup.
    labels_path = out_dir / "labels.csv"
    labels: dict[int, str] = {}
    if labels_path.exists():
        with labels_path.open() as fh:
            for row in csv.DictReader(fh):
                tag = (row.get("label") or "").strip()
                if tag:
                    labels[int(row["serve"])] = tag
    else:
        # From behind, left/right is the image x-axis, so the kick serve's
        # follow-through direction is directly measurable and we can pre-fill
        # the labels. From the side that same motion is depth, foreshortened
        # to almost nothing, so side videos get a blank template instead of a
        # confident guess.
        auto = {}
        if info.angle == "rear":
            for tr, ev in accepted:
                call = serve_type.classify(tr, ev,
                                           right_handed=not args.left_handed)
                if call and call.label in ("kick", "flat-or-slice"):
                    auto[ev.serve_index] = call.label

        # `source` says who decided.
        #
        # Files written before this column existed have none; a missing
        # `source` is read as auto rather than as a hand edit.
        with labels_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["serve", "label", "source"])
            for _, ev in accepted:
                lab = auto.get(ev.serve_index, "")
                w.writerow([ev.serve_index, lab, "auto" if lab else ""])

        if auto:
            n_kick = sum(1 for v in auto.values() if v == "kick")
            print(f"\n  wrote {labels_path}")
            print(f"    auto-flagged {n_kick} kick / {len(auto)-n_kick} "
                  f"flat-or-slice from follow-through direction")
            print(f"    ({len(accepted)-len(auto)} unclear, left blank) "
                  f"- correct any and re-run with --no-pose")
        else:
            print(f"\n  wrote {labels_path} - fill in flat/slice/kick "
                  f"to group sheets")

    # ---- sheets ---------------------------------------------------------
    sheet_dir = out_dir / "sheets"
    made = []
    for name, items in per_checkpoint.items():
        if not items:
            continue

        groups: dict[str, list] = {}
        for path, caption in items:
            serve_no = int(caption.split()[0].lstrip("#"))
            tag = labels.get(serve_no, "")
            label = f"{caption}  [{tag}]" if tag else caption
            groups.setdefault(tag, []).append((path, label))

        for tag, group in sorted(groups.items()):
            stem = f"{name}_{tag}" if tag else name
            for page in range((len(group) + 29) // 30):
                chunk = group[page * 30:(page + 1) * 30]
                suffix = f"_p{page+1}" if len(group) > 30 else ""
                title = (f"{info.stem} - {name}"
                         f"{' / ' + tag if tag else ''} ({len(group)} serves)")
                made.append(sheets.contact_sheet(
                    chunk, sheet_dir / f"{stem}{suffix}.jpg",
                    cols=args.cols, title=title))

    print(f"\n  {out_dir/'checkpoints.csv'}")
    for m in made:
        print(f"  {m}")
    print("\n  Tune with --no-pose (instant): --height-factor, "
          "--audio-offset, --reject")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
