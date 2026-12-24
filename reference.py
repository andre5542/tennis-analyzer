#!/usr/bin/env python
"""Turn a segment of reference footage into comparable checkpoint frames.

Reference clips break two assumptions the main pipeline relies on, so they get
their own entry point rather than a flag on pass1/pass2:

  - **Often already slow motion.** Audio no longer lines up with the picture,
    and peak wrist speed reads low by the slowdown factor. So contact is found
    from pose alone and the speed gate is scaled, not applied blind.
  - **Multiple camera angles in one file.** The main pipeline assumes a static
    camera for the whole video; here a time range selects one shot.

Everything downstream is shared: the same checkpoint definitions, the same
crop normalisation, the same overlays. That is the point — a reference is only
useful if it is measured the way the player's own footage is measured.

    .venv/bin/python reference.py reference/coach.mp4 --start 63 --end 117 \\
        --name coach_side --angle side --type flat
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from tennis import crop as cropmod
from tennis import events, overlay, pose, racket, videoio

ROOT = Path(__file__).parent


def find_contacts(track: pose.PoseTrack, right_handed: bool = True,
                  min_gap: float = 1.5, prominence: float = 1.5
                  ) -> list[int]:
    """Contacts from pose alone, no audio.

    Every window here is in seconds and is turned into frames with
    `track.fps`, so on retimed footage the caller must hand in a track whose
    fps has been scaled by the slowdown -- see `--window-scale`. Passing the
    raw track put all of them short by the retiming factor: on a clip
    slowed 8x, a 1.25 s slide-back covers 0.16 s of real time
    and the search never reaches the frame it is looking for. Contact then lands
    far too early, on the trophy, and every other checkpoint followed it.

    The main pipeline uses audio because it is far more precise, but audio is
    meaningless on retimed footage. Two steps replace it:

    1. **Find the serves** by peak wrist speed. Slow motion scales the
       magnitude and not the location, so peaks are taken relative to this
       clip's own distribution rather than an absolute threshold.

    2. **Place contact** at the highest point of the hitting wrist, not at the
       speed peak. Image speed peaks well after contact, and by an amount that
       depends on the camera: measured against the ball on the strings, the
       speed peak lands 4 frames late from the side but 12 from behind. That
       is the usual foreshortening trap -- from behind, the upward reach at
       contact is largely along the viewing axis and barely moves in the
       image, so the fastest frame is the follow-through sweeping down across
       the camera instead. Wrist height has no such bias: the arm is at full
       extension at contact from either angle, and drops immediately after.
    """
    W = pose.R_WRIST if right_handed else pose.L_WRIST
    wrist = events._smooth(track.xy[:, W])
    if np.all(np.isnan(wrist)):
        return []
    torso = float(np.nanmedian(track.torso_length()))
    if not np.isfinite(torso) or torso <= 1:
        return []

    speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * track.fps / torso
    speed = np.nan_to_num(speed)
    if speed.max() <= 0:
        return []

    peaks, _ = find_peaks(speed,
                          distance=max(1, int(min_gap * track.fps)),
                          prominence=prominence * np.median(speed[speed > 0]))
    # A serve's swing is the fastest thing in the clip by a wide margin.
    keep = [int(p) for p in peaks if speed[p] > 0.45 * speed.max()]

    # Step 2: slide each candidate back to the wrist's highest frame. The
    # window only needs to reach back past the worst observed lag and barely
    # forward at all, since the speed peak is never early.
    y = wrist[:, 1]
    back, fwd = int(round(1.25 * track.fps)), int(round(0.3 * track.fps))
    out: list[int] = []
    for p in keep:
        lo, hi = max(0, p - back), min(len(y), p + fwd + 1)
        seg = y[lo:hi]
        if not seg.size or np.all(np.isnan(seg)):
            continue
        c = lo + int(np.nanargmin(seg))
        if not out or c - out[-1] >= int(min_gap * track.fps):
            out.append(c)
    return [track.start_frame + p for p in out]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", type=float, required=True, help="segment start, s")
    ap.add_argument("--end", type=float, required=True, help="segment end, s")
    ap.add_argument("--name", required=True, help="label, e.g. coach_side_flat")
    ap.add_argument("--angle", choices=["side", "rear"], required=True)
    ap.add_argument("--type", dest="serve_type", default="",
                    help="flat / kick / slice, if known")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--limit", type=int, default=6,
                    help="keep at most this many serves")
    ap.add_argument("--model", default="",
                    help="pose model; the one for the camera angle by default")
    ap.add_argument("--racket-model", default="models/efficientdet_lite0.tflite")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-extract frames; landmarks stay cached")
    ap.add_argument("--repose", action="store_true",
                    help="also re-run pose, which is the slow part")
    ap.add_argument("--slow", type=float, default=0.0,
                    help="slowdown factor of this shot, so real durations can "
                         "be recovered; 0 measures it, see duplicate_factor()")
    ap.add_argument("--window-scale", type=float, default=1.0,
                    help="widen every search window by this factor; see "
                         "the note in main()")
    ap.add_argument("--contact-frames", default="",
                    help="absolute frame numbers of contact, comma separated, "
                         "read off the video by hand. For footage where pose "
                         "is present but not accurate: use when the automatic "
                         "pick is visibly wrong, and say so with --caveat")
    ap.add_argument("--caveat", default="",
                    help="what this clip cannot be used for; shown wherever "
                         "it is offered as a comparison")
    ap.add_argument("--contact-lag", type=int, default=0,
                    help="frames to shift detected contact earlier")
    ap.add_argument("--strip-lead", type=int, default=70,
                    help="strip frames before the first checkpoint")
    ap.add_argument("--strip-trail", type=int, default=30,
                    help="strip frames after the last checkpoint")
    ap.add_argument("--no-strip", action="store_true",
                    help="checkpoint stills only, no frame-by-frame strip")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    rh = not args.left_handed
    out = ROOT / "output" / "_reference" / args.name
    if args.rebuild and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    a = int(args.start * info.fps)
    n = int((args.end - args.start) * info.fps)
    print(f"{info.path.name}")
    print(f"  {args.start:.1f}-{args.end:.1f}s  ({n} frames)  angle={args.angle}"
          f"{'  type=' + args.serve_type if args.serve_type else ''}")

    cache = ROOT / "cache" / "_reference"
    cache.mkdir(parents=True, exist_ok=True)
    pose_cache = cache / f"{args.name}.npz"

    if pose.current(pose_cache, args.angle) and not args.repose:
        print("  reusing cached landmarks")
        track = pose.load(pose_cache)[0]
    else:
        print(f"  pose over {n} frames (~{n * 0.048 / 60:.1f} min)", flush=True)
        # Chunked. analyse_windows decodes the whole window at full
        # resolution, and a reference segment is long: 1918 frames of 1080p
        # is about 12 GB, which the OS kills without a message -- the run
        # simply stops after printing this line.
        try:
            track = pose.analyse_clip(
                info, args.model or pose.model_for(args.angle), start=a, n_frames=n)
        except ValueError:
            print("  no pose track recovered")
            return 1
        pose.save([track], pose_cache, pose.model_name(args.angle))

    print(f"  pose detected in {track.detection_rate * 100:.0f}% of frames")
    if track.detection_rate < 0.6:
        print("  ! too sparse to trust; is the player large enough in frame?")

    # Scaled clock for everything expressed in seconds. Magnitudes scale
    # uniformly with fps, so peak *locations* and the relative gates inside
    # find_contacts are unaffected -- only the window lengths change.
    dtrack = (track if args.window_scale == 1.0 else
              dataclasses.replace(track, fps=track.fps * args.window_scale))
    if args.contact_frames:
        contacts = [int(x) for x in args.contact_frames.split(",") if x.strip()]
        print(f"  {len(contacts)} contacts given by hand")
    else:
        contacts = find_contacts(dtrack, rh)
        print(f"  {len(contacts)} contacts found from wrist speed")
    if not contacts:
        print("  nothing found — try a different segment")
        return 1

    torso = float(np.nanmedian(track.torso_length()))
    W = pose.R_WRIST if rh else pose.L_WRIST
    wrist = events._smooth(track.xy[:, W])
    speed = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * track.fps / torso
    # np.diff makes `speed` one shorter than the track, so a contact on the
    # very last frame indexes past the end. That is not hypothetical: a
    # segment cut to end just after a strike puts a contact there, and the
    # whole run died with an IndexError after the slow pose pass had already
    # completed.
    peak_speeds = [float(speed[min(c - track.start_frame, len(speed) - 1)])
                   for c in contacts]
    # Slow motion drags every speed down, so the gate has to be relative.
    gate = 0.35 * float(np.median(peak_speeds)) * args.window_scale

    # Every search window in events.detect is expressed in seconds and turned
    # into frames with the track's fps. On retimed footage that silently
    # shrinks each window: "1.3 s before contact" reaches back 1.3 s of
    # *playback*, which is a fraction of that in real action. Handing detect()
    # a track whose fps is inflated widens every window by the same factor
    # without duplicating the window constants here. Frame numbers come back
    # absolute, so nothing downstream needs to know.
    #
    # It showed up as rear clips having no trophy at all: the racket-drop
    # search hit its own window edge, leaving an empty bracket for trophy.

    # Smoothed copy for drawing only. Raw landmarks jitter enough that the
    # skeleton visibly crawls between frames, which reads as detection failure
    # when it is not.
    sxy = track.xy.copy()
    for j in pose.SKELETON_JOINTS:
        sxy[:, j] = events._smooth(track.xy[:, j])

    records = []
    for i, c in enumerate(contacts[: args.limit], start=1):
        ev = events.detect(dtrack, c, right_handed=rh,
                           audio_offset=args.contact_lag,
                           min_peak_speed=gate)
        if ev.rejected:
            print(f"  serve {i}: rejected ({ev.rejected})")
            continue

        # Side only, like pass2 -- the tracker is validated there.
        #
        # `track`, not `dtrack`: search_window turns SEARCH_PAD_AFTER_CONTACT_S
        # into frames with the track's own fps, and here that pad wants to be
        # playback frames past contact, not window_scale times as many.
        rk = None
        if args.angle == "side":
            win = racket.search_window(track, info, ev)
            if win is not None:
                start_frame, n_frames, rbox = win
                lo = start_frame - track.start_frame
                wrist_j = pose.L_WRIST if args.left_handed else pose.R_WRIST
                with tempfile.TemporaryDirectory() as tmp:
                    rk = racket.detect(info, start_frame, n_frames, Path(tmp),
                                       track.xy[lo:lo + n_frames, wrist_j],
                                       torso, serve_index=i,
                                       model_path=args.racket_model,
                                       crop=rbox.as_tuple())
                new_frame = racket.refine_drop(ev, rk)
                if new_frame is not None and "racket_drop" in ev.frames:
                    print(f"  serve {i}: racket drop {ev.frames['racket_drop']}"
                          f" -> {new_frame} ({rk.n} sightings)")
                    ev.frames["racket_drop"] = new_frame

        box = cropmod.compute(track, info.width, info.height,
                              frames=[f for _, f in ev.ordered()])
        frames = {}
        for name, fno in ev.ordered():
            w = videoio.extract_range(info, fno, 1, out / f"serve{i}",
                                      prefix=f"{name}_", crop=box.as_tuple())
            if not w:
                continue
            src = list(w.values())[0]
            import cv2
            img = cv2.imread(str(src))
            k = fno - track.start_frame
            if img is not None and 0 <= k < track.n_frames:
                # `sxy`, not `track.xy`: the smoothed copy computed above,
                # which is what `report.py` draws the player's stills from.
                # This drew raw landmarks while its own comment three
                # screens up says they "visibly crawl between frames, which
                # reads as detection failure when it is not" -- so the
                # reference beside the player looked worse-tracked than the
                # player, from a difference in drawing only.
                ann = overlay.annotate(img, sxy[k], box.as_tuple(), name,
                                       {}, right_handed=rh)
                cv2.imwrite(str(src.with_name(f"{name}_annotated.jpg")), ann)
            frames[name] = {
                "plain": str(src.relative_to(out)),
                "annotated": f"serve{i}/{name}_annotated.jpg",
                "frame": fno,
            }
        # Dense strip, so the report can scrub this reference frame by frame
        # alongside the player's own. Extra headroom above the checkpoint crop
        # for the same reason the player's strip has it: the toss leaves the
        # box otherwise, and the toss is half of what you compare.
        strip = None
        if not args.no_strip and frames:
            cps = [f for _, f in ev.ordered()]
            s0 = max(a, min(cps) - args.strip_lead)
            s1 = min(a + n - 1, max(cps) + args.strip_trail)
            sx0, sy0, sx1, sy1 = box.as_tuple()
            sy0 = max(0, sy0 - int(0.45 * (sy1 - sy0)))
            sdir = out / f"serve{i}" / "strip"
            written = sorted(sdir.glob("f_*.jpg")) if sdir.is_dir() else []
            if not written:
                videoio.extract_range(info, s0, s1 - s0 + 1, sdir,
                                      prefix="f_", quality=5,
                                      crop=(sx0, sy0, sx1, sy1))
                written = sorted(sdir.glob("f_*.jpg"))
            if written:
                strip = {"first": int(written[0].stem.split("_")[1]),
                         "paths": [str(p.relative_to(out)) for p in written],
                         "pose": pose.strip_landmarks(
                             sxy, track.start_frame,
                             [int(p.stem.split("_")[1]) for p in written],
                             (sx0, sy0, sx1, sy1),
                             pose.image_size(written[0]))}

        # Measured over the swing only. Outside it the shot holds still for
        # seconds at a time, and a hold is indistinguishable from a slowdown.
        slow = args.slow
        if slow <= 0 and strip:
            lo = max(0, min(cps) - strip["first"])
            hi = min(len(written), max(cps) - strip["first"] + 1)
            slow = videoio.duplicate_factor(written[lo:hi]) if hi > lo + 8 else 1.0

        if frames:
            records.append({"serve": i, "frames": frames,
                            "checkpoints": {k: v for k, v in ev.ordered()},
                            "strip": strip, "slow": slow,
                            "peak_speed": round(float(ev.peak_speed), 2)})
            print(f"  serve {i}: {'/'.join(frames)}"
                  + (f"  strip {len(strip['paths'])}f" if strip else "")
                  + f"  slow {slow:g}x")

    slow = records[0]["slow"] if records else 1.0
    meta = {
        "name": args.name, "angle": args.angle, "type": args.serve_type,
        "source": info.path.name, "start": args.start, "end": args.end,
        "fps": info.fps, "slow": slow,
        # The capture rate this footage represents. N playback frames stand
        # for N / real_fps seconds of real time -- the conversion the report
        # needs to put a coach duration next to a player one.
        "real_fps": info.fps * slow,
        "slow_motion_note":
            f"Retimed {slow:g}x by repeating frames, so one distinct picture "
            f"every {slow:g} frames. Divide durations by {slow:g} for real "
            f"time; peak speeds stay incomparable, since they are measured "
            f"per frame.",
        "caveat": args.caveat,
        "serves": records,
    }
    (out / "reference.json").write_text(json.dumps(meta, indent=2))
    print(f"\n  {out}/reference.json  ({len(records)} serves)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
