#!/usr/bin/env python
"""Run the whole pipeline on one video, end to end.

Roughly 10 minutes for an 8-minute video, almost all of it pose. Re-running is
much faster: every stage skips work that is already cached, so use --force to
redo a stage deliberately.

Stage order matters. pass2 must precede metrics and toss (both read the pose
cache), and report must come last so it can pick up the slow-motion clips.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from tennis import pose, provenance, stature, videoio

ROOT = Path(__file__).parent
# The project venv when there is one (setup.sh makes it), otherwise whatever
# is running this script -- CI installs into the runner's own Python, and a
# hard-coded .venv path there fails every stage with "No such file".
_VENV_PY = ROOT / ".venv" / "bin" / "python"
PY = str(_VENV_PY) if _VENV_PY.exists() else sys.executable


# What each skippable stage is derived from now lives in
# `tennis/provenance.SOURCES`, because this was the only place in the repo
# asking the question and two front pages were disagreeing for want of it.
# A stage is still only skipped when its output is NEWER than every one of its
# sources, because "the file exists" is not a cache key -- the lesson
# report._stale was written for, one level up.


def run(label: str, args: list[str], skip_if: Path | None = None,
        force: bool = False) -> bool:
    if skip_if is not None and skip_if.exists() and not force:
        why = provenance.outdated(skip_if)
        if why:
            print(f"  [redo] {label}  ({skip_if.name} predates {why})")
        else:
            print(f"  [skip] {label}  ({skip_if.name} exists, --force to redo)")
            return True
    print(f"  [run ] {label}", flush=True)
    t0 = time.time()
    proc = subprocess.run([PY] + args, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
        print(f"  [FAIL] {label}\n" + "\n".join("         " + t for t in tail))
        return False
    print(f"         done in {time.time() - t0:.0f}s")
    return True


def forget_height(out: Path) -> None:
    """Drop the height from this session and from the next ones. What was
    measured with it goes too: with no toss scale either, ballspeed.py stops
    before it would replace its file, and the front page would go on quoting
    metres nobody vouches for."""
    stature.write(ROOT / "data", None)
    if stature.read(out) is not None:
        for made in ("toss.csv", "ballspeed.csv"):
            (out / made).unlink(missing_ok=True)
        stature.write(out, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--force", action="store_true",
                    help="redo stages even if their output exists")
    ap.add_argument("--no-frames", action="store_true",
                    help="skip the dense frame strips (saves ~60 MB/video)")
    ap.add_argument("--slowmo", type=int, default=6,
                    help="how many serves to render slow-motion clips for")
    ap.add_argument("--reject", default="")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--height", default=None, metavar="1.78",
                    help="the player's height, in metres or centimetres: a second "
                         "ruler beside the toss. Kept for this session and for "
                         "the ones after it; `--height none` forgets it")
    ap.add_argument("--audio-offset", type=int, default=None,
                    help="frames from the audio transient back to contact for "
                         "this session; recorded in output/<stem>/offset.txt "
                         "and reused by every later stage")
    args = ap.parse_args()
    forget = (args.height or "").lower() == "none"
    try:
        height = None if forget or not args.height else stature.parse(args.height)
    except ValueError as e:
        ap.error(str(e))

    if not args.video.exists():
        print(f"no such video: {args.video}", file=sys.stderr)
        return 1

    info = videoio.probe(args.video)
    out = ROOT / "output" / info.stem
    cache = ROOT / "cache" / info.stem
    v = str(args.video)
    hand = ["--left-handed"] if args.left_handed else []
    rej = ["--reject", args.reject] if args.reject else []

    if args.audio_offset is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "offset.txt").write_text(f"{args.audio_offset}\n")
        print(f"  audio offset set to {args.audio_offset} frames "
              f"(recorded in {out.name}/offset.txt)")

    # The session's own file is the one every stage reads. The one in data/ only
    # fills in sessions that have none yet.
    if forget:
        forget_height(out)
    elif height:
        stature.write(ROOT / "data", height)
        stature.write(out, height)
    elif stature.read(out) is None:
        stature.write(out, stature.read(ROOT / "data"))

    print(f"{info.path.name}   {info.width}x{info.height}  {info.fps:g} fps  "
          f"{info.duration/60:.1f} min   angle={info.angle}")
    if info.angle == "unknown":
        print("  ! name it side_*.mp4 or rear_*.mp4 — the prefix decides which "
              "checkpoints and measurements are valid")
    print()

    ok = True
    found = cache / "traces.npz" if info.has_audio else out / "serves.csv"
    ok &= run("pass1  find serves" + ("" if info.has_audio else " (pose, no audio)"),
              ["pass1.py", v] + hand, found, args.force)
    # Skipping pass2 outright when the pose cache exists was wrong: pose is
    # the only expensive part of it, and everything after -- checkpoint
    # detection, the extracted frames, the sheets -- is derived from
    # events.py, which changes. A tightened rejection rule would leave frames
    # on disk for serves the pipeline no longer accepts, and add none for
    # serves it newly does. So reuse the landmarks and redo the rest, which
    # costs seconds.
    reuse = ["--no-pose"] if pose.current(cache / "pose.npz", info.angle) and not args.force else []
    if not reuse and (cache / "pose.npz").exists() and not args.force:
        print("  the landmarks are from an older version; reading them again")
    ok &= run("pass2  " + ("checkpoint frames (cached pose)" if reuse
                           else "pose + checkpoint frames"),
              ["pass2.py", v] + reuse + rej + hand)
    if not ok:
        print("\nstopping: later stages need the pose cache", file=sys.stderr)
        return 1

    # Toss before metrics, because metrics.py divides its racket head speed by
    # the `px_per_m` toss.csv carries.
    run("toss     ball tracking", ["toss.py", v] + rej + hand,
        out / "toss.csv", args.force)
    # These read the cache and are cheap, so always refresh them — they are
    # the stages whose thresholds change most often.
    run("metrics  mechanics summary", ["metrics.py", v] + rej + hand)
    run("outcomes post-serve hand signals", ["outcomes.py", v] + hand)
    # Side only: from behind the struck ball flies down the camera's own axis
    # and its image motion is not its speed.
    if info.angle == "side":
        run("ball     outgoing speed", ["ballspeed.py", v] + hand,
            out / "ballspeed.csv", args.force)
    if args.slowmo:
        run("slowmo   clips", ["slowmo.py", v, "--limit", str(args.slowmo),
                               "--crop"], out / "slowmo", args.force)

    # After ballspeed and outcomes, so their columns land in the report and
    # in the summary the index reads.
    report = ["report.py", v] + hand + rej
    if not args.no_frames:
        report.append("--frames")
    run("report   html", report)

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    run("index    session front page", ["index.py"])

    print(f"\n  {out}/report.html")
    print(f"  {ROOT}/output/index.html   (all sessions)")
    print(f"  {size:.0f} MB total")
    print(f"\n  compare sessions with:  {PY} progress.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
