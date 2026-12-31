#!/usr/bin/env python
"""Bring a phone recording into `data/` under the session naming convention.

Two things make that worth a script rather than a `mv`.

**Phone filenames are UTC.** The conversion uses this computer's own time zone, on
the day of the recording, so summer and winter both come out right; pass
--utc-offset for footage shot in another zone.

**The angle is load-bearing, not decoration.** `videoio.VideoInfo.angle` reads
the filename prefix, and it decides which checkpoints are extracted and which
measurements are even meaningful -- ball speed is side-only, kick
classification is rear-only. A mis-prefixed file produces numbers that look
fine and mean nothing.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tennis import videoio

ROOT = Path(__file__).parent

# Angles the pipeline knows what to do with. "wall" and "machine" are
# groundstroke sessions rather than serve ones; they are not camera angles in
# the sense the serve pipeline means, but they share the prefix slot and both
# route to wall.py.
#
# They are kept apart because the ball arrives differently -- a wall returns
# what you gave it, a machine feeds a set ball -- so rhythm and incoming pace
# are not comparable between them, the same reason side and rear are not.
ANGLES = ("side", "rear", "wall", "machine")

# Prefixes that mean "groundstrokes, run wall.py" rather than "serves".
GROUNDSTROKE = ("wall", "machine")

# Below this the swing is not resolved. Nothing downstream recovers from that.
MIN_FPS = 24.0


def to_local(started: datetime, utc_offset: float | None) -> datetime:
    """A naive UTC time as the clock on the court read it."""
    if utc_offset is not None:
        return started + timedelta(hours=utc_offset)
    return (started.replace(tzinfo=timezone.utc).astimezone()
            .replace(tzinfo=None))

# A phone may append milliseconds, so the pattern must not insist on exactly six
# digits after the date. The name is read before the container's creation time,
# because an edited or exported clip carries the time of the export there.
TIMESTAMP = re.compile(r"(?<!\d)(20\d{6})[_-](\d{6})(?:\d{1,3})?(?!\d)")


def parse_utc(name: str) -> datetime | None:
    """Recording start from a phone filename such as PXL_20300102_030405678.mp4."""
    m = TIMESTAMP.search(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def guess_angle(name: str) -> str:
    low = name.lower()
    # Longest first, so "side-view-but-behind" does not read as "side" when a
    # more specific word is also present, and "ball-machine...side" reads as
    # machine rather than side.
    for a in ("machine", "wall", "rear", "side"):
        if a in low:
            return a
    return ""


def session_name(src: Path, angle: str, utc_offset: float | None,
                 info: videoio.VideoInfo) -> str | None:
    started = parse_utc(src.name)
    if started is None:
        # Container creation_time is the moment recording *stopped*, so back
        # the duration out of it rather than naming a session for its end.
        stamp = videoio.creation_time(src)
        if stamp is None:
            return None
        started = stamp - timedelta(seconds=info.duration)
    local = to_local(started, utc_offset)
    return f"{angle}_{local:%Y%m%d_%H%M}.mp4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--angle", choices=ANGLES, default="",
                    help="camera angle; guessed from the source filename if "
                         "it names one")
    ap.add_argument("--utc-offset", type=float, default=None,
                    help="hours to add to the phone's UTC timestamp "
                         "(default: this computer's time zone on that date)")
    ap.add_argument("--copy", action="store_true",
                    help="copy instead of moving, leaving the source in place")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="import even when the footage fails a check")
    args = ap.parse_args()

    data = ROOT / "data"
    rc = 0
    filed = []

    for src in args.videos:
        if not src.exists():
            print(f"{src}: not found")
            rc = 1
            continue

        info = videoio.probe(src)
        angle = args.angle or guess_angle(src.name)
        print(f"\n{src.name}")
        print(f"  {info.width}x{info.height}  {info.fps:g} fps  "
              f"{info.duration/60:.1f} min  audio="
              f"{'yes' if info.has_audio else 'NO'}")

        rot = videoio.rotation(videoio.video_stream(src))
        if rot:
            print(f"  rotated {rot} deg by the container; the pipeline sees "
                  f"{info.width}x{info.height}")

        blockers = []
        if not angle:
            blockers.append("no angle: pass --angle side|rear|wall. The prefix "
                            "decides which measurements are valid, so there is "
                            "no safe default")
        if not info.has_audio and angle in GROUNDSTROKE:
            blockers.append("no audio track: groundstroke contact is timed on "
                            "the sound of the ball and has nothing to work "
                            "with")
        if info.fps < MIN_FPS:
            blockers.append(
                f"{info.fps:g} fps: only {info.fps * 0.6:.1f} frames across a "
                f"0.6 s swing, so contact cannot be placed nearer than "
                f"+-{500/info.fps:.0f} ms")
        for b in blockers:
            print(f"  ! {b}")

        if not info.has_audio and angle not in GROUNDSTROKE:
            print("  ! no audio track: serves will be found from the body "
                  "alone, and contact is less precise than with sound")

        # Not a blocker: the footage is fine and the session is usable, it
        # just cannot be trusted at the usual delay. Worth saying here
        # because this is the last moment before a 40-minute pipeline run
        # produces numbers that look right. See videoio.AUDIO_START_MAX.
        if info.has_audio and info.audio_start > videoio.AUDIO_START_MAX:
            print(f"  ! audio starts {info.audio_start*1000:.0f} ms after the "
                  f"video (healthy files are under "
                  f"{videoio.AUDIO_START_MAX*1000:.0f})")
            print(f"    if the ball cannot be followed up to the strike, every "
                  f"checkpoint will be placed late. Then expect to need "
                  f"output/<stem>/offset.txt near "
                  f"{info.audio_lag_frames:.0f}; verify it by eye, do not "
                  f"take that number on trust")

        if blockers and not args.force:
            print("  -> skipped (--force to import anyway)")
            rc = 1
            continue

        name = session_name(src, angle, args.utc_offset, info)
        if name is None:
            print("  ! no timestamp in the filename and none in the "
                  "container; rename it by hand")
            rc = 1
            continue

        dest = data / name
        if dest.exists():
            print(f"  -> {dest.name} already exists, skipped")
            rc = 1
            continue

        verb = "copy" if args.copy else "move"
        print(f"  -> {verb} to data/{name}")
        if args.dry_run:
            continue
        data.mkdir(exist_ok=True)
        (shutil.copy2 if args.copy else shutil.move)(str(src), str(dest))
        filed.append(name)

    if not args.dry_run:
        for name in filed:
            script = ("wall.py" if name.startswith(GROUNDSTROKE)
                      else "analyse.py")
            print(f"\nnext:  .venv/bin/python {script} data/{name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
