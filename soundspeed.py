#!/usr/bin/env python
"""Trial: can the serve's speed be timed by ear, from the strike to the bounce?

    .venv/bin/python soundspeed.py data/side_*.mp4

`ballspeed.py` sees only the part of the speed that crosses the picture, so its
number changes with where the player stands. The time from the strike to the
landing does not. But the landing is a small thud 15 to 20 m away, and nobody
has checked how often a phone hears it. That is what this prints: how often
something is heard when a serve should land, against how often something as loud
is heard two seconds later, when none does.

Reads the video's sound and `serves.csv`, writes nothing. The speeds are rough:
they suppose a serve that lands about a metre inside the service box, and a
metre either way is 6%. If a session hears well, the medians are worth having.
"""
from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from tennis import audio, session, stats, videoio

ROOT = Path(__file__).parent
SOUND = 343.0                  # m/s
PATH_M = 17.5                  # from the racket to a metre inside the box
# What air takes: a flat serve averages about this share of its first speed on
# the way to the bounce.
KEEPS = 0.87
LANDS_S = (0.35, 1.15)         # 200 km/h to 60 km/h over PATH_M
QUIET_S = 2.0                  # the same window, this much later: no landing


def onsets(wav: Path) -> tuple[np.ndarray, float]:
    """How sharply the sound rises, every few milliseconds, low and high bands."""
    x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    out = []
    for band in (audio.LOW_BAND, audio.HIGH_BAND):
        e = np.log(audio._band_envelope(x.mean(axis=1), sr, band))
        kernel = np.ones(8) / 8        # the 45 ms before, so an echo is no onset
        before = np.convolve(e, kernel)[:len(e)]
        out.append(np.maximum(e - np.concatenate([e[:1], before[:-1]]), 0))
    return np.array(out), audio.HOP / sr


def loudest(on: np.ndarray, step: float, at: float) -> tuple[float, float]:
    """(how sharp, seconds after the strike) of the sharpest onset in the window."""
    lo, hi = (int((at + s) / step) for s in LANDS_S)
    w = on[lo:hi]
    if len(w) < hi - lo:
        return np.nan, np.nan
    k = int(np.argmax(w))
    return float(w[k]), k * step + LANDS_S[0]


def speed_kmh(after: float, camera_m: float) -> float:
    """First speed of a serve whose landing is heard `after` its strike."""
    # Both sounds travel to the phone, the landing from further away.
    return PATH_M / (after - (PATH_M - camera_m) / SOUND) / KEEPS * 3.6


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--camera", type=float, default=6.0,
                    help="metres from the phone to the player")
    ap.add_argument("--serves", action="store_true", help="list every serve")
    args = ap.parse_args()

    for video in args.videos:
        info = videoio.probe(video)
        out_dir = ROOT / "output" / info.stem
        still = out_dir / "checkpoints.csv"
        if not info.has_audio or not still.exists():
            print(f"{info.stem}: no sound, or not analysed yet\n")
            continue
        real = ({int(r["serve"]) for r in csv.DictReader(still.open())}
                - session.rejected(out_dir))
        at = {int(r["index"]): float(r["time"]) for r in
              csv.DictReader((out_dir / "serves.csv").open())
              if int(r["index"]) in real}
        with tempfile.TemporaryDirectory() as tmp:
            on, step = onsets(videoio.extract_audio(info, Path(tmp) / "a.wav"))

        print(f"{info.stem}: {len(at)} serves")
        for name, band in zip(("low", "high"), on):
            heard = {i: loudest(band, step, t) for i, t in at.items()}
            quiet = [loudest(band, step, t + QUIET_S)[0] for t in at.values()]
            got = {i: v for i, v in heard.items() if np.isfinite(v[0])}
            if len(got) < 5 or not np.isfinite(quiet).any():
                print(f"  {name:>4} sounds: too few serves to say")
                continue
            bar = float(np.nanpercentile(quiet, 90))
            loud = {i: v for i, v in got.items() if v[0] > bar}
            print(f"  {name:>4} sounds: something lands on {len(loud)} of "
                  f"{len(got)} serves; by chance it would be "
                  f"{round(0.1 * len(got))}")
            if len(loud) >= 5:
                v = np.array([speed_kmh(s, args.camera) for _, s in loud.values()])
                t = np.array([s for _, s in loud.values()])
                print(f"       {np.median(t):.2f} s after the strike "
                      f"(IQR {stats.iqr(t):.2f}), about {np.median(v):.0f} km/h "
                      f"(IQR {stats.iqr(v):.0f})")
            if args.serves:
                for i, (_, s) in sorted(loud.items()):
                    print(f"         serve {i:3}  {s:.2f} s  "
                          f"{speed_kmh(s, args.camera):.0f} km/h")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
