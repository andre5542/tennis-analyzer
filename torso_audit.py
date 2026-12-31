#!/usr/bin/env python
"""How much the torso fix would move, session by session, before anyone decides.

    .venv/bin/python torso_audit.py            # every cache/*/pose.npz
    .venv/bin/python torso_audit.py side_2030  # only stems containing this

`PoseTrack.torso_length` and `body_height` go through `pose._nanmean`, which
averages each landmark's x with its own y (CLAUDE.md). Fixing it is a
comparability break: every torso-normalised number moves and gates flip. This
reports, without writing anything:

- the legacy torso and body height as a fraction of the true ones, per
  session (median and IQR over tracks);
- how many serves `events.detect` accepts with each, and which flip, using
  each session's own offset.txt and serves.csv where they exist. The two
  gates denominated in torsos are converted with the torso
  (`events.gate_unit`), so a flip is a serve the fix reads differently and
  not the gate having moved.

It changes no published output. The flag that makes the pipeline use the true
values is TENNIS_TRUE_TORSO=1 (see tennis/pose.py).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from tennis import events, pose

ROOT = Path(__file__).parent


def ratios(tr: pose.PoseTrack) -> tuple[float, float]:
    """(legacy torso / true torso, legacy body height / true body height)."""
    xy = tr.xy
    with np.errstate(invalid="ignore"):
        legacy_sh = pose._nanmean(xy[:, [pose.L_SHOULDER, pose.R_SHOULDER]])
        legacy_hp = pose._nanmean(xy[:, [pose.L_HIP, pose.R_HIP]])
        legacy_an = pose._nanmean(xy[:, [pose.L_ANKLE, pose.R_ANKLE]])
        true_sh = pose._true_nanmean(xy[:, [pose.L_SHOULDER, pose.R_SHOULDER]])
        true_hp = pose._true_nanmean(xy[:, [pose.L_HIP, pose.R_HIP]])
        true_an = pose._true_nanmean(xy[:, [pose.L_ANKLE, pose.R_ANKLE]])
        lt = np.nanmedian(np.linalg.norm(legacy_sh - legacy_hp, axis=1))
        tt = np.nanmedian(np.linalg.norm(true_sh - true_hp, axis=1))
        lb = np.nanmedian(np.abs(legacy_an[:, 1] - xy[:, pose.NOSE, 1]))
        tb = np.nanmedian(np.abs(true_an[:, 1] - xy[:, pose.NOSE, 1]))
    return float(lt / tt) if tt > 1 else np.nan, float(lb / tb) if tb > 1 else np.nan


def accepted(tracks, rows, clock, true_torso: bool) -> dict[int, str]:
    pose.TRUE_TORSO = true_torso
    try:
        out = {}
        for tr in tracks:
            if tr.serve_index not in rows:
                continue
            ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                               audio_offset=0)
            out[tr.serve_index] = ev.rejected
        return out
    finally:
        pose.TRUE_TORSO = False


def main(argv: list[str]) -> int:
    want = argv[1] if len(argv) > 1 else ""
    caches = sorted(p for p in (ROOT / "cache").glob("*/pose.npz")
                    if want in p.parent.name)
    if not caches:
        print("no cache/*/pose.npz here; run pass2.py on a session first")
        return 0
    print(f"{'session':28} {'tracks':>6} {'torso':>12} {'height':>12} "
          f"{'kept legacy':>11} {'kept true':>9}  flips")
    for npz in caches:
        stem = npz.parent.name
        tracks = pose.load(npz)
        r = np.array([ratios(t) for t in tracks], float)
        q = lambda c: (f"{np.nanmedian(c):.2f} "
                       f"({np.nanpercentile(c, 25):.2f}-{np.nanpercentile(c, 75):.2f})"
                       if np.isfinite(c).any() else "n/a")
        line = f"{stem:28} {len(tracks):6d} {q(r[:, 0]):>12} {q(r[:, 1]):>12}"
        sv = ROOT / "output" / stem / "serves.csv"
        if sv.exists():
            rows = {int(x["index"]): x for x in csv.DictReader(sv.open())}
            clock = events.clock_for(ROOT / "output" / stem, tracks[0].fps)
            a = accepted(tracks, rows, clock, False)
            b = accepted(tracks, rows, clock, True)
            flips = [f"#{k}:{a[k] or 'kept'}->{b[k] or 'kept'}"
                     for k in sorted(a) if bool(a[k]) != bool(b.get(k))]
            line += (f" {sum(not v for v in a.values()):11d}"
                     f" {sum(not v for v in b.values()):9d}  {' '.join(flips)}")
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
