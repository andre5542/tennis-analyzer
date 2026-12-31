#!/usr/bin/env python
"""Is the camera pointed where a serve actually happens?

The failure this catches is silent. A session framed too low loses its toss
data entirely -- `toss.py` reports arcs that will not fit, never "your toss
left the frame" -- and every other metric still looks fine, so nothing
complains.

The geometry is fixed and small:

    a serve spans ~8.8 torso lengths, feet to toss apex
    the body is 4.61 of them

So a bit over half the frame has to be empty sky above your head,
which is the reverse of the intuition.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tennis import events, pose, videoio

ROOT = Path(__file__).parent

SPAN_TORSO = 8.8

# Nose-to-ankle in torso lengths, for turning a torso measurement into a body.
BODY_PER_TORSO = 4.61

# Where the feet should sit, as a fraction of frame height.
FEET_TARGET = 0.85


def _serve_geometry(stem: str) -> dict:
    """Per-session framing numbers, measured at each serve's own trophy frame."""
    info = videoio.probe(ROOT / "data" / f"{stem}.mp4")
    out_dir = ROOT / "output" / stem
    npz = ROOT / "cache" / stem / "pose.npz"
    if not npz.exists() or not (out_dir / "serves.csv").exists():
        return {}

    tracks = pose.load(npz)
    rows = {int(r["index"]): r
            for r in csv.DictReader(open(out_dir / "serves.csv"))}
    clock = events.clock_for(out_dir, info.fps)

    feet, torsos, noses, wrists, frames, mids = [], [], [], [], [], []
    for tr in tracks:
        if tr.serve_index not in rows:
            continue
        ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                           right_handed=True, audio_offset=0)
        if ev.rejected or "trophy" not in ev.frames:
            continue
        with np.errstate(all="ignore"):
            t = np.nanmedian(tr.torso_length())
        if not np.isfinite(t) or t <= 1:
            continue
        j = ev.frames["trophy"] - tr.start_frame
        if not (0 <= j < tr.n_frames):
            continue
        a = np.nanmean(tr.xy[j, [pose.L_ANKLE, pose.R_ANKLE], 1])
        n = tr.xy[j, pose.NOSE, 1]
        if not (np.isfinite(a) and np.isfinite(n)):
            continue
        feet.append(float(a))
        noses.append(float(n))
        torsos.append(float(t))
        frames.append(ev.frames["trophy"])
        mid = np.nanmean(tr.xy[j, [pose.L_SHOULDER, pose.R_SHOULDER,
                                   pose.L_HIP, pose.R_HIP], 0])
        if np.isfinite(mid):
            mids.append(float(mid))
        if "contact" in ev.frames:
            k = ev.frames["contact"] - tr.start_frame
            if 0 <= k < tr.n_frames:
                w = tr.xy[k, pose.R_WRIST, 1]
                if np.isfinite(w):
                    wrists.append(float(w))

    if not feet:
        return {}

    tossf = out_dir / "toss.csv"
    ok = tot = 0
    if tossf.exists():
        rs = list(csv.DictReader(open(tossf)))
        tot = len(rs)
        ok = sum(1 for r in rs if not r["rejected"])

    torso = float(np.median(torsos))
    foot = float(np.median(feet))
    return {
        "info": info, "torso": torso, "feet": foot,
        "nose": float(np.median(noses)),
        "wrist": float(np.median(wrists)) if wrists else float("nan"),
        "frames": frames, "feet_all": feet, "torsos": torsos,
        "toss_ok": ok, "toss_total": tot, "n": len(feet),
        "mid": float(np.median(mids)) if mids else float("nan"),
        # How much frame there is above the feet, against how much is needed.
        "have": foot / torso,
        "need": SPAN_TORSO,
        "sky": (foot - (float(np.median(noses)) - 0)) / torso,
    }


def _table(stems: list[str]) -> None:
    print(f"{'session':<22} {'torso':>6} {'feet':>10} {'above feet':>11} "
          f"{'verdict':>9} {'centred':>9}   toss")
    offaxis = []
    for stem in stems:
        g = _serve_geometry(stem)
        if not g:
            continue
        info = g["info"]
        pct = 100 * g["feet"] / info.height
        short = g["need"] - g["have"]
        verdict = "OK" if short <= 0 else f"-{short:.1f} tor"
        toss = (f"{g['toss_ok']}/{g['toss_total']}" if g["toss_total"]
                else "not run")
        # Only the rear camera cares about being centred: its whole job is the
        # left/right axis, and an off-axis camera leaks depth into it.
        xp = 100 * g["mid"] / info.width
        if info.angle == "rear":
            cen = f"{xp:>3.0f}%" + ("" if 40 <= xp <= 60 else " !")
            if not 40 <= xp <= 60:
                offaxis.append(stem)
        else:
            cen = "n/a"
        print(f"{stem:<22} {g['torso']:>6.1f} {g['feet']:>6.0f} ({pct:>3.0f}%) "
              f"{g['have']:>8.1f} tor {verdict:>9} {cen:>9}   {toss}")
    print(f"\n  a serve needs {SPAN_TORSO} torso above the feet "
          f"(median 7.9, p90 {SPAN_TORSO}, n=59)")
    print(f"  aim so the feet land near {FEET_TARGET:.0%} of frame height")
    if offaxis:
        print("\n  rear camera not centred on the player: "
              + ", ".join(offaxis))
        print("  it belongs straight back from where you stand, not behind the")
        print("  centre mark -- off-axis leaks toss depth into the left/right")
        print("  reading, the one axis a rear camera exists to measure.")
        print("  Being centred is necessary, not sufficient: a camera aimed at")
        print("  you from the side also centres you. See FILMING.md.")


def _diagram(stems: list[str], dest: Path) -> Path:
    """Draw the framing target on a real frame from each session."""
    import cv2

    PANEL_H = 700
    panels = []
    for stem in stems:
        g = _serve_geometry(stem)
        if not g:
            continue
        info = g["info"]
        # A typical serve: the one whose feet sit nearest the session median.
        i = int(np.argmin(np.abs(np.array(g["feet_all"]) - g["feet"])))
        frame_no = g["frames"][i]
        work = ROOT / "cache" / stem / "_framing"
        got = videoio.extract_range(info, frame_no, 1, work)
        if not got:
            continue
        img = cv2.imread(str(list(got.values())[0]))
        if img is None:
            continue

        h, w = img.shape[:2]
        torso, foot = g["torsos"][i], g["feet_all"][i]
        head = foot - BODY_PER_TORSO * torso
        apex = foot - SPAN_TORSO * torso          # where the toss tops out
        target_foot = FEET_TARGET * h             # where the feet belong

        ov = img.copy()
        # The band a serve occupies: feet up to the toss apex.
        cv2.rectangle(ov, (0, int(max(apex, 0))), (w, int(foot)),
                      (80, 200, 90), -1)
        img = cv2.addWeighted(ov, 0.14, img, 0.86, 0)

        def line(y, colour, text, dashed=False, thick=3, label_y=None):
            y = int(y)
            if 0 <= y < h:
                if dashed:
                    for x in range(0, w, 46):
                        cv2.line(img, (x, y), (x + 26, y), colour, thick)
                else:
                    cv2.line(img, (0, y), (w, y), colour, thick)
            # Labels sit above their line, but never off the top of the frame
            # -- the off-frame apex label is the one that needs saying most.
            yt = min(max(y - 12, 40), h - 12) if label_y is None else label_y
            cv2.putText(img, text, (16, yt), cv2.FONT_HERSHEY_SIMPLEX,
                        0.95, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(img, text, (16, yt), cv2.FONT_HERSHEY_SIMPLEX,
                        0.95, colour, 2, cv2.LINE_AA)

        line(foot, (60, 220, 90), "feet now")
        line(head, (200, 200, 200), "head", dashed=True, thick=2)

        if apex < 0:
            # The toss tops out above the frame. Say so at the edge, with an
            # arrow going off it -- the honest picture of what was lost.
            cv2.arrowedLine(img, (int(w * 0.52), 150), (int(w * 0.52), 12),
                            (40, 60, 240), 6, tipLength=0.45)
            line(6, (40, 60, 240),
                 f"toss apex {abs(apex)/torso:.1f} torso OFF FRAME",
                 thick=4, label_y=52)
        else:
            line(apex, (40, 160, 240), "toss apex (fits)", dashed=True)

        # The target: where the feet should be, and the move to get there.
        if abs(target_foot - foot) > 0.4 * torso:
            line(target_foot, (255, 190, 40), "feet should be here",
                 dashed=True)
            cv2.arrowedLine(img, (int(w * 0.80), int(foot)),
                            (int(w * 0.80), int(target_foot)),
                            (255, 190, 40), 6, tipLength=0.14)

        scale = PANEL_H / h
        img = cv2.resize(img, (int(w * scale), PANEL_H))
        cap = (f"{stem}   torso {torso:.0f}px   {g['have']:.1f} torso above "
               f"feet (need {SPAN_TORSO})   toss {g['toss_ok']}/{g['toss_total']}")
        strip = np.full((54, img.shape[1], 3), 22, np.uint8)
        cv2.putText(strip, cap, (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (240, 240, 240), 1, cv2.LINE_AA)
        panels.append(np.vstack([img, strip]))

    if not panels:
        raise SystemExit("no panels could be drawn")
    width = max(p.shape[1] for p in panels)
    panels = [np.hstack([p, np.full((p.shape[0], width - p.shape[1], 3), 22,
                                    np.uint8)]) for p in panels]
    sheet = np.hstack(panels) if len(panels) > 1 else panels[0]
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagram", nargs="*", default=None,
                    help="render the framing target on a frame per session")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "output" / "review" / "framing.jpg")
    args = ap.parse_args()

    stems = sorted(p.stem for p in (ROOT / "data").glob("*.mp4")
                   if (ROOT / "cache" / p.stem / "pose.npz").exists())
    if args.diagram is None:
        _table([s for s in stems if s.split("_")[0] in ("side", "rear")])
        return 0
    print(_diagram(args.diagram or stems, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
