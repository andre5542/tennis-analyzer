#!/usr/bin/env python
"""Analyse a wall-hitting session: forehands, backhands and the odd serve.

Writes `output/<stem>/shots.csv`, a contact sheet per stroke type, a
checkpoint strip per shot, and `report.html`.

What this reports, and what it deliberately does not:

  **Contact point.** Height above the hip and reach past the front foot, both
  in torso lengths, per stroke. Side-on measures both directly. How far across
  the body the ball was is the depth axis and is not reported at all.

  **Checkpoint strips.** Backswing, contact and follow-through per shot, on
  the same crop, so shots of one type can be flicked through side by side.

  **Rhythm.** Counts, contact-to-contact intervals, and rally lengths.

  **Preparation timing was attempted and does not work on this footage**, so
  no number for it appears anywhere. The plan was bounce-to-contact and
  bounce-to-racket-back, which needs the bounce, which has to come from audio.
  The transients being found are not bounces. See `tennis/strokes.py` for why
  the audio on this clip is weak. A microphone nearer the player, or the ball
  tracked visually off the wall, would both fix it.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# `stats` aliased: `summarise`'s result is already called `stats` twice in
# this file, and a module shadowed by a local dict is a bug waiting for
# someone to move a line.
from tennis import audio, pose, provenance, sheets, strokes, videoio
from tennis import stats as statlib

ROOT = Path(__file__).parent

# Checkpoints extracted per shot, as offsets in seconds from contact. Unlike
# the serve pipeline these are not detected: a groundstroke has no equivalent
# of the trophy or the racket drop -- no pose that is unambiguous enough to
# search for -- so they are sampled at fixed phases instead. Backswing shares
# strokes.BACKSWING_S so the frame shown is the frame classification used.
CHECKPOINTS = (("backswing", -strokes.BACKSWING_S),
               ("contact", 0.0),
               ("follow_through", +0.33))

STRIP_LEAD, STRIP_TRAIL = 0.60, 0.60

# Fewest values that make a median and IQR mean anything. Same
# rule and same number as index.MIN_N.
MIN_N = 5


def analyse(info, track, transients, strengths=None
            ) -> tuple[list[strokes.Shot], int]:
    rally = strokes.Rally(track)
    shots = strokes.find_shots(rally)
    # Strengths let a dominant transient beat a merely nearer one; see
    # strokes.STRONGER_THAN_NEAREST.
    strokes.snap_to_audio(shots, transients, info.fps,
                          transient_strengths=strengths)
    wall = strokes.wall_direction(rally, shots)
    strokes.classify(rally, shots, wall)
    return rally, shots, wall


# The racket reaches about this far past the wrist, in torso lengths. A
# racket is 0.685 m and the torso unit here is nose-to-ankle over
# BODY_PER_TORSO, roughly 0.34 m on an adult, so the head sits about two
# torso lengths beyond the hand.
RACKET_TORSO = 2.0


def crop_for(rally, info, i, pad=3.2, frames=None
             ) -> tuple[int, int, int, int] | None:
    """A box that holds the whole swing, not just the body at one instant.

    `frames` is the range of track indices the box has to serve -- the strip
    runs a second either side of contact, and one box is used for all of it.
    Fitting to the contact frame alone put the box on the hip while the swing
    travelled out of it, so the racket path was cut off on the side the player
    was swinging towards.
    """
    t = rally.torso[i]
    cx, cy = rally.hip[i]
    if not (np.isfinite(t) and np.isfinite(cx) and np.isfinite(cy)):
        return None

    x0, y0 = cx - pad * t, cy - pad * t
    x1, y1 = cx + pad * t, cy + 2.4 * t

    # Widen to cover where the hands actually go, plus the racket they carry.
    if frames:
        n = rally.track.n_frames
        lo, hi = max(0, min(frames)), min(n, max(frames) + 1)
        # Both hands: the backhand is two-handed, so the off hand is on the
        # racket too and marks the same swing.
        hands = np.concatenate([rally.wrist[lo:hi], rally.other[lo:hi]])
        hx, hy = hands[:, 0], hands[:, 1]
        if np.isfinite(hx).any():
            m = RACKET_TORSO * t
            x0 = min(x0, float(np.nanmin(hx)) - m)
            x1 = max(x1, float(np.nanmax(hx)) + m)
            y0 = min(y0, float(np.nanmin(hy)) - m)
            y1 = max(y1, float(np.nanmax(hy)) + m)

    box = (max(0, int(x0)), max(0, int(y0)),
           min(info.width, int(x1)), min(info.height, int(y1)))
    if box[2] - box[0] < 60 or box[3] - box[1] < 60:
        return None
    return box


def summarise(shots) -> dict:
    """Per-stroke contact geometry, medians and IQRs."""
    out = {}
    for kind in (strokes.FOREHAND, strokes.BACKHAND, strokes.SERVE):
        group = [s for s in shots if s.kind == kind]
        if not group:
            continue
        row = {"n": len(group)}
        for key in ("contact_h", "contact_reach", "peak_speed"):
            v = sorted(getattr(s, key) for s in group
                       if np.isfinite(getattr(s, key)))
            if not v:
                continue
            # An IQR over four values is not a spread.
            row[key] = {"n": len(v), "median": float(np.median(v)),
                        "iqr": statlib.iqr(v) if len(v) >= MIN_N else None}
        out[kind] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--model", default="models/pose_landmarker_full.task")
    ap.add_argument("--no-frames", action="store_true",
                    help="skip the per-shot strips")
    args = ap.parse_args()

    if not args.video.exists():
        print(f"no such video: {args.video}", file=sys.stderr)
        return 1

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    cache = ROOT / "cache" / info.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    print(f"{info.path.name}   {info.width}x{info.height}  {info.fps:g} fps  "
          f"{info.duration:.0f}s")
    if not info.has_audio:
        print("  no audio: shots will be timed from pose alone, which lands "
              "late by a camera-dependent amount")

    pose_cache = cache / "pose.npz"
    if args.no_pose and pose_cache.exists():
        if not pose.current(pose_cache):
            print("  ! landmarks from an older version; run without --no-pose")
        track = pose.load(pose_cache)[0]
        print("  reusing cached landmarks")
    else:
        t0 = time.time()
        print(f"  pose over {info.n_frames} frames "
              f"(~{info.n_frames * 0.048 / 60:.1f} min)")
        track = pose.analyse_clip(
            info, args.model,
            progress=lambda i, n: print(f"\r    {i}/{n}", end="", flush=True))
        print(f"\r    done in {time.time() - t0:.0f}s   "
              f"detection {track.detection_rate:.2f}")
        pose.save([track], pose_cache)

    wav = cache / "audio.wav"
    if info.has_audio and not wav.exists():
        videoio.extract_audio(info, wav)
    transients = np.zeros(0)
    strengths = np.zeros(0)
    if wav.exists():
        ts, _ = audio.find_transients(wav, min_separation=0.08, percentile=93.0)
        transients = np.array([t.time for t in ts])
        strengths = np.array([t.strength for t in ts])

    rally, shots, wall = analyse(info, track, transients, strengths)
    kept = [s for s in shots if not s.rejected]

    print(f"\n  {len(kept)} shots kept, {len(shots) - len(kept)} rejected")
    reasons = {}
    for s in shots:
        if s.rejected:
            reasons[s.rejected.split("(")[0]] = \
                reasons.get(s.rejected.split("(")[0], 0) + 1
    for k, v in sorted(reasons.items()):
        print(f"    {k:16} {v}")

    counts = {k: sum(1 for s in kept if s.kind == k)
              for k in (strokes.FOREHAND, strokes.BACKHAND, strokes.SERVE)}
    print(f"  {counts[strokes.FOREHAND]} forehands, "
          f"{counts[strokes.BACKHAND]} backhands, "
          f"{counts[strokes.SERVE]} serves   (ball leaves toward image "
          f"{'right' if wall > 0 else 'left'})")

    unsure = [s for s in kept if not s.kind_agrees and s.kind != strokes.SERVE]
    n_gs = sum(1 for s in kept if s.kind != strokes.SERVE)
    if n_gs:
        print(f"  the two classifiers agree on {n_gs - len(unsure)}/{n_gs} "
              f"groundstrokes"
              + (f"; unsure: {', '.join('#%d' % s.index for s in unsure)}"
                 if unsure else ""))
    timed = sum(s.timed_by_audio for s in kept)
    print(f"  {timed}/{len(kept)} contacts timed by an audio transient; the "
          f"rest sit at peak wrist speed, which lands late")

    # ---- shots.csv -------------------------------------------------------
    with (out_dir / "shots.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shot", "frame", "time_s", "kind", "classifiers_agree",
                    "peak_speed_torso_s", "contact_height_torso",
                    "contact_reach_torso", "hands_apart_torso",
                    "backswing_x_torso", "timed_by_audio", "rejected"])
        for s in shots:
            w.writerow([s.index, s.contact, round(s.contact / info.fps, 2),
                        s.kind, int(s.kind_agrees), round(s.peak_speed, 1),
                        _r(s.contact_h), _r(s.contact_reach),
                        _r(s.hands_apart), _r(s.backswing_x),
                        int(s.timed_by_audio), s.rejected])
    print(f"\n  {out_dir / 'shots.csv'}")

    # ---- frames ----------------------------------------------------------
    per_kind: dict[str, list] = {}
    strips: dict[int, dict] = {}
    if not args.no_frames:
        frames_dir = out_dir / "frames"
        for s in kept:
            i = rally.index(s.contact)
            lead = int(round(STRIP_LEAD * info.fps))
            span = int(round((STRIP_LEAD + STRIP_TRAIL) * info.fps))
            box = crop_for(rally, info, i,
                           frames=range(i - lead, i - lead + span))
            if box is None:
                continue
            d = frames_dir / f"shot{s.index:03d}"
            for name, dt in CHECKPOINTS:
                f = s.contact + int(round(dt * info.fps))
                got = videoio.extract_frames(info, [f], d, prefix=f"{name}_",
                                             quality=3, crop=box)
                p = got.get(f)
                if p and name == "contact":
                    per_kind.setdefault(s.kind, []).append(
                        (p, f"#{s.index}  {s.kind}  f{f}"))
            n = span
            got = videoio.extract_range(info, s.contact - lead, n,
                                        d / "strip", prefix="f_", quality=4,
                                        crop=box)
            if got:
                strips[s.index] = {
                    "first": min(got),
                    "paths": [str(p.relative_to(out_dir))
                              for _, p in sorted(got.items())],
                    "contact": s.contact}

        sheet_dir = out_dir / "sheets"
        for kind, items in per_kind.items():
            sheets.contact_sheet(
                items, sheet_dir / f"{kind}.jpg", cols=6,
                title=f"{info.stem} - {kind} at contact ({len(items)})")
            print(f"  {sheet_dir / (kind + '.jpg')}")

    # ---- report ----------------------------------------------------------
    stats = summarise(kept)
    rh = strokes.rhythm(kept, info.fps)
    dest = _write_html(info, out_dir, kept, stats, rh, wall, strips, unsure)
    (out_dir / "summary.json").write_text(json.dumps({
        # Which code wrote this and when -- `index.py` reads the same
        # question off mtimes. See `tennis/provenance.py`.
        "provenance": provenance.stamp("wall-summary.json", "wall.py", out_dir),
        # kind is the pipeline, angle is where the ball came from. A ball
        # machine feeds a set ball and a wall returns what you gave it, so
        # rhythm and incoming pace are not comparable between them.
        "stem": info.stem, "angle": info.stem.split("_", 1)[0],
        "kind": "groundstroke",
        # Per session, so the front page can state this session's own
        # agreement rather than quoting one hardcoded number at every session
        # it ever shows.
        "n_groundstrokes": len([s for s in kept if s.kind != strokes.SERVE]),
        "n_unsure": len(unsure),
        "n_shots": len(kept), "counts": counts, "stats": stats,
        "report": f"{info.stem}/report.html"}, indent=1))
    print(f"\n  {dest}")
    print(f"  {refresh_index()}   (all sessions)")
    print(f"\n  check the contact frames against the ball itself with:"
          f"\n    {Path(sys.executable).name} checkhit.py {info.path}")
    return 0


def refresh_index() -> Path:
    """Rebuild the cross-session front page, the way `analyse.py` does.

    Failure is printed and not raised: the session's own report is already
    written by this point and is the thing that took the twelve minutes.
    """
    out = ROOT / "output" / "index.html"
    proc = subprocess.run([sys.executable, str(ROOT / "index.py")],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        print("  ! index.py failed; run it by hand\n"
              + "\n".join("    " + t for t in tail))
    return out


def _r(v):
    return "" if v is None or not np.isfinite(v) else round(float(v), 2)


LABELS = {"contact_h": ("contact height above the hip", "torso"),
          "contact_reach": ("reach past the front foot", "torso"),
          "peak_speed": ("peak hand speed", "torso/s")}


def _write_html(info, out_dir, shots, stats, rh, wall, strips, unsure) -> Path:
    rows = []
    for kind, row in stats.items():
        cells = []
        for key in ("contact_h", "contact_reach", "peak_speed"):
            m = row.get(key)
            if not m:
                cells.append("<td>-</td>")
                continue
            spread = (f"<span class='iqr'>&plusmn;{m['iqr']:.2f}</span>"
                      if m["iqr"] is not None else
                      "<span class='iqr'>too few for a spread</span>")
            cells.append(f"<td><b>{m['median']:+.2f}</b>{spread}"
                         f"<span class='n'>n={m['n']}</span></td>")
        rows.append(f"<tr><th>{html.escape(kind)}<span class='n'>"
                    f"{row['n']} shots</span></th>{''.join(cells)}</tr>")

    gaps = rh["gaps"]
    rhythm = ""
    if gaps.size:
        rhythm = (f"<p>Contact to contact within a rally: "
                  f"<b>{np.median(gaps):.2f} s</b> "
                  f"&plusmn;{np.percentile(gaps,75)-np.percentile(gaps,25):.2f} "
                  f"(n={gaps.size}). Rally lengths: "
                  f"{', '.join(str(x) for x in rh['rallies'])} shots. "
                  f"A gap over {rh['break_after_s']:.1f} s counts as fetching "
                  f"the ball rather than a shot interval.</p>")

    sheets_html = "".join(
        f"<figure><a href='sheets/{k}.jpg'><img src='sheets/{k}.jpg'></a>"
        f"<figcaption>{html.escape(k)} at contact</figcaption></figure>"
        for k in ("forehand", "backhand", "serve")
        if (out_dir / "sheets" / f"{k}.jpg").exists())

    warn = ""
    if unsure:
        warn = ("<p class='warn'>The two classifiers disagree on "
                + ", ".join(f"#{s.index}" for s in unsure) +
                ". Both are proxies for which side of the body the racket "
                "went back on, which is the depth axis and invisible to a "
                "side-on camera. Treat these as unlabelled.</p>")

    body = f"""<h1>{html.escape(info.stem)}</h1>
<p class="sub">{len(shots)} shots &middot; {info.duration:.0f} s &middot;
{info.fps:g} fps &middot; ball leaves toward image
{'right' if wall > 0 else 'left'}</p>

<h2>Contact point</h2>
<p class="sub">Median &plusmn; IQR, in torso lengths. Height is measured from
the hip, reach from the front foot toward the wall. Both lie in the image
plane, which is why they are here; how far across the body the ball was is
depth, and is not measurable from this camera.</p>
<table><thead><tr><th></th>
<th>height<span class='u'>torso</span></th>
<th>reach<span class='u'>torso</span></th>
<th>hand speed<span class='u'>torso/s</span></th>
</tr></thead><tbody>{''.join(rows)}</tbody></table>
{warn}

<h2>Rhythm</h2>
{rhythm}

<h2>Contact frames</h2>
<div class="sheets">{sheets_html}</div>

<h2>Shot by shot</h2>
<p class="sub">&larr; and &rarr; step frames, or drag the slider.
<b>&darr;/&uarr;</b> (or <b>j</b>/<b>k</b>, or <b>n</b>/<b>p</b>) jump to the
next and previous shot, landing on its contact frame. Each strip runs
{STRIP_LEAD:g} s either side of contact.</p>
<div id="picker"></div>
<div id="viewer"></div>
"""
    doc = _PAGE.replace("__BODY__", body).replace(
        "__DATA__", json.dumps({"strips": strips, "fps": info.fps,
                                "shots": [{"n": s.index, "kind": s.kind,
                                           "agree": s.kind_agrees}
                                          for s in shots]}))
    dest = out_dir / "report.html"
    dest.write_text(doc)
    return dest


_PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>wall session</title>
<style>
:root { color-scheme: light dark; }
body { font: 15px/1.55 system-ui, sans-serif; margin: 0 auto; padding: 24px;
       max-width: 1000px; }
h1 { margin: 0 0 2px; font-size: 22px; }
h2 { margin: 30px 0 8px; font-size: 16px; border-bottom: 1px solid #8883;
     padding-bottom: 4px; }
.sub { opacity: .7; font-size: 13px; margin: 2px 0 10px; }
.warn { border-left: 3px solid #d9534f; padding-left: 10px; font-size: 13px; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: right; padding: 7px 10px; border-bottom: 1px solid #8882;
         font-variant-numeric: tabular-nums; }
thead th { font-size: 12px; opacity: .7; font-weight: 500; }
tbody th { text-align: left; font-weight: 600; }
.u, .n, .iqr { font-size: 11px; opacity: .6; margin-left: 6px;
               font-weight: 400; }
.n { display: block; margin: 0; }
.sheets figure { margin: 0 0 18px; }
.sheets img { width: 100%; border-radius: 6px; }
figcaption { font-size: 12px; opacity: .7; margin-top: 4px; }
#picker { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 12px; }
#picker button { font: inherit; font-size: 12px; padding: 3px 9px;
                 border-radius: 5px; border: 1px solid #8886; cursor: pointer;
                 background: transparent; color: inherit; }
#picker button.on { border-color: #2e9e5b; color: #2e9e5b; font-weight: 600; }
#picker button.unsure { border-style: dashed; }
.frame { position: relative; line-height: 0; }
.frame img { width: 100%; height: auto; border-radius: 6px; display: block; }
#viewer input { width: 100%; margin: 10px 0 2px; }
.fno { font-size: 12px; opacity: .8; }
</style>
__BODY__
<script>
const D = __DATA__;
let cur = null;
const picker = document.getElementById("picker");
const viewer = document.getElementById("viewer");

// The shots that actually have a strip, in time order. Everything that steps
// between shots walks this rather than D.shots, because a shot whose crop box
// could not be built has no strip and opening it would blank the viewer.
const order = [];

for (const s of D.shots) {
  if (!D.strips[s.n]) continue;
  const b = document.createElement("button");
  b.textContent = "#" + s.n + " " + s.kind.slice(0, 4);
  b.className = s.agree ? "" : "unsure";
  b.onclick = () => open_(s.n);
  b.id = "b" + s.n;
  picker.appendChild(b);
  order.push(s.n);
}

// Step to the next or previous shot. A session can run to hundreds of shots and
// the picker has a button for each, so scrolling to find the next one is most of the
// work of reviewing; this is the whole point of the key.
function step(d) {
  if (!order.length) return;
  const i = order.indexOf(cur);
  let j = i < 0 ? 0 : i + d;
  if (j < 0) j = 0;
  if (j > order.length - 1) j = order.length - 1;
  open_(order[j]);
}

function open_(n) {
  const st = D.strips[n];
  if (!st) return;
  const was = cur === null ? null : document.getElementById("b" + cur);
  if (was) was.classList.remove("on");
  cur = n;
  const btn = document.getElementById("b" + n);
  if (btn) {
    btn.classList.add("on");
    // Otherwise stepping past the visible rows leaves the highlight offscreen
    // and the picker stops telling you where you are.
    if (btn.scrollIntoView) {
      btn.scrollIntoView({block: "nearest", inline: "nearest"});
    }
  }
  const at = st.contact - st.first;
  viewer.innerHTML =
    '<div class="frame"><img id="im"></div>' +
    '<input id="sl" type="range" min="0" max="' + (st.paths.length - 1) +
    '" value="' + at + '">' +
    '<div class="fno"><span id="fn"></span></div>';
  const im = document.getElementById("im"), sl = document.getElementById("sl");
  const upd = () => {
    const i = +sl.value;
    im.src = st.paths[i];
    document.getElementById("fn").textContent =
      "frame " + (st.first + i) + "   " +
      ((st.first + i - st.contact) / D.fps).toFixed(2) + " s from contact";
  };
  sl.oninput = upd;
  upd();
}

document.onkeydown = e => {
  // Shot stepping is tested first and does not require a viewer, so it still
  // works before anything has been opened. The frame keys below return early
  // when there is no scrubber, and putting these after that guard is exactly
  // the "guard clause made three handlers unreachable" bug test_report_js.py
  // was written for.
  if (e.key === "ArrowDown" || e.key === "j" || e.key === "n") {
    step(1); e.preventDefault(); return;
  }
  if (e.key === "ArrowUp" || e.key === "k" || e.key === "p") {
    step(-1); e.preventDefault(); return;
  }
  if (cur === null) return;
  const sl = document.getElementById("sl");
  if (!sl) return;
  if (e.key === "ArrowLeft") { sl.value = +sl.value - 1; sl.oninput(); }
  else if (e.key === "ArrowRight") { sl.value = +sl.value + 1; sl.oninput(); }
  else return;
  e.preventDefault();
};

if (D.shots.length) {
  const first = D.shots.find(s => D.strips[s.n]);
  if (first) open_(first.n);
}
</script>
"""


if __name__ == "__main__":
    raise SystemExit(main())
