#!/usr/bin/env python
"""Public footage anyone can run the pipeline on, and a way to vet more of it.

The pipeline was built on one player's own recordings, which cannot ship with
the repo. Without footage nobody else -- and no CI job -- can run it past the
synthetic tests. This module keeps a list of freely licensed serve clips from
stock sites, downloads them on demand, and says what each one actually is
before anything gets built on it.

    python samples.py list                    # what is known, and its status
    python samples.py fetch                   # vetted clips -> data/<angle>_sample-*.mp4
    python samples.py fetch --candidates      # every candidate -> data/samples-raw/
    python samples.py probe data/samples-raw/*.mp4   # what is in each clip

Nothing downloaded here is committed: data/ and every media extension are in
.gitignore. The stock licences allow use but not redistribution of the raw
clip, which is the other reason they are fetched, not vendored.

Why `probe` exists: a stock site's title says "man serving tennis ball" and
nothing about where the camera was, and the camera angle decides which
measurements mean anything (CLAUDE.md, "one camera gives two of three axes").
So the angle is read off the pose, not the caption, and a clip is only
promoted to `angle=` in SAMPLES once someone has also looked at its sheet.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RAW = DATA / "samples-raw"
SHEETS = ROOT / "output" / "samples"
MODEL = ROOT / "models" / "pose_landmarker_full.task"

# Stock sites refuse urllib's default agent outright.
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) tennis-analysis-samples"
# Every clip is brought down to this height. A 4K stock original costs four
# times the decode for no gain: pose runs inside a crop of the player anyway.
MAX_HEIGHT = 1080


@dataclass(frozen=True)
class Sample:
    id: str
    title: str
    page: str
    url: str
    licence: str
    # None until probed AND looked at. Only vetted clips are fetched by
    # default, and the value becomes the filename prefix the pipeline reads.
    angle: str | None = None
    note: str = ""
    # Serves a person counted on the clip. `check` fails below this.
    expect_serves: int = 0
    # The last picture before each strike, read off the pictures by a person:
    # the ball is struck between this one and the next. For `timing`.
    struck_after: tuple[int, ...] = ()


PEXELS = "Pexels License (free to use, no attribution required; raw clips may not be resold or redistributed)"
MIXKIT = "Mixkit Stock Video Free License (free to use; raw clips may not be redistributed)"


def _pexels(vid: int, slug: str, title: str, **kw) -> Sample:
    return Sample(id=f"pexels-{vid}", title=title,
                  page=f"https://www.pexels.com/video/{slug}-{vid}/",
                  url=f"https://www.pexels.com/download/video/{vid}/",
                  licence=PEXELS, **kw)


def _mixkit(vid: int, slug: str, title: str, **kw) -> Sample:
    return Sample(id=f"mixkit-{vid}", title=title,
                  page=f"https://mixkit.co/free-stock-video/{slug}-{vid}/",
                  url=f"https://assets.mixkit.co/videos/{vid}/{vid}-720.mp4",
                  licence=MIXKIT, **kw)


# Found by searching both sites for serves. Every one of them is silent --
# stock sites strip the audio -- which is why pass 1 can find serves from pose.
#
# Each verdict below was read off the probe numbers AND the frame strip. Still
# unvetted: the 103407xx clips (one studio-lit player) and 4902153, 4902771,
# 10340706, 10340710, 10340712 and mixkit 878, all front-on or turned by the
# probe's reading -- worth a look, not worth fetching by default.
SAMPLES: list[Sample] = [
    _pexels(4902773, "a-tennis-player-serving-the-ball", "A tennis player serving the ball",
            note="front, filmed from across the net"),
    _pexels(4902771, "a-tennis-player-serving-the-ball", "A tennis player serving the ball"),
    _pexels(4902146, "a-tennis-player-serving-from-the-baseline", "A tennis player serving from the baseline",
            note="side, but only bounces the ball; pass 2 rightly finds no serve"),
    _pexels(4902143, "a-tennis-player-serving-the-ball", "A tennis player serving the ball",
            note="side, low angle; ends as the swing starts, so no contact"),
    _pexels(4902165, "a-man-practicing-his-serving-game-in-tennis", "A man practicing his serving game in tennis",
            note="front, player small and far across the net"),
    _pexels(4902163, "a-tennis-player-practicing-his-serve", "A tennis player practicing his serve",
            note="front, through a fence"),
    _pexels(4902161, "a-tennis-player-practicing-his-serving-game", "A tennis player practicing his serving game",
            angle="rear", expect_serves=1, struck_after=(57, 120, 185),
            note="three serves, all found at contact; pass 2 withholds two at "
                 "wrist visibility 0.69 and 0.70 against the 0.75 gate, which "
                 "is the gate doing its job from behind -- do not retune it "
                 "for this clip (CLAUDE.md); slowed with near-duplicate "
                 "frames, so its gravity scale is meaningless"),
    _pexels(4902153, "a-tennis-player-practicing-his-serving-game", "A tennis player practicing his serving game",
            struck_after=(242,), note="front, the whole toss in the picture"),
    _pexels(4902145, "a-tennis-player-practicing-his-serve", "A tennis player practicing his serve",
            struck_after=(0,), note="side, upright, the whole toss in the picture"),
    _pexels(4902139, "a-tennis-player-practicing-his-serve", "A tennis player practicing his serve",
            angle="side", expect_serves=1, struck_after=(237,),
            note="wide, fixed camera, one full serve; contact lands at full "
                 "extension; the toss leaves the top of the frame, so no "
                 "height and no metres"),
    _pexels(10340712, "man-serving-tennis-ball", "Man serving tennis ball"),
    _pexels(10340710, "man-serving-tennis-ball", "Man serving tennis ball"),
    _pexels(10340707, "man-serving-tennis-ball", "Man serving tennis ball",
            note="studio, waist up, facing the lens"),
    _pexels(10340706, "man-serving-ball-in-tennis", "Man serving ball in tennis"),
    _mixkit(873, "tennis-player-serving", "Tennis player serving",
            note="side-ish but hand-held and close, body cut off; not usable"),
    _mixkit(878, "man-serving-tennis-ball", "Man serving tennis ball"),
    _mixkit(23025, "man-doing-a-tennis-serving", "Man doing a tennis serving",
            note="close behind from ground level, body cut off"),
]


def by_id(sample_id: str) -> Sample:
    for s in SAMPLES:
        if s.id == sample_id:
            return s
    raise KeyError(sample_id)


# ---------------------------------------------------------------- fetching

def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        kind = resp.headers.get("Content-Type", "")
        # A stock site that wants a login or a captcha answers 200 with HTML.
        # Saving that as .mp4 makes ffprobe fail later with a worse message.
        if not kind.startswith("video/") and "octet-stream" not in kind:
            raise ValueError(f"expected a video, got {kind or 'no content type'}")
        with open(dest, "wb") as f:
            shutil.copyfileobj(resp, f)


def _normalise(src: Path, dest: Path) -> None:
    """Re-encode to at most MAX_HEIGHT, keeping the audio track untouched.

    The audio is copied, not re-encoded: serves are found from it, and a
    second lossy pass is one more thing that could move a transient.
    """
    scale = f"scale=-2:'min({MAX_HEIGHT},ih)'"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-vf", scale, "-c:v", "libx264", "-crf", "18",
                    "-preset", "veryfast", "-c:a", "copy", str(dest)],
                   check=True)


def target_path(sample: Sample, raw: bool) -> Path:
    if raw or sample.angle is None:
        return RAW / f"{sample.id}.mp4"
    return DATA / f"{sample.angle}_sample-{sample.id}.mp4"


def fetch(samples: list[Sample], raw: bool) -> int:
    failed = 0
    for s in samples:
        dest = target_path(s, raw)
        if dest.exists():
            print(f"  [have] {dest.relative_to(ROOT)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [get ] {s.id}  {s.title}", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / "src.mp4"
            try:
                _download(s.url, tmp_file)
                _normalise(tmp_file, dest)
            except Exception as e:  # one dead link must not stop the rest
                failed += 1
                print(f"         FAILED: {e}")
                continue
        print(f"         -> {dest.relative_to(ROOT)}")
    _write_credits(samples)
    return failed


def _write_credits(samples: list[Sample]) -> None:
    """Where each clip came from, next to the clips, for anyone who asks."""
    lines = ["# Sample footage sources", ""]
    for s in samples:
        lines.append(f"- {s.id}: {s.title}. {s.page} ({s.licence})")
    DATA.mkdir(exist_ok=True)
    (DATA / "SAMPLES-CREDITS.md").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- probing

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
L_WR, R_WR, L_ANK, R_ANK, NOSE = 15, 16, 27, 28, 0

# Shoulder width over true torso length. The bands leave the
# turned-for-the-serve middle as "unclear" rather than guessing.
SIDE_MAX_WIDTH = 0.35
SQUARE_MIN_WIDTH = 0.55
# Frames of wrist-above-nose that count as one overhead swing, and the quiet
# that separates two. A tossing arm alone is up for ~0.3 s; a serve's hitting
# arm goes up again straight after, so the two merge into one event.
OVERHEAD_MIN_S = 0.10
OVERHEAD_GAP_S = 0.50


def describe_track(xy: np.ndarray, vis: np.ndarray, fps: float,
                   frame_h: int) -> dict:
    """Plain numbers about one clip's pose track, for guessing the angle.

    `xy` is (T, 33, 2) pixels with NaN where nothing was detected, `vis`
    (T, 33). Uses the true shoulder-to-hip distance, NOT
    `PoseTrack.torso_length` (CLAUDE.md: "that is not a torso").
    """
    found = np.isfinite(xy[:, NOSE, 0])
    out: dict = {"frames": int(len(xy)), "detected": float(found.mean()) if len(xy) else 0.0}
    if found.sum() < 3:
        out["guess"] = "no-player"
        return out
    p = xy[found]
    v = vis[found]
    sh_mid = (p[:, L_SH] + p[:, R_SH]) / 2
    hip_mid = (p[:, L_HIP] + p[:, R_HIP]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
    ok = torso > 1
    width = np.abs(p[ok, L_SH, 0] - p[ok, R_SH, 0]) / torso[ok]
    # In image coordinates a person facing the lens has their left shoulder
    # on the right of the picture. MediaPipe labels sides from the body, so
    # the sign of L-R says which way they face whenever the shoulders are
    # spread enough for it to mean anything.
    spread = width > SQUARE_MIN_WIDTH / 2
    facing = np.sign(p[ok, L_SH, 0] - p[ok, R_SH, 0])[spread]
    ankles = np.nanmax(p[:, [L_ANK, R_ANK], 1], axis=1)
    height = (ankles - p[:, NOSE, 1]) / frame_h

    out.update({
        "shoulder_width": float(np.median(width)) if width.size else float("nan"),
        "facing_lens": float((facing > 0).mean()) if facing.size else float("nan"),
        "nose_visibility": float(np.median(v[:, NOSE])),
        "body_height": float(np.nanmedian(height)),
        "overhead_swings": overhead_swings(xy, fps),
    })
    out["guess"] = guess_angle(out)
    return out


def overhead_swings(xy: np.ndarray, fps: float) -> int:
    """How many separate times a wrist went above the nose.

    The cheap ground truth CLAUDE.md describes for "was there a serve here":
    it uses neither audio nor serve windows. It also fires on a hand reaching
    for the camera, so it is a count to check against the sheet, not a label.
    """
    wrist_y = np.fmin(xy[:, L_WR, 1], xy[:, R_WR, 1])
    with np.errstate(invalid="ignore"):
        up = wrist_y < xy[:, NOSE, 1]
    min_len = max(1, int(round(OVERHEAD_MIN_S * fps)))
    gap = max(1, int(round(OVERHEAD_GAP_S * fps)))
    swings, run, quiet, counted = 0, 0, gap, False
    for u in up:
        if u:
            if quiet >= gap:
                run, counted = 0, False
            quiet = 0
            run += 1
            if run >= min_len and not counted:
                swings += 1
                counted = True
        else:
            quiet += 1
    return swings


def guess_angle(d: dict) -> str:
    """'side', 'rear', 'front' or 'unclear', from describe_track's numbers."""
    w = d.get("shoulder_width", float("nan"))
    if not np.isfinite(w):
        return "unclear"
    if w <= SIDE_MAX_WIDTH:
        return "side"
    if w >= SQUARE_MIN_WIDTH:
        f = d.get("facing_lens", float("nan"))
        if np.isfinite(f) and f >= 0.8:
            return "front"
        if np.isfinite(f) and f <= 0.2:
            return "rear"
    return "unclear"


def _audio_summary(info) -> dict:
    if not info.has_audio:
        return {"audio": False}
    from tennis import audio, videoio
    with tempfile.TemporaryDirectory() as tmp:
        wav = videoio.extract_audio(info, Path(tmp) / "a.wav")
        try:
            transients, diag = audio.find_transients(wav)
        except Exception as e:
            return {"audio": True, "audio_error": str(e)}
        import soundfile as sf
        x, _ = sf.read(str(wav), dtype="float32")
    peak = float(np.abs(x).max()) if x.size else 0.0
    return {"audio": True,
            "audio_peak_dbfs": round(20 * np.log10(peak + 1e-9), 1),
            "transients": len(transients),
            "strong_transients": sum(t.strength > 0.5 for t in transients)}


def _sheet(info, dest: Path, n: int = 8) -> None:
    """A strip of evenly spaced frames, so a human can check the guess."""
    from tennis import videoio
    # Stop short of the last frame: a seek to it can land past the end and
    # write nothing, without ffmpeg reporting an error.
    picks = np.linspace(0, max(0, info.n_frames - 3), n).astype(int).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        paths = videoio.extract_frames(info, sorted(set(picks)), Path(tmp))
        from PIL import Image
        thumbs = []
        for pth in paths.values():
            if not pth.exists():
                continue
            im = Image.open(pth)
            im.thumbnail((360, 360))
            thumbs.append(im.copy())
    if not thumbs:
        return
    w = sum(t.width for t in thumbs)
    h = max(t.height for t in thumbs)
    strip = Image.new("RGB", (w, h))
    x = 0
    for t in thumbs:
        strip.paste(t, (x, 0))
        x += t.width
    dest.parent.mkdir(parents=True, exist_ok=True)
    strip.save(dest, quality=85)


def probe(paths: list[Path], sheets: bool) -> list[dict]:
    from tennis import pose, videoio
    if not MODEL.exists():
        sys.exit(f"pose model missing: {MODEL} (run setup.sh)")
    rows = []
    for path in paths:
        info = videoio.probe(path)
        row = {"clip": path.name, "size": f"{info.width}x{info.height}",
               "fps": round(info.fps, 2), "seconds": round(info.duration, 1)}
        row.update(_audio_summary(info))
        try:
            track = pose.analyse_clip(info, MODEL)
            row.update(describe_track(track.xy, track.visibility,
                                      info.fps, info.height))
        except ValueError as e:
            row.update({"guess": "no-player", "pose_error": str(e)})
        if sheets:
            _sheet(info, SHEETS / f"{path.stem}.jpg")
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def print_table(rows: list[dict]) -> None:
    cols = ["clip", "guess", "size", "fps", "seconds", "audio",
            "strong_transients", "overhead_swings", "shoulder_width",
            "facing_lens", "body_height", "detected"]
    print()
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(_fmt(r.get(c, "")) for c in cols))


def check(samples: list[Sample]) -> int:
    """Did the pipeline get through each vetted clip and find serves in it?

    The floor is `expect_serves` -- what a person counted on the sheet -- so a
    stage that silently starts rejecting everything turns this red.
    """
    bad = 0
    for s in samples:
        stem = target_path(s, raw=False).stem
        summary = ROOT / "output" / stem / "summary.json"
        if not summary.exists():
            print(f"  FAIL  {stem}: no summary.json (a stage failed)")
            bad += 1
            continue
        d = json.loads(summary.read_text())
        n = d.get("n_serves", 0)
        floor = s.expect_serves or 1
        ok = n >= floor
        bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {stem}: {n} serves accepted"
              f" (expected at least {floor})")
        for name, row in sorted((d.get("metrics") or {}).items()):
            if isinstance(row, dict) and "median" in row:
                print(f"          {name:28} median {row['median']:.3g} {row.get('unit', '')}")
    return 1 if bad else 0


# How late the strike may be heard: before it (a file that puts its tracks
# apart), at once, across a court, and with a microphone that started late.
DELAYS_S = (-0.02, 0.0, 0.03, 0.067, 0.12, 0.2)


def timing(samples: list[Sample], pictures: bool) -> int:
    """Is contact found on real serves whose strike a person has marked?

    The clips are silent, so the sound is only a time: the strike's own plus a
    delay the code is not told. Everything else is real.
    """
    from tennis import ball, pose, racket, timing as clock, videoio
    from tennis import events

    print(f"  {'serve':28} {'delay':>6}  {'as 2/30 s':>9} {'usual':>6} {'by the ball':>11}")
    bad = 0
    together: dict[float, list] = {x: [] for x in DELAYS_S}
    for s in samples:
        path = target_path(s, raw=s.angle is None)
        info = videoio.probe(path)
        model = pose.model_for(s.angle or "side")
        for n, after in enumerate(s.struck_after, start=1):
            struck = after + 0.5
            if not after:                       # TEMPORARY: where does pose say?
                from tennis import segment
                whole = pose.analyse_clip(info, model)
                found = segment.serves_from_pose(whole.xy, info.fps, info.height, True)
                print(f"  {s.id}: by the pose {[c.frame for c in found]}")
                after = found[0].frame
                struck = after + 0.5
            w0 = max(0, after - int(2.5 * info.fps))
            tr = pose.analyse_windows(
                info, [(n, w0, min(info.n_frames - w0, int(3.5 * info.fps)))], model)[0]
            for delay in DELAYS_S:
                heard = struck / info.fps + delay
                with tempfile.TemporaryDirectory() as tmp:
                    ends = clock.toss_ends(info, [tr], {n: heard}, True, Path(tmp))
                d = clock.agree(ends, info.fps)
                together[delay] += ends
                off = [round((heard - x) * info.fps) - struck
                       for x in (2 / 30, clock.DEFAULT_S, d.seconds)]
                print(f"  {s.id + ' #' + str(n):28} {delay:+6.3f}  {off[0]:+9.1f} {off[1]:+6.1f} "
                      + (f"{off[2]:+11.1f}" if d.serves else f"{'-':>11}")
                      + (f"   last on its curve {ends[0][1] - after:+d}" if ends else ""))
                bad += bool(d.serves) and abs(off[2]) > 1
            if pictures:
                _moments(info, tr, after, f"{s.id}-{n}")
    # As one video of them all, which is how the code meets them.
    for delay, ends in together.items():
        d = clock.agree(ends, info.fps)
        print(f"  together {delay:+.3f}: {d.seconds:+.3f} by {d.serves} of {d.of}")
    return 1 if bad else 0


def _moments(info, tr, after: int, name: str) -> None:
    """Every picture from the wind-up to just after the strike, into the log as
    text: artifacts are not reachable from every place this repo is worked on."""
    import base64
    import cv2
    from tennis import crop, events, pose, racket, videoio

    ev = events.detect(tr, after, audio_offset=0)
    print(f"  {name}: {ev.frames} {ev.rejected}")
    elbow = ev.frames.get("racket_drop")
    tip = None
    a, b = after - int(0.6 * info.fps), after + 4
    box = crop.compute(tr, info.width, info.height, frames=list(range(a, b)),
                       height_factor=2.0, head_bias=0.9)
    with tempfile.TemporaryDirectory() as tmp:
        win = racket.search_window(tr, info, ev)
        rk = None
        if win:
            lo = win[0] - tr.start_frame
            rk = racket.detect(info, win[0], win[1], Path(tmp) / "r",
                               tr.xy[lo:lo + win[1], pose.R_WRIST],
                               float(np.nanmedian(tr.torso_length())),
                               crop=win[2].as_tuple())
            tip = racket.refine_drop(ev, rk)
        cells = []
        for f, p in sorted(videoio.extract_range(info, a, b - a, Path(tmp) / "f",
                                                 crop=box.as_tuple()).items()):
            im = cv2.imread(str(p))
            if rk is not None and f in rk.frames:
                i = int(np.nonzero(rk.frames == f)[0][0])
                cv2.circle(im, (int(rk.x[i] - box.x0), int(rk.y[i] - box.y0)), 9, (0, 0, 255), 2)
            im = cv2.resize(im, (int(im.shape[1] * 300 / im.shape[0]), 300))
            tag = f"{f - after:+d}" + (" elbow" if f == elbow else "") + (" tip" if f == tip else "")
            cv2.putText(im, tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(im)
    while len(cells) % 7:
        cells.append(np.zeros_like(cells[0]))
    sheet = np.vstack([np.hstack(cells[i:i + 7]) for i in range(0, len(cells), 7)])
    text = base64.b64encode(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
    print(f"@@@ {name}.jpg")
    for i in range(0, len(text), 4000):
        print("@@ " + text[i:i + 4000])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fetch")
    f.add_argument("--candidates", action="store_true",
                   help="every known clip, unvetted, into data/samples-raw/")
    f.add_argument("ids", nargs="*", help="only these sample ids")
    p = sub.add_parser("probe")
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--no-sheets", action="store_true")
    p.add_argument("--json", type=Path, help="also write the rows here")
    sub.add_parser("check", help="after analyse.py: did each vetted clip work")
    t = sub.add_parser("timing", help="is contact found where a person marked it")
    t.add_argument("--pictures", action="store_true",
                   help="print the pictures around each strike, as base64")
    args = ap.parse_args()

    if args.cmd == "timing":
        marked = [s for s in SAMPLES if s.struck_after]
        fetch([s for s in marked if s.angle], raw=False)
        fetch([s for s in marked if not s.angle], raw=True)
        return timing(marked, args.pictures)
    if args.cmd == "list":
        for s in SAMPLES:
            status = s.angle or ("not used" if s.note else "unvetted")
            print(f"  {s.id:16} {status:9} {s.title}"
                  + (f"  ({s.note})" if s.note else ""))
        return 0
    if args.cmd == "fetch":
        chosen = [by_id(i) for i in args.ids] if args.ids else [
            s for s in SAMPLES if args.candidates or s.angle]
        if not chosen:
            print("no vetted samples yet; try --candidates")
            return 1
        return 1 if fetch(chosen, raw=args.candidates) else 0
    if args.cmd == "check":
        return check([s for s in SAMPLES if s.angle])
    if args.cmd == "probe":
        rows = probe(args.clips, sheets=not args.no_sheets)
        print_table(rows)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(rows, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
