#!/usr/bin/env python
"""The emulator test's clips, made from one public sample (samples.py).

    python android/scripts/make_test_clips.py data/side_sample-pexels-4902139.mp4 OUTDIR

Stock footage is silent and holds one serve, so it cannot exercise the sound
path or give a median. This makes:

- side_session.mp4: the clip three times over, with synthetic court sound laid
  on it: two bounces, a strike when the ball is hit, a landing. The strike is
  heard `LATE_S` after it, as when a microphone starts late, and falls at another
  part of a picture each time. Nothing says so but the ball (`tennis/timing.py`),
  and contact should come out where the silent clip has it.
- The real one leaves the top of the picture, as on both public samples, so
  sky is added above and a ball drawn in it that falls as a real one does,
  from a different height each serve: 0.45, 0.60 and 0.75 m above contact.
- side_rotated.mp4: the same pictures stored on their side with the flag a
  phone writes when held upright. Read properly, it is the original clip.
- side_slow.mp4, side_handheld.mp4, side_moved.mp4: that one with each picture
  shown twice, swaying as in a hand, and knocked at 7 s. For the footage check.

Nothing made here is committed.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fixtures import synth_court_audio  # noqa: E402
from tennis import pose, videoio  # noqa: E402

CONTACT_FRAME = 238      # on the sample, by eye: the ball is on the strings
COPIES = 3
STRUCK = (0.1, 0.4, 0.7)  # of a picture after it, in each copy
LATE_S = 0.15
APEX_M = (0.45, 0.60, 0.75)
TORSO_M = 0.55           # shoulder to hip, an adult
MODEL = ROOT / "models" / "pose_landmarker_full.task"
SR = 48000
GOP = 25                 # a key frame a second, as phones write; x264 alone would leave one per ten


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def add_tosses(info, src: Path, png: Path) -> tuple[int, str]:
    """Rows of sky to add, and the ffmpeg graph that draws one toss a copy."""
    import cv2

    pose.TRUE_TORSO = True
    tr = pose.analyse_windows(info, [(0, CONTACT_FRAME - 50, 70)], MODEL)[0]
    i = CONTACT_FRAME - tr.start_frame
    wrist = tr.xy[i, pose.R_WRIST]
    torso = float(np.nanmedian(tr.torso_length()))
    m = torso / TORSO_M                                   # px per metre
    hit = wrist[1] - 0.6 * m                              # a racket above the hand
    pad = int(np.ceil(max(0, max(APEX_M) * m + 40 - hit) / 16)) * 16
    print(f"toss: {m:.0f} px/m, hand at {wrist.round()}, {pad} rows of sky added")

    r = 10                                                # ball.MAX_AREA is 400 px
    yy, xx = np.mgrid[0:24, 0:24]
    alpha = np.clip(r + 0.5 - np.hypot(xx - 11.5, yy - 11.5), 0, 1) * 255
    ball = np.dstack([np.full((24, 24), v) for v in (60, 220, 200)] + [alpha])
    cv2.imwrite(str(png), ball.astype(np.uint8))

    top = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-frames:v", "1", "-vf",
                          "crop=iw:4:0:0,scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    # The real ball crosses these columns of sky on its way out, and two balls in
    # the air are one too many: sky from beside them goes over it.
    chain = ["[0:v]split[whole][s];[s]crop=140:200:890:0[sky];[whole][sky]overlay=735:0[one]",
             f"[one]pad=iw:ih+{pad}:0:{pad}:0x{top[:3].hex()}[v0]", "[2:v]loop=-1:1[b]",
             f"[b]split={COPIES}" + "".join(f"[b{k}]" for k in range(COPIES))]
    for k, apex in enumerate(APEX_M):
        contact = (k * info.n_frames + CONTACT_FRAME) / info.fps
        up = (2 * apex / 9.81) ** 0.5
        t = f"(t-{contact:.6f})"
        y = f"{hit + pad - apex * m - 11.5:.3f}+{9.81 * m / 2:.3f}*({t}+{up:.6f})^2"
        x = f"{wrist[0] - 11.5:.3f}+40*{t}"
        # Out of the hand 1.15 s before contact at most; gone once it is hit.
        begin = contact - min(1.15, up + (2 * (apex + 1.0) / 9.81) ** 0.5)
        end = "v" if k == COPIES - 1 else f"v{k + 1}"
        chain.append(f"[v{k}][b{k}]overlay=x='{x}':y='{y}':format=yuv444:shortest=1:"
                     f"enable='between(t,{begin:.4f},{contact + STRUCK[k] / info.fps:.4f})'[{end}]")
    return pad, ";".join(chain)


def main() -> int:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    info = videoio.probe(src)
    one = info.n_frames / info.fps
    impacts = []
    for k in range(COPIES):
        t = k * one + (CONTACT_FRAME + STRUCK[k]) / info.fps + LATE_S
        impacts += [(t - 3.1, 0.20, 700.0, 0.020), (t - 2.6, 0.22, 650.0, 0.020),
                    (t, 0.60, 4200.0, 0.006), (t + 0.8, 0.08, 500.0, 0.030)]
    pad, tosses = add_tosses(info, src, out / "ball.png")
    x = synth_court_audio(SR, COPIES * one, impacts)
    wav = out / "court.wav"
    sf.write(wav, np.clip(x, -1, 1), SR)
    for name, more in (("side_session.mp4", ["-map", "0:v"]),
                       ("side_toss.mp4", ["-i", out / "ball.png", "-filter_complex",
                                          tosses, "-map", "[v]"])):
        ffmpeg("-stream_loop", COPIES - 1, "-i", src, "-i", wav, *more, "-map", "1:a",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-g", GOP,
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", out / name)
    wav.unlink()
    (out / "ball.png").unlink()

    # Turn the pictures a quarter anticlockwise, then say "turn clockwise to show".
    upright = out / "stored.mp4"
    ffmpeg("-i", src, "-vf", "transpose=cclock", "-an", "-c:v", "libx264", "-preset",
           "veryfast", "-crf", 20, "-g", GOP, "-pix_fmt", "yuv420p", upright)
    ffmpeg("-display_rotation", -90, "-i", upright, "-c", "copy", out / "side_rotated.mp4")
    upright.unlink()

    # The player keeps to these columns all through the clip.
    still, steady = out / "still.png", out / "side_steady.mp4"
    ffmpeg("-i", src, "-vf", "select=eq(n\\,150)", "-frames:v", 1, still)
    ffmpeg("-i", src, "-loop", 1, "-framerate", info.fps, "-i", still, "-filter_complex",
           "[0:v]crop=480:ih:440:0[p];[1:v][p]overlay=440:0:shortest=1,noise=alls=3:allf=t",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-g", GOP,
           "-pix_fmt", "yuv420p", steady)
    still.unlink()

    def cropped(x: str) -> str:
        return f"scale=1360:-2,crop=1280:720:x='{x}':y=20"

    for name, vf in (
            ("side_slow.mp4", f"{cropped('40')},setpts=2*PTS,fps={info.fps:g}"),
            ("side_handheld.mp4", cropped("40+24*sin(2*PI*t/1.3)")),
            ("side_moved.mp4", cropped("40+if(lt(t,7),0,24)"))):
        ffmpeg("-i", steady, "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", 23, "-g", GOP, "-pix_fmt", "yuv420p", out / name)

    for name in ("side_session.mp4", "side_toss.mp4", "side_rotated.mp4"):
        i = videoio.probe(out / name)
        print(f"{name}: {i.width}x{i.height} {i.fps:g} fps, {i.n_frames} frames, "
              f"audio={'yes' if i.has_audio else 'no'}, "
              f"rotation {videoio.rotation(videoio.video_stream(out / name))}")
        tall = info.height + (pad if name == "side_toss.mp4" else 0)
        if (i.width, i.height) != (info.width, tall):
            raise SystemExit(f"{name} should show {info.width}x{tall}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
