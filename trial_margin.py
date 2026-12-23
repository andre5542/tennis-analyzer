"""Trial only: how far apart do readings of the SAME serve land?

Cuts a public clip into takes of one serve that differ in nothing the player
did (camera set-ups: zoom, pan, light; takes: a few pixels and compression),
reads each several times, and prints the landmarks for study elsewhere.
"""
import base64, json, subprocess, sys, time, zlib
from pathlib import Path

import numpy as np

from tennis import pose, segment, videoio

M = "models/pose_landmarker_full.task"
KEEP = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
CAMS, TAKES = int(sys.argv[2]), int(sys.argv[3])
src = Path(sys.argv[1])
info = videoio.probe(src)
fps, W, H = info.fps, info.width, info.height
tr = pose.analyse_clip(info, M)
found = segment.serves_from_pose(tr.xy, fps, info.height, True)
print("SERVES", [(c.index, c.frame) for c in found], fps, W, H)
rng = np.random.default_rng(3)
work = Path("trial"); work.mkdir(exist_ok=True)
before, after = int(3.2 * fps), int(1.2 * fps)
for c in found:
    lead = min(before, c.frame)
    for cam in range(CAMS):
        z = 1 + rng.uniform(0, .12)
        w, h = int(W * z) // 2 * 2, int(H * z) // 2 * 2
        px, py = rng.uniform(.1, .9, 2); b = rng.uniform(-.06, .06)
        for take in range(TAKES):
            x = int(np.clip((w - W) * px + rng.integers(-4, 5), 0, w - W))
            y = int(np.clip((h - H) * py + rng.integers(-4, 5), 0, h - H))
            q = int(rng.integers(18, 28))
            p = work / f"{src.stem}_{c.index}_{cam}_{take}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{(c.frame - lead) / fps:.4f}",
                            "-i", str(src), "-frames:v", str(lead + after), "-vf",
                            f"scale={w}:{h},crop={W}:{H}:{x}:{y},eq=brightness={b:.3f}",
                            "-an", "-c:v", "libx264", "-crf", str(q), "-preset", "veryfast", str(p)], check=True)
            i = videoio.probe(p)
            step = max(1, round(.1 * fps))
            end = lead + int(fps)
            first = max(0, lead - int(2.5 * fps))
            wins = [(0, first, end - first)]
            B = [(1, 0, 0), (1.08, .02, -.02), (1.16, -.03, .02), (1.12, 0, .03), (1.22, .02, 0)]
            wins += [(k, first + int(.3 * fps) + (k % 3) * step, end - first - int(.3 * fps) - (k % 3) * step) for k in range(1, 5)]
            wins += [(4 + k, first + int(.3 * fps) + step, end - first - int(.3 * fps) - step) for k in range(1, 5)]
            boxes = B + B[1:]
            wins0 = [(k, first + int(.3 * fps) + k * step, end - first - int(.3 * fps) - k * step) for k in range(1, 5)]
            t0 = time.time()
            tracks = pose.analyse_windows(i, wins, M, boxes=boxes)
            for t in tracks:
                a = np.concatenate([t.xy[:, KEEP], t.visibility[:, KEEP, None] * 1000], axis=2)
                a = np.where(np.isfinite(a), np.round(a * 8), -32768).astype(np.int32)
                blob = base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()
                print("TRACK", json.dumps([src.stem, c.index, cam, take, t.serve_index, t.start_frame, lead, a.shape[0], round(time.time() - t0, 1)]), blob)
            sys.stdout.flush()
