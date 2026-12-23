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
            G = [1, 1.03, 1.06, 1.1, 1.2, 1.35, 1.6, 9]
            boxes = [(g, 0, 0) for g in G]
            wins = [(k, first + int(.3 * fps), end - first - int(.3 * fps)) for k in range(len(G))]
            t0 = time.time()
            tracks = pose.analyse_windows(i, wins, M, boxes=boxes)
            for t in tracks:
                print("ROI", cam, take, t.serve_index, t.roi)
                a = np.concatenate([t.xy[:, KEEP], t.visibility[:, KEEP, None] * 1000], axis=2)
                a = np.where(np.isfinite(a), np.round(a * 8), -32768).astype(np.int32)
                blob = base64.b64encode(zlib.compress(a.tobytes(), 9)).decode()
                print("TRACK", json.dumps([src.stem, c.index, cam, take, t.serve_index, t.start_frame, lead, a.shape[0], round(time.time() - t0, 1)]), blob)
            sys.stdout.flush()
            if take == 0:
                import cv2
                from tennis import events
                cap = cv2.VideoCapture(str(p))
                pics = [cap.read()[1] for _ in range(lead + 12)]
                for off in (-3, -1, 0, 1):
                    im = pics[lead + off].copy()
                    for t, col in ((tracks[0], (0, 0, 255)), (tracks[4], (0, 255, 0)), (tracks[7], (255, 160, 0))):
                        k = lead + off - t.start_frame
                        pts = t.xy[k][[12, 14, 16]]
                        if np.isfinite(pts).all():
                            for a1, b1 in zip(pts[:-1], pts[1:]):
                                cv2.line(im, tuple(int(v) for v in a1), tuple(int(v) for v in b1), col, 1, cv2.LINE_AA)
                    m = tracks[4].xy[lead + off - tracks[4].start_frame][[12, 14, 16]].mean(0)
                    cx, cy = (int(v) for v in m)
                    cut = im[max(0, cy - 130):cy + 130, max(0, cx - 130):cx + 130]
                    cut = cv2.resize(cut, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    print("PIC", cam, off, base64.b64encode(cv2.imencode(".jpg", cut, [1, 80])[1]).decode())
