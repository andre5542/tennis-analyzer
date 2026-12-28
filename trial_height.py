"""Every ball-like blob of the public clips of one player, for finding free flight in."""
import base64, io, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
from tennis import ball, videoio

def enc(name, raw):
    t = base64.b64encode(raw).decode()
    return f"@@@ {name}\n" + "".join("@@ " + t[i:i+4000] + "\n" for i in range(0, len(t), 4000))

def one(path):
    info = videoio.probe(path); rows = []; text = ""
    with tempfile.TemporaryDirectory() as tmp:
        w = ball.frames_for(info, 0, info.n_frames, Path(tmp)); keys = sorted(w); g = []
        for f in keys:
            img = cv2.imread(str(w[f])); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = cv2.morphologyEx(cv2.inRange(hsv, ball.BALL_LO, ball.BALL_HI), cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
            rows += [(f, *cen[i], st[i,4], st[i,2]/max(1, st[i,3]), 1) for i in range(1, n) if 6 <= st[i,4] <= 3000]
            g.append((f, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)))
            if len(g) == 3:
                d = np.minimum(abs(g[1][1]-g[0][1]), abs(g[2][1]-g[1][1])).astype(np.uint8)
                th = cv2.morphologyEx(cv2.threshold(d, 18, 255, cv2.THRESH_BINARY)[1], cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
                for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    a = cv2.contourArea(c)
                    if not 6 < a < 3000: continue
                    (x, y), r = cv2.minEnclosingCircle(c)
                    if a/(np.pi*r*r) > .2: rows.append((g[1][0], x, y, a, a/(np.pi*r*r), 0))
                g.pop(0)
        b = io.BytesIO(); np.savez_compressed(b, r=np.array(rows, np.float32)); text += enc(path.stem + ".blobs.npz", b.getvalue())
        for f in keys[8::max(1, len(keys)//22)] if path.stem[-3:] in ("143","146","771") else []:
            img = cv2.imread(str(w[f])); k = 760/max(img.shape[:2])*1.35
            text += enc(f"{path.stem}.{f:04d}.jpg", cv2.imencode(".jpg", cv2.resize(img, None, fx=k, fy=k), [1, 60])[1].tobytes())
    return text

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for t in ex.map(one, sorted(Path("data/samples-raw").glob("pexels-4902*.mp4"))): sys.stdout.write(t); sys.stdout.flush()
