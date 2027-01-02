"""Measuring only, never to be merged: when do the two legs collapse into one?"""
import base64, io, sys, subprocess
from pathlib import Path
import numpy as np, cv2
from tennis import pose, videoio

OUT = Path("out"); OUT.mkdir(exist_ok=True)

def say(name, data):
    t = base64.b64encode(data).decode()
    print("@@@", name)
    for i in range(0, len(t), 4000): print("@@ " + t[i:i+4000])

def frames(path):
    c = cv2.VideoCapture(str(path)); r = []
    while True:
        ok, f = c.read()
        if not ok: break
        r.append(f)
    return r

def write(path, fr, fps):
    h, w = fr[0].shape[:2]
    p = subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}","-r",str(fps),
        "-i","-","-c:v","libx264","-crf","14","-pix_fmt","yuv420p",str(path)], stdin=subprocess.PIPE)
    for f in fr: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()

def track(path, model):
    info = videoio.probe(path)
    m = pose.model_for("rear" if model == "heavy" else "side")
    return pose.analyse_clip(info, m, chunk_frames=10**6)

def dump(name, t):
    b = io.BytesIO()
    xy = np.where(np.isfinite(t.xy), np.round(t.xy*8), -32768).astype(np.int16)
    np.savez_compressed(b, xy=xy, vis=(t.visibility*255).astype(np.uint8), fps=t.fps, start=t.start_frame, size=(0,0))
    say(name + ".npz", b.getvalue())

def sheet(name, fr, t, idx, width=150):
    cells = []
    ok = np.isfinite(t.xy[:, 0, 0])
    for i in idx:
        im = fr[i].copy(); p = t.xy[i]
        if np.isfinite(p).all():
            k = max(2, im.shape[0]//270)
            for a, b in pose.SKELETON:
                c = (0,200,255)
                if {a,b} <= {12,14,16,24,26,28}: c = (255,120,0)
                cv2.line(im, tuple(int(v) for v in p[a]), tuple(int(v) for v in p[b]), c, k, cv2.LINE_AA)
        x = np.nanmedian(t.xy[idx[0]:idx[-1]+1, [23,24], 0]); y0 = np.nanmin(t.xy[idx[0]:idx[-1]+1,:,1]); y1 = np.nanmax(t.xy[idx[0]:idx[-1]+1,:,1])
        h = (y1-y0)*1.15; w = h*.62; cy=(y0+y1)/2
        a0,a1=int(max(0,cy-h/2)),int(min(im.shape[0],cy+h/2)); b0,b1=int(max(0,x-w/2)),int(min(im.shape[1],x+w/2))
        c = cv2.resize(im[a0:a1,b0:b1], (width, int(width*(a1-a0)/max(1,b1-b0))), interpolation=cv2.INTER_AREA)
        cv2.putText(c, str(i), (4,16), 0, .5, (255,255,255), 1, cv2.LINE_AA); cells.append(c)
    n = 9; h = cells[0].shape[0]
    rows = [np.hstack(cells[i:i+n] + [np.zeros_like(cells[0])]*(n-len(cells[i:i+n]))) for i in range(0,len(cells),n)]
    ok, j = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 72])
    say(name + ".jpg", j.tobytes())

def planted(fr, t, hold, lo, hi):
    """The same turn of the body over legs that never leave the ground: the legs
    of picture `hold`, the rest of each picture moved so its hips stay there."""
    hip = (t.xy[:, 23] + t.xy[:, 24]) / 2
    out = []
    H, W = fr[0].shape[:2]
    cut = int(hip[hold,1] + 0.10*(t.xy[hold,27,1]-hip[hold,1]))
    a = np.clip((np.arange(H) - cut)/10 + .5, 0, 1)[:, None, None]
    for i in range(len(fr)):
        if not (lo <= i <= hi): out.append(fr[i] if i < lo else out[-1]); continue
        d = hip[hold] - hip[i] if i > hold else np.zeros(2)
        m = np.float32([[1,0,d[0]],[0,1,d[1]]])
        up = cv2.warpAffine(fr[i], m, (W,H), borderMode=cv2.BORDER_REPLICATE)
        low = fr[min(i, hold)]
        out.append((up*(1-a) + low*a).astype(np.uint8))
    return out

for path, hit, hold in [(a.split(",")[0], int(a.split(",")[1]), int(a.split(",")[2])) for a in sys.argv[1:]]:
    stem = Path(path).stem.split("-",1)[-1]
    fr = frames(path); fps = videoio.probe(path).fps
    print("clip", stem, len(fr), fps, fr[0].shape)
    for model in ("full", "heavy"):
        t = track(path, model); dump(f"{stem}.{model}", t)
        if model == "full": base = t
        sheet(f"{stem}.{model}.hit", fr, t, list(range(hit-8, min(len(fr), hit+10))))
    if stem == "4902139":
        for a, b in ((42,48),(99,111),(188,200)): sheet(f"{stem}.full.{a}", fr, base, list(range(a,b)))
    for h in (hold, hold+2):
        pl = planted(fr, base, h, 0, min(len(fr)-1, hit+14)); p = OUT/f"planted-{stem}-{h}.mp4"; write(p, pl, fps)
        for model in ("full","heavy"):
            t = track(p, model); dump(f"planted-{stem}-{h}.{model}", t)
            sheet(f"planted-{stem}-{h}.{model}", pl, t, list(range(hit-8, min(len(pl), hit+10))))
