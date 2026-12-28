"""Pose and ball tracks of public clips, printed for reading elsewhere."""
import base64, io, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
from tennis import ball, pose, videoio

def out(name, raw):
    t = base64.b64encode(raw).decode()
    print(f"@@@ {name}")
    for i in range(0, len(t), 4000): print("@@ " + t[i:i+4000])
    sys.stdout.flush()

E = Path("ext"); T = Path("ext/cut"); T.mkdir(exist_ok=True)
P = E/"pose2sim-0.10.51/Pose2Sim"
clips = [(f"lab{c}", P/f"Demo_SinglePerson/videos/cam0{c}.mp4") for c in (1,2,3,4)]
demo = E/"sports2d-0.8.35/Sports2D/Demo/demo.mp4"
for name, vf in (("walk", "crop=1500:494:0:500"), ("jump", "crop=760:470:450:0")):
    d = T/f"{name}.mp4"
    subprocess.run(["ffmpeg","-v","error","-y","-i",demo,"-vf",vf,"-an","-c:v","libx264","-crf","14",d],check=True)
    clips.append((name, d))
clips += [(p.stem, p) for p in sorted(Path("data/samples-raw").glob("*.mp4"))]
for name, path in clips:
    try:
        info = videoio.probe(path)
        for model in ("full", "heavy"):
            tr = pose.analyse_clip(info, f"models/pose_landmarker_{model}.task")
            b = io.BytesIO()
            np.savez_compressed(b, xy=np.where(np.isfinite(tr.xy), tr.xy*8, -32768).round().astype(np.int16),
                vis=(tr.visibility*255).astype(np.uint8), fps=info.fps, start=tr.start_frame, size=[info.width, info.height])
            out(f"{name}.{model}.npz", b.getvalue())
        h = np.nanmedian(np.nanmax(tr.xy[:, [27,28], 1], 1) - tr.xy[:, 0, 1])
        print(f"OUT {name} {info.width}x{info.height} {info.fps:.3f} {info.n_frames} nose-ankle {h:.0f}")
        with tempfile.TemporaryDirectory() as tmp:
            w = ball.frames_for(info, 0, info.n_frames, Path(tmp))
            print("OUT dup", name, videoio.duplicate_factor([w[k] for k in sorted(w)]))
            res = {}
            sh = int(np.nanmedian(tr.xy[:, [11,12], 1]))
            for tag, below in (("top", sh), ("all", info.height)):
                m = ball.detect(info, 0, info.n_frames, Path(tmp), below, written=w)
                c, s = ball.detect_colour_both(w, below)
                for n, t in (("motion", m), ("colour", c), ("still", s)):
                    res[f"{tag}_{n}"] = np.stack([t.frames, t.x, t.y]).astype(np.float32) if t.n else np.zeros((3,0), np.float32)
            b = io.BytesIO(); np.savez_compressed(b, **res); out(f"{name}.ball.npz", b.getvalue())
            keys = sorted(w); pick = [keys[i] for i in np.linspace(0, len(keys)-1, 12).astype(int)]
            ims = [cv2.resize(cv2.imread(str(w[k])), (320, int(320*info.height/info.width))) for k in pick]
            for k, i in zip(pick, ims): cv2.putText(i, str(k), (5,20), 0, .6, (0,0,255), 2)
            sheet = np.vstack([np.hstack(ims[i:i+4]) for i in (0,4,8)])
            out(f"{name}.jpg", cv2.imencode(".jpg", sheet, [1, 70])[1].tobytes())
    except Exception as e:
        print("OUT FAILED", name, repr(e))
