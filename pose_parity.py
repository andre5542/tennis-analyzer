#!/usr/bin/env python
"""Compare a pose track made on an Android device with the desktop's.

    python pose_parity.py data/side_sample-pexels-4902139.mp4 out/pose_device.json

The device track comes from the app's PoseSpikeTest (ANDROID.md):
every frame of a clip, full frame, the same MediaPipe model and settings as
`tennis/pose.py`. This script runs the desktop the same way over the same
frames, so the difference measured is the runtime's -- decoder, Java versus
Python bindings, CPU instruction set -- and not a cropping or tuning choice.

It reports what the plan asks for:

- the median per-joint distance between the two tracks, in pixels and in
  true torso lengths (not `PoseTrack.torso_length`, see CLAUDE.md);
- how often each side found a player at all;
- whether contact, picked from each track the way pass 1 does on a silent
  clip and run through `events.detect`, lands on the same frame (+-1);
- the device's decode and pose time per frame.

Landmarks are NOT expected to match exactly: tracker state and float paths
differ, and the plan's acceptance is on checkpoint frames, not pixels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tennis import events, pose, segment, videoio

ROOT = Path(__file__).parent
MODEL = ROOT / "models" / "pose_landmarker_full.task"

# The joints every serve metric reads. Face points other than the nose and
# the hands' finger points add nothing to a serve and are noisy at distance.
JOINTS = (pose.NOSE, pose.L_SHOULDER, pose.R_SHOULDER, pose.L_ELBOW,
          pose.R_ELBOW, pose.L_WRIST, pose.R_WRIST, pose.L_HIP, pose.R_HIP,
          pose.L_KNEE, pose.R_KNEE, pose.L_ANKLE, pose.R_ANKLE)
JOINT_NAMES = ("nose", "L shoulder", "R shoulder", "L elbow", "R elbow",
               "L wrist", "R wrist", "L hip", "R hip", "L knee", "R knee",
               "L ankle", "R ankle")


def load_device(path: Path) -> dict:
    # strict=False: a device message with a raw control character in it should
    # not cost the whole comparison (the first emulator run's GPU error did).
    d = json.loads(Path(path).read_text(), strict=False)
    n = len(d["frames"])
    xy = np.full((n, pose.N_LANDMARKS, 2), np.nan, np.float32)
    vis = np.zeros((n, pose.N_LANDMARKS), np.float32)
    for t, row in enumerate(d["frames"]):
        if row is None:
            continue
        a = np.array([np.nan if v is None else v for v in row], np.float32)
        a = a.reshape(pose.N_LANDMARKS, 3)
        xy[t] = a[:, :2]
        vis[t] = np.nan_to_num(a[:, 2])
    d["xy"], d["vis"] = xy, vis
    return d


def desktop_full_frame(clip: Path, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """The desktop landmarker over every frame, uncropped, as the device ran."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(clip))
    xy, vis = [], []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        t = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                               data=rgb), int(t * 1000 / fps))
            row = np.full((pose.N_LANDMARKS, 2), np.nan, np.float32)
            v = np.zeros(pose.N_LANDMARKS, np.float32)
            if res.pose_landmarks:
                for j, p in enumerate(res.pose_landmarks[0]):
                    row[j] = (p.x * w, p.y * h)
                    v[j] = p.visibility
            xy.append(row)
            vis.append(v)
            t += 1
    cap.release()
    return np.array(xy), np.array(vis)


def true_torso(xy: np.ndarray) -> float:
    sh = (xy[:, pose.L_SHOULDER] + xy[:, pose.R_SHOULDER]) / 2
    hp = (xy[:, pose.L_HIP] + xy[:, pose.R_HIP]) / 2
    return float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))


def compare_tracks(a: np.ndarray, b: np.ndarray) -> dict:
    """Frames are matched by index and only compared where both found a player.
    Tracks of different lengths are compared over the shorter one, and the
    length difference is reported, since a decoder dropping or adding a frame
    shifts everything after it.
    """
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    both = np.isfinite(a[:, pose.NOSE, 0]) & np.isfinite(b[:, pose.NOSE, 0])
    out = {"frames": n, "both_found": int(both.sum()), "per_joint_px": {}}
    if not both.any():
        return out
    torso = true_torso(b[both])
    d = np.linalg.norm(a[both] - b[both], axis=2)          # (k, 33)
    for j, name in zip(JOINTS, JOINT_NAMES):
        col = d[:, j]
        if np.isfinite(col).any():
            out["per_joint_px"][name] = float(np.nanmedian(col))
    allj = d[:, list(JOINTS)]
    out["median_px"] = float(np.nanmedian(allj))
    out["p90_px"] = float(np.nanpercentile(allj, 90))
    out["torso_px"] = torso
    out["median_torso"] = out["median_px"] / torso if torso > 1 else float("nan")
    return out


def contacts(xy: np.ndarray, vis: np.ndarray, fps: float, frame_h: int,
             right_handed: bool = True) -> list[dict]:
    """Serve checkpoints from a whole-clip track, as pass 1 + pass 2 would."""
    track = pose.PoseTrack(serve_index=0, start_frame=0, fps=fps,
                           xy=xy.astype(np.float32),
                           visibility=vis.astype(np.float32), roi=(0, 0, 0, 0))
    out = []
    for c in segment.serves_from_pose(xy, fps, frame_h,
                                      right_handed=right_handed):
        ev = events.detect(track, c.frame, right_handed=right_handed,
                           audio_offset=0)
        out.append({"frame": c.frame, "rejected": ev.rejected,
                    "frames": dict(ev.frames)})
    return out


def match_checkpoints(dev: list[dict], desk: list[dict], tol: int = 1) -> dict:
    """How many checkpoint frames agree within `tol` frames, serve by serve.

    Serves are paired by nearest candidate frame; a serve found on one side
    only is counted, not paired.
    """
    pairs, used = [], set()
    for d in desk:
        best = min((k for k in range(len(dev)) if k not in used),
                   key=lambda k: abs(dev[k]["frame"] - d["frame"]), default=None)
        if best is not None and abs(dev[best]["frame"] - d["frame"]) <= 12:
            used.add(best)
            pairs.append((dev[best], d))
    agree = total = 0
    rows = []
    for dv, dk in pairs:
        for name, f in dk["frames"].items():
            g = dv["frames"].get(name)
            total += 1
            ok = g is not None and abs(g - f) <= tol
            agree += ok
            rows.append((dk["frame"], name, f, g, ok))
    return {"serves_desktop": len(desk), "serves_device": len(dev),
            "paired": len(pairs), "checkpoints": total, "agree": agree,
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("device_json", type=Path)
    ap.add_argument("--left-handed", action="store_true")
    args = ap.parse_args()

    info = videoio.probe(args.clip)
    dev = load_device(args.device_json)
    print(f"{args.clip.name}: {info.width}x{info.height} {info.fps:g} fps, "
          f"{info.n_frames} frames on the desktop")
    print(f"device: {dev.get('device')} ({dev.get('abi')}), "
          f"{dev['width']}x{dev['height']} {dev['fps']:g} fps, "
          f"{len(dev['frames'])} frames, rotation {dev.get('rotation')}")
    if (dev["width"], dev["height"]) != (info.width, info.height):
        print("  ! the device decoded a different frame size")

    dxy, dvis = desktop_full_frame(args.clip, info.fps)
    rate = lambda x: float(np.isfinite(x[:, pose.NOSE, 0]).mean()) if len(x) else 0.0
    print(f"\nplayer found: device {rate(dev['xy']):.0%}, desktop {rate(dxy):.0%}"
          f"  (frames: device {len(dev['xy'])}, desktop {len(dxy)})")

    c = compare_tracks(dev["xy"], dxy)
    if c["both_found"]:
        print(f"landmark distance over {c['both_found']} frames: median "
              f"{c['median_px']:.1f} px ({c['median_torso']:.3f} torso), "
              f"p90 {c['p90_px']:.1f} px; true torso {c['torso_px']:.0f} px")
        for name, v in c["per_joint_px"].items():
            print(f"    {name:11} {v:6.1f} px")

    rh = not args.left_handed
    m = match_checkpoints(contacts(dev["xy"], dev["vis"], dev["fps"], info.height, rh),
                          contacts(dxy, dvis, info.fps, info.height, rh))
    print(f"\nserves: desktop {m['serves_desktop']}, device {m['serves_device']}, "
          f"paired {m['paired']}")
    for serve, name, f, g, ok in m["rows"]:
        print(f"    serve@{serve:<5} {name:15} desktop {f:<5} device {g}"
              f"  {'ok' if ok else 'DIFFERS'}")
    if m["checkpoints"]:
        print(f"  checkpoints within +-1 frame: {m['agree']}/{m['checkpoints']}")

    dec, pm = np.array(dev["decode_ms"]), np.array(dev["pose_ms"])
    if pm.size:
        warm = pm[5:] if pm.size > 10 else pm
        print(f"\ndevice time per frame: decode {np.median(dec):.1f} ms, pose "
              f"{np.median(warm):.1f} ms median (p90 {np.percentile(warm, 90):.1f}); "
              f"pose alone {1000 / np.median(warm):.1f} fps, "
              f"{1000 / np.median(warm) / dev['fps']:.2f}x real time")
        print(f"GPU delegate, median ms over 25 frames: {dev.get('gpu_ms_median')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
