#!/usr/bin/env python
"""Quantitative serve metrics from the cached landmarks. No video access.

Everything is normalised by torso length, so numbers are comparable across
serves filmed at different distances and across sessions.

Read the spread as carefully as the median: a metric with a tight spread is a
habit, and a wide one is an inconsistency. Those imply different work.

    .venv/bin/python metrics.py data/VIDEO.mp4
    .venv/bin/python metrics.py data/VIDEO.mp4 --reject 22,25,35,36,50
    .venv/bin/python metrics.py data/VIDEO.mp4 --dry-run      # print, write nothing
    .venv/bin/python metrics.py data/VIDEO.mp4 --out /tmp/sweep.csv

A measurement run must not overwrite the canonical numbers. This always wrote
`output/<stem>/metrics.csv`, which is the file `progress.py` reads and the
front page quotes -- so a threshold sweep left whichever settings it finished
on sitting in it. Use `--dry-run` or `--out` for anything exploratory.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from tennis import (ball, events, legs, pose, racket, readings, session, stats,
                    videoio)

ROOT = Path(__file__).parent


METRIC_KEYS = (
    "trophy_elbow_h", "trophy_knee_ang", "trophy_shoulder_tilt",
    "trophy_toss_arm", "drop_elbow_ang", "racket_drop_depth",
    "racket_head_speed_torso", "racket_head_speed_kmh",
    "contact_wrist_h", "contact_elbow_ang", "min_knee_ang",
    "contact_x_lean", "trophy_trunk_tilt")


# Display name, unit and reading note per metric, in metrics.csv's row order.
LABELS = {
    "trophy_elbow_h": ("Trophy elbow height vs shoulder", "torso", "+ = above"),
    "trophy_knee_ang": ("Trophy knee angle", "deg", "180 = straight"),
    "trophy_shoulder_tilt": ("Trophy shoulder tilt", "deg", "+ = hit shoulder lower"),
    "trophy_toss_arm": ("Racket elbow when toss arm peaks", "deg", "~90 ideal, 180 = straight"),
    "drop_elbow_ang": ("Racket drop depth (elbow)", "deg", "smaller = deeper"),
    "racket_drop_depth": ("Racket drop depth (racket)", "torso",
                         "+ = tip above shoulder"),
    "racket_head_speed_torso": ("Racket head speed (torso/s)", "torso/s",
                                "camera-distance-free"),
    "racket_head_speed_kmh": ("Racket head speed (km/h)", "km/h",
                              "needs toss.csv"),
    "contact_wrist_h": ("Contact wrist height vs shoulder", "torso", "+ = above"),
    "contact_elbow_ang": ("Contact arm extension", "deg", "180 = straight"),
    "min_knee_ang": ("Deepest knee bend", "deg", "smaller = more bend"),
    "contact_x_lean": ("Hip-over-ankle at contact", "torso", "+ = into court"),
    "trophy_trunk_tilt": ("Trophy trunk lean from vertical", "deg",
                          "side only, 0 = upright"),
}


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at b, in degrees."""
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1) + 1e-6
    n2 = np.linalg.norm(v2) + 1e-6
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1))))


def deepest_knee(xy: np.ndarray, contact: int, fps: float,
                 rh: bool) -> float | None:
    """The smallest knee angle of the swing, on smoothed landmarks.

    Over the SWING ONLY: over the whole pose window it would change meaning
    whenever the window does. 1.3 s before contact matches the toss-arm search
    below; +0.5 s carries the landing without reaching the walk to the next
    ball. Any extremum-over-window metric added here needs its own bounds for
    the same reason -- the window is not a scope.
    """
    hip, knee, ankle = ((pose.R_HIP, pose.R_KNEE, pose.R_ANKLE) if rh
                        else (pose.L_HIP, pose.L_KNEE, pose.L_ANKLE))
    lo = max(0, contact - int(round(1.3 * fps)))
    hi = min(len(xy), contact + int(round(0.5 * fps)) + 1)
    hips, knees, ankles = xy[:, hip], xy[:, knee], xy[:, ankle]
    angs = [_angle(hips[i], knees[i], ankles[i]) for i in range(lo, hi)
            if np.all(np.isfinite([hips[i], knees[i], ankles[i]]))]
    return min(angs) if angs else None


def serve_values(tr, ev, rh: bool, rk, racket_frame, px_per_m, m: dict) -> None:
    """Append one accepted serve's values to `m`, keyed by metric name.

    The loop body of `main`, lifted out so `fixtures.py` can use the real
    arithmetic as the oracle for the Android port instead of a copy of it.
    """
    W, E, S = ((pose.R_WRIST, pose.R_ELBOW, pose.R_SHOULDER) if rh
               else (pose.L_WRIST, pose.L_ELBOW, pose.L_SHOULDER))
    OPP_S = pose.L_SHOULDER if rh else pose.R_SHOULDER
    HIP, KNEE, ANKLE = ((pose.R_HIP, pose.R_KNEE, pose.R_ANKLE) if rh
                        else (pose.L_HIP, pose.L_KNEE, pose.L_ANKLE))
    torso = float(np.nanmedian(tr.torso_length()))
    # Smooth exactly as events.detect does. Reading raw landmarks here
    # gives a different number for the same quantity the detector acted
    # on -- rear drop angles reported up to 153 deg despite a 90 deg
    # rejection gate, purely from that mismatch.
    xy = tr.xy.copy()
    for j in {S, E, W, OPP_S, HIP, KNEE, ANKLE, pose.NOSE,
              pose.L_SHOULDER, pose.R_SHOULDER, pose.L_HIP, pose.R_HIP}:
        xy[:, j] = events._smooth(tr.xy[:, j])
    legs.without_lost(xy, tr.xy, HIP, KNEE, ANKLE)
    idx = lambda name: ev.frames[name] - tr.start_frame  # noqa: E731

    def at(name, j):
        i = idx(name)
        return xy[i, j] if 0 <= i < tr.n_frames else np.full(2, np.nan)

    t_sh, t_el = at("trophy", S), at("trophy", E)
    t_osh = at("trophy", OPP_S)
    t_hip, t_kn, t_an = at("trophy", HIP), at("trophy", KNEE), at("trophy", ANKLE)
    c_sh, c_wr, c_el = at("contact", S), at("contact", W), at("contact", E)
    c_hip, c_an = at("contact", HIP), at("contact", ANKLE)

    # Image y grows downward, so (shoulder - point) is positive when the
    # point sits ABOVE the shoulder.
    if np.all(np.isfinite([t_sh, t_el])):
        m["trophy_elbow_h"].append((t_sh[1] - t_el[1]) / torso)
    if np.all(np.isfinite([t_hip, t_kn, t_an])):
        m["trophy_knee_ang"].append(_angle(t_hip, t_kn, t_an))
    if np.all(np.isfinite([t_sh, t_osh])):
        m["trophy_shoulder_tilt"].append(
            float(np.degrees(np.arctan2(t_sh[1] - t_osh[1],
                                        abs(t_sh[0] - t_osh[0]) + 1e-6))))
    # Where is the racket arm at the moment the tossing arm peaks? A
    # textbook trophy has the elbow already folded to ~90-100 deg by then;
    # a straight arm means the racket side is arriving late.
    #
    # Deliberately measured at the toss arm's own peak, NOT at the
    # detected trophy frame. Trophy is now anchored to the toss arm, so
    # anything measured there would be partly circular.
    TW = pose.L_WRIST if rh else pose.R_WRIST
    TS = pose.L_SHOULDER if rh else pose.R_SHOULDER
    if "racket_drop" in ev.frames:
        h = (xy[:, TS, 1] - xy[:, TW, 1]) / torso
        lo = max(0, idx("contact") - int(1.3 * tr.fps))
        hi = ev.fold - tr.start_frame
        # `_smooth` returns all-NaN for a landmark seen fewer than 9
        # times in the window, and np.nanargmax raises on an all-NaN
        # slice rather than returning NaN -- so this is a crash, not a
        # bad number. The tossing arm is the landmark most likely to hit
        # it: from behind its visibility runs ~0.27 against ~0.98 from
        # the side, which is why events.detect falls back to the elbow
        # alone there.
        if hi > lo and np.isfinite(h[lo:hi]).any():
            pk = lo + int(np.nanargmax(h[lo:hi]))
            a = _angle(xy[pk, S], xy[pk, E], xy[pk, W])
            if np.isfinite(a):
                m["trophy_toss_arm"].append(float(a))

    if "racket_drop" in ev.frames:
        i = ev.fold - tr.start_frame
        d_sh, d_el, d_wr = xy[i, S], xy[i, E], xy[i, W]
        if np.all(np.isfinite([d_sh, d_el, d_wr])):
            m["drop_elbow_ang"].append(_angle(d_sh, d_el, d_wr))

        # The position-based measurement the elbow angle could never
        # give at all -- how far below the shoulder the racket itself
        # actually reaches, in the player's own scale. `tip_at` reads
        # off the same filled track `refine_drop` chose this frame
        # from, so a drop frame `refine_drop` picked from an
        # interpolated gap gets its position from that same
        # interpolation, not a fresh guess.
        #
        # Only when `refine_drop` supplied the frame. `drop_elbow_ang` above is
        # the measurement that survives a missing racket frame; this one does
        # not.
        if rk is not None and racket_frame is not None:
            tip = racket.tip_at(rk, ev.frames["racket_drop"])
            if tip is not None and np.isfinite(d_sh[1]):
                m["racket_drop_depth"].append((d_sh[1] - tip[1]) / torso)

    if rk is not None:
        speed = racket.peak_head_speed(rk, tr.fps, torso, px_per_m=px_per_m)
        if speed is not None:
            m["racket_head_speed_torso"].append(speed.speed_torso)
            if speed.speed_ms is not None:
                m["racket_head_speed_kmh"].append(speed.speed_ms * 3.6)

    if np.all(np.isfinite([c_sh, c_wr])):
        m["contact_wrist_h"].append((c_sh[1] - c_wr[1]) / torso)
    if np.all(np.isfinite([c_sh, c_el, c_wr])):
        m["contact_elbow_ang"].append(_angle(c_sh, c_el, c_wr))
    if np.all(np.isfinite([c_hip, c_an])):
        m["contact_x_lean"].append((c_hip[0] - c_an[0]) / torso)

    # Trunk lean at the trophy: the line from the hip midpoint to the shoulder
    # midpoint against vertical. An angle, so no torso scale enters it, and the
    # midpoints are taken directly, not through `pose._nanmean`. Unsigned,
    # because which way "forward" points in the image depends on which side of
    # the court the camera stood.
    tl = [at("trophy", j) for j in (pose.L_SHOULDER, pose.R_SHOULDER,
                                    pose.L_HIP, pose.R_HIP)]
    if np.all(np.isfinite(tl)):
        sh_mid, hp_mid = (tl[0] + tl[1]) / 2, (tl[2] + tl[3]) / 2
        dx, dy = sh_mid[0] - hp_mid[0], hp_mid[1] - sh_mid[1]
        if dy > 0:
            m["trophy_trunk_tilt"].append(float(np.degrees(np.arctan2(abs(dx), dy))))

    bend = deepest_knee(xy, idx("contact"), tr.fps, rh)
    if bend is not None:
        m["min_knee_ang"].append(bend)


def warnings_for(m: dict[str, list[float]], torso_px: float,
                 px_per_m: float | None, toss_csv="") -> dict[str, str]:
    """Which of this session's metrics should not be believed, and why."""
    key = "racket_head_speed_kmh"
    why = [w for w in (ball.scale_verdict(toss_csv, torso_px, px_per_m),
                       racket.head_speed_flag(m.get(key, []))) if w]
    return {key: "; ".join(why)} if why and m.get(key) else {}


def write_csv(dest: Path, m: dict[str, list[float]],
              warnings: dict[str, str] | None = None,
              reading: dict[str, float] | None = None) -> Path:
    """metrics.csv: one row per metric with three or more serves.

    A function of its own so `fixtures.py` can hand the Android port the
    exact bytes -- rounding to 3 d.p. and Python's float repr are the format.

    `reading` is each metric's margin for one serve (tennis/readings.py); the
    column is there only when the serves were read more than once.
    """
    warnings, reading = warnings or {}, reading or {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "median", "iqr", "min", "max", "n"]
                   + (["reading"] if reading else [])
                   + (["warning"] if warnings else []))
        for key, (name, _, _) in LABELS.items():
            v = np.array(m.get(key, []))
            if v.size < 3:
                continue
            w.writerow([name, round(float(np.median(v)), 3), round(stats.iqr(v), 3),
                        round(float(v.min()), 3), round(float(v.max()), 3), v.size]
                       + ([round(reading[key], 3) if key in reading else ""]
                          if reading else [])
                       + ([warnings.get(key, "")] if warnings else []))
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--reject", default="")
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the table, write nothing")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the CSV here instead of the session's own "
                         "metrics.csv")
    args = ap.parse_args()

    info = videoio.probe(args.video)
    out_dir = ROOT / "output" / info.stem
    clock = events.clock_for(out_dir, info.fps)
    rows = {int(r["index"]): r
            for r in csv.DictReader(open(out_dir / "serves.csv"))}
    tracks = pose.load(ROOT / "cache" / info.stem / "pose.npz")
    dropped = session.rejected(out_dir, args.reject)

    racket_tracks = {t.serve_index: t for t in
                     racket.load(ROOT / "cache" / info.stem / "racket.npz")}
    toss_path = out_dir / "toss.csv"
    px_per_m = ball.scale_from_toss_csv(toss_path)

    rh = not args.left_handed
    W, E, S = ((pose.R_WRIST, pose.R_ELBOW, pose.R_SHOULDER) if rh
               else (pose.L_WRIST, pose.L_ELBOW, pose.L_SHOULDER))
    OPP_S = pose.L_SHOULDER if rh else pose.R_SHOULDER
    HIP, KNEE, ANKLE = ((pose.R_HIP, pose.R_KNEE, pose.R_ANKLE) if rh
                        else (pose.L_HIP, pose.L_KNEE, pose.L_ANKLE))

    m: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    torsos: list[float] = []
    used: set[int] = set()

    for tr in tracks:
        if tr.serve_index in dropped or tr.serve_index not in rows:
            continue
        ev = events.detect(tr, clock.contact(rows[tr.serve_index]),
                           right_handed=rh, audio_offset=0)
        if ev.rejected or "trophy" not in ev.frames:
            continue

        # Replace the elbow-based racket_drop frame with the racket's own, when
        # there is enough coverage to trust it -- same correction pass2.py
        # applies before extracting stills, so this number and the picture
        # agree.
        rk = racket_tracks.get(tr.serve_index)
        racket_frame = None
        if "racket_drop" in ev.frames:
            racket_frame = racket.refine_drop(ev, rk)
            if racket_frame is not None:
                ev.drop_seen(racket_frame)

        serve_values(tr, ev, rh, rk, racket_frame, px_per_m, m)
        torsos.append(float(np.nanmedian(tr.torso_length())))
        used.add(tr.serve_index)

    torso_px = float(np.nanmedian(torsos)) if torsos else float("nan")
    if px_per_m:
        why = ball.scale_verdict(toss_path, torso_px, px_per_m)
        if why:
            print(f"  ! {why}\n")
    warnings = warnings_for(m, torso_px, px_per_m, toss_path)

    # Shoulder tilt is projected away from behind, so it is withheld there.
    if info.angle == "rear":
        m["trophy_shoulder_tilt"] = []
    # The trunk's forward lean is the depth axis from behind.
    if info.angle != "side":
        m["trophy_trunk_tilt"] = []


    # Two standard deviations of one serve's reading. The two metrics read off
    # the racket have none: the racket is tracked once.
    reading = readings.read_csv(out_dir / "readings.csv", used)

    n = max((len(v) for v in m.values()), default=0)
    print(f"{info.stem}   {n} serves\n")
    print(f"{'metric':<34} {'median':>8} {'+/-':>7} {'IQR':>8} {'range':>15}  note")
    print("-" * 92)
    for key, (name, unit, note) in LABELS.items():
        v = np.array(m[key])
        if v.size < 3:
            continue
        print(f"{name:<34} {np.median(v):>8.2f} "
              f"{stats.margin(stats.iqr(v), v.size, reading.get(key, 0)):>7.2f} "
              f"{stats.iqr(v):>8.2f} "
              f"{v.min():>7.1f}..{v.max():<7.1f} {note}"
              + (f"  ! {warnings[key]}" if key in warnings else ""))

    if args.dry_run:
        print(f"\n  --dry-run: {out_dir/'metrics.csv'} left alone")
        return 0

    dest = write_csv(args.out or (out_dir / "metrics.csv"), m, warnings, reading)
    print(f"\n  {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
