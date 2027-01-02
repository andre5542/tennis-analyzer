#!/usr/bin/env python
"""Parity-harness fixtures for the Android port (ANDROID.md).

    .venv/bin/python fixtures.py --dsp
    .venv/bin/python fixtures.py --check    # are the committed ones still true?
    .venv/bin/python fixtures.py --clip data/side_XXXX.mp4

--dsp writes synthetic, scipy/numpy-oracle fixtures for the numeric kernels
the Kotlin engine has to reproduce: Butterworth SOS design, sosfilt, band
envelopes, find_peaks, Savitzky-Golay, polyfit, and segment.py's clustering
end to end (oracle there is the real tennis/segment.py, not scipy). No
footage needed. Written under android/engine/src/test/resources/ and safe to
commit -- everything in it is generated from a fixed seed, not from the player's
footage.

--clip is a thin reader of one session's existing cache/output. It must not
recompute anything upstream of what pass1/pass2/report already wrote to
disk, or it stops being an oracle for what the desktop actually produced.
Written under output/<stem>/fixtures_android.json, which is gitignored --
real footage numbers do not belong in the repo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

import metrics
from tennis import audio, ball, crop, events, pose, segment, timing, videoio

ROOT = Path(__file__).parent
RESOURCES = ROOT / "android" / "engine" / "src" / "test" / "resources"

SEED = 20260830

# The desktop's "torso" over the real shoulder-to-hip distance.
DESKTOP_TORSO = events.LEGACY_TORSO_RATIO


def _json_default(o):
    """Cache round-trips through np.float32; JSON only knows python floats."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _write(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_json_default))
    return path


def _arr(a) -> list:
    """JSON has no ndarray. Round-trips through a plain nested list."""
    return np.asarray(a, dtype=float).tolist()


# --------------------------------------------------------------------------
# --dsp: kernel fixtures, scipy/numpy as the oracle
# --------------------------------------------------------------------------

def _butterworth_fixtures() -> dict:
    """SOS coefficients for both bands, at both sample rates in the corpus.

    audio.py's exact call: order 4, band-pass, high edge clamped to 0.99 of
    Nyquist. Both 44100 and 48000 Hz appear in the footage (different phones,
    different AAC decoders), and the two edges are close enough to Nyquist at
    48 kHz that the clamp is not a formality -- HIGH_BAND's 9000 Hz is 0.375
    of Nyquist at 48 kHz but would be 0.408 at 44.1 kHz, nowhere near the
    clamp, so both rates are worth checking independently.
    """
    cases = []
    for sr in (44100, 48000):
        for name, band in (("low", audio.LOW_BAND), ("high", audio.HIGH_BAND)):
            lo, hi = band
            nyq = sr / 2
            sos = signal.butter(4, [lo / nyq, min(hi / nyq, 0.99)],
                                btype="band", output="sos")
            cases.append({
                "sample_rate": sr, "band_name": name,
                "band_hz": list(band), "order": 4,
                "sos": _arr(sos),
            })
    return {"cases": cases}


def _sosfilt_fixtures() -> dict:
    """sosfilt applied to a fixed noise signal and a fixed impulse.

    Both at HIGH_BAND / 44100, the pair every serve's onset detection runs
    through. Noise exercises the general case; the impulse response is the
    cheapest possible check that a port has the section order and the
    direct-form-II-transposed state update right.
    """
    rng = np.random.default_rng(SEED)
    sr = 44100
    lo, hi = audio.HIGH_BAND
    nyq = sr / 2
    sos = signal.butter(4, [lo / nyq, min(hi / nyq, 0.99)],
                        btype="band", output="sos")

    noise = rng.standard_normal(4096).astype(np.float64)
    noise_out = signal.sosfilt(sos, noise)

    impulse = np.zeros(2048)
    impulse[100] = 1.0
    impulse_out = signal.sosfilt(sos, impulse)

    return {
        "sample_rate": sr, "band_hz": list(audio.HIGH_BAND),
        "sos": _arr(sos),
        "noise_input": _arr(noise), "noise_output": _arr(noise_out),
        "impulse_input": _arr(impulse), "impulse_output": _arr(impulse_out),
    }


def _band_envelope_fixtures() -> dict:
    """audio._band_envelope end to end: SOS design, sosfilt, hop-RMS.

    Calls the real function rather than re-deriving it, so this fixture is
    the actual kernel boundary the Kotlin port has to sit behind -- the input
    is a signal, the output is what `_band_envelope` returns, and nothing in
    between is assumed.
    """
    rng = np.random.default_rng(SEED)
    sr = 44100
    n = audio.HOP * 40
    x = rng.standard_normal(n).astype(np.float64) * 0.05
    # Two sharp broadband clicks, standing in for a bounce and a strike --
    # enough to check the envelope actually rises where energy is added.
    x[audio.HOP * 10] += 3.0
    x[audio.HOP * 25] += 3.0

    cases = []
    for name, band in (("low", audio.LOW_BAND), ("high", audio.HIGH_BAND)):
        env = audio._band_envelope(x, sr, band)
        cases.append({"band_name": name, "band_hz": list(band),
                      "envelope": _arr(env)})
    return {"sample_rate": sr, "hop": audio.HOP, "input": _arr(x),
            "cases": cases}


def _find_peaks_fixtures() -> dict:
    """scipy.signal.find_peaks with the exact height/distance shape
    audio.find_transients uses: a percentile-derived height and a
    minimum-separation distance in hops.
    """
    rng = np.random.default_rng(SEED)
    n = 400
    onset = rng.random(n) * 0.1
    peak_positions = [20, 45, 46, 120, 121, 122, 250, 390]
    peak_heights = [0.9, 0.6, 0.95, 0.7, 0.5, 0.55, 0.8, 0.85]
    for p, h in zip(peak_positions, peak_heights):
        onset[p] = h

    percentile = 97.0
    threshold = float(np.percentile(onset, percentile))
    min_separation_hops = 6
    peaks, props = signal.find_peaks(
        onset, height=threshold, distance=max(1, min_separation_hops))

    return {
        "onset": _arr(onset), "percentile": percentile,
        "threshold": threshold, "distance": min_separation_hops,
        "expected_peak_indices": [int(p) for p in peaks],
        "expected_peak_heights": [float(h) for h in props["peak_heights"]],
    }


def _savgol_fixtures() -> dict:
    """events._smooth's exact call: window 7, polyorder 2, axis 0, on a
    (T, 2) array -- the shape a landmark's (x, y) track takes once gaps are
    interpolated. strokes.py also uses (7, 2) and (w, 2) with a variable w
    for its ball-speed smoothing; the w=7 case covers both call sites.
    """
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 4 * np.pi, 60)
    clean = np.column_stack([np.sin(t) * 50 + 400, np.cos(t) * 30 + 600])
    noisy = clean + rng.standard_normal(clean.shape) * 2.0

    out7 = signal.savgol_filter(noisy, window_length=7, polyorder=2, axis=0)
    out5 = signal.savgol_filter(noisy, window_length=5, polyorder=2, axis=0)

    return {
        "input": _arr(noisy),
        "cases": [
            {"window_length": 7, "polyorder": 2, "output": _arr(out7)},
            {"window_length": 5, "polyorder": 2, "output": _arr(out5)},
        ],
    }


def _polyfit_fixtures() -> dict:
    """The three np.polyfit(..., 2) shapes actually called on this data:

    - free 3-parameter parabola (ball.py toss arc, first pass)
    - 2-parameter fit with the quadratic term pinned to a known px_per_m
      (ball.py, once the camera's own scale is known)
    - the ballspeed.py decay fit, same free 3-parameter shape but framed as
      c, b, _ = polyfit(t, s, 2) -- i.e. highest power first, which a port
      has to get the coefficient order right for or silently swap b and c.
    """
    rng = np.random.default_rng(SEED)

    # Free parabola: a toss arc, frame vs. pixel-y, with realistic noise.
    f = np.arange(30, 55, dtype=float)
    true_coef = np.array([0.8, -60.0, 1200.0])
    y = np.polyval(true_coef, f) + rng.standard_normal(f.shape) * 1.5
    free_coef = np.polyfit(f, y, 2)

    # Pinned quadratic term: the same arc, but only (b, c) are fit, against
    # y - fixed_a * f**2, exactly as _fit_parabola does when px_per_m is known.
    fixed_a = 0.8
    b, c = np.polyfit(f, y - fixed_a * f ** 2, 1)

    # Ball-speed decay fit: heading-projected distance vs. frames-from-contact.
    t = np.arange(-6, 6, dtype=float)
    decay_coef = np.array([-0.02, 1.4, 0.0])
    s = np.polyval(decay_coef, t) + rng.standard_normal(t.shape) * 0.05
    decay_fit = np.polyfit(t, s, 2)

    return {
        "free_parabola": {"f": _arr(f), "y": _arr(y),
                          "expected_coef": _arr(free_coef)},
        "pinned_parabola": {"f": _arr(f), "y": _arr(y), "fixed_a": fixed_a,
                            "expected_b": float(b), "expected_c": float(c)},
        "decay_fit": {"t": _arr(t), "s": _arr(s),
                     "expected_coef_highest_first": _arr(decay_fit)},
    }


# --------------------------------------------------------------------------
# --dsp: segment.py end to end, real segment.py as the oracle
# --------------------------------------------------------------------------

def _mk(time: float, strength: float, hf_ratio: float = 3.0) -> audio.Transient:
    return audio.Transient(time=time, strength=strength, hf_ratio=hf_ratio)


def _segment_case(name: str, transients: list, gap: float,
                  min_strength: float, note: str) -> dict:
    """Run the real _group/_cluster and record what they did.

    `picks` is the contact _cluster's caller (score_transients) would choose
    for each final sub-group -- max(strength) -- since that is the other half
    of "clusters, splits, and picks" the plan asks this fixture to cover, and
    it needs no motion trace to define.
    """
    groups = segment._group(transients, gap=gap, min_strength=min_strength)
    clustered = [segment._split(g, gap) for g in groups]
    final = [sub for subs in clustered for sub in subs]

    def times(g):
        return [round(t.time, 6) for t in g]

    return {
        "name": name, "note": note, "gap": gap, "min_strength": min_strength,
        "input": [{"time": t.time, "strength": t.strength,
                   "hf_ratio": t.hf_ratio} for t in transients],
        "expected_groups": [times(g) for g in groups],
        "expected_subgroups": [times(g) for g in final],
        "expected_picks": [round(max(g, key=lambda t: t.strength).time, 6)
                           for g in final],
    }


def _segment_fixtures() -> dict:
    gap = 1.6
    min_strength = 0.45

    cases = []

    # One clean serve: three transients (bounce, bounce, strike) well inside
    # one gap-bounded group, one obvious strength peak, no split needed.
    cases.append(_segment_case(
        "single_serve_no_split",
        [_mk(10.0, 0.50, 1.5), _mk(10.4, 0.48, 1.4), _mk(10.9, 0.90, 6.0)],
        gap, min_strength,
        "One group, one strike -- _split must return it unchanged."))

    # Every consecutive pair here is under `gap` (so `_group` keeps it as one
    # run) while the two strikes themselves are 1.70s apart, over `gap`.
    cases.append(_segment_case(
        "two_strikes_one_group",
        [_mk(20.00, 0.58, 1.3), _mk(20.35, 0.49, 1.2),
         _mk(20.70, 0.85, 6.5), _mk(22.00, 0.50, 1.4),
         _mk(22.40, 0.83, 6.2)],
        gap, min_strength,
        "Consecutive gaps (0.35, 0.35, 1.30, 0.40) all stay under `gap` so "
        "`_group` keeps this as ONE run, but the two strikes at 20.70 and "
        "22.40 are 1.70s apart -- over `gap` -- so `_split` must still "
        "break it into two sub-groups, each keeping its own strike as the "
        "pick, even though `_group` alone could not see the two serves."))

    cases.append(_segment_case(
        "assign_to_suppressor_not_nearest",
        [_mk(30.00, 0.90, 6.0),   # peak A -- the true suppressor
         _mk(31.30, 0.70, 5.0),   # nearer in time to B, but louder than B
         _mk(31.75, 0.60, 1.2)],  # peak B -- nearest by raw distance, weakest
        gap, min_strength,
        "31.30 is 0.45s from B (31.75) and 1.30s from A (30.00) -- nearest "
        "by raw distance is B -- but it is louder (0.70) than B (0.60), so "
        "NMS suppresses it under A and it must be assigned to A's "
        "sub-group. A nearest-neighbour assignment would instead put it "
        "with B, and B's own max(strength) would then report 31.30 as B's "
        "contact instead of the real 31.75."))

    # A lone transient: _split's len(group) < 2 short-circuit.
    cases.append(_segment_case(
        "single_transient",
        [_mk(40.0, 0.5, 2.0)], gap, min_strength,
        "Nothing to split -- returns the group unchanged."))

    # Two transients too close together to both survive NMS as distinct
    # peaks: _split's len(peaks) < 2 fallback.
    cases.append(_segment_case(
        "two_transients_collapse_to_one_peak",
        [_mk(50.0, 0.70, 3.0), _mk(50.5, 0.55, 2.0)], gap, min_strength,
        "Both within `gap` of the stronger one -- NMS leaves a single peak, "
        "so _split falls back to returning the whole group unsplit."))

    # min_strength floor: a weak transient must never form its own group.
    cases.append(_segment_case(
        "weak_transient_filtered_before_grouping",
        [_mk(60.0, 0.90, 6.0), _mk(61.0, 0.10, 1.0), _mk(63.0, 0.85, 5.5)],
        gap, min_strength,
        "The 0.10 transient is below min_strength and must not appear in "
        "any expected_group or expected_subgroup, and must not merge the "
        "two real strikes into one run just by existing between them."))

    return {"gap": gap, "min_strength": min_strength, "cases": cases}



# --------------------------------------------------------------------------
# --dsp: events.detect end to end, real events.py as the oracle
# --------------------------------------------------------------------------

def _interp_kf(kf, t):
    ts, vs = zip(*kf)
    return np.interp(t, ts, vs)


def _synth_serve(fps: float, *, seed: int, right_handed: bool = True,
                 noise: float = 1.0, drop_flex: float = 40.0,
                 contact_theta: float = -90.0, swing: bool = True,
                 toss_vis: float = 0.9, contact_vis: float = 0.95,
                 nan_frames: tuple = (), nan_fraction: float = 0.0,
                 start_frame: int = 1000, pace: float = 1.0):
    """A scripted serve as a PoseTrack, in the units the real tracker emits
    (float32 pixels, y down). Keyframes are in SECONDS about contact so the
    same script exists at every fps. Not a good serve, a *legible* one: the
    stance is folded (the hysteresis trap), the arm extends at toss release,
    folds to a trophy, drops, and comes up to contact overhead.
    """
    rng = np.random.default_rng(seed)
    pre, post = 2.0, 0.8
    contact_i = int(round(pre * fps))
    n = contact_i + int(round(post * fps))
    t = (np.arange(n) - contact_i) / fps

    flex_kf = [(-2.0, 80), (-1.25, 80), (-1.0, 175), (-0.7, 170), (-0.55, 100),
               (-0.35, drop_flex), (-0.08, 100), (0.0, 170), (0.15, 150),
               (0.4, 100), (1.0, 100)]
    theta_kf = [(-2.0, 85), (-1.25, 85), (-1.0, -60), (-0.7, -20), (-0.5, -10),
                (-0.3, 40), (-0.08, -40), (0.0, contact_theta), (0.2, -30),
                (0.45, 60), (1.0, 60)]
    if contact_theta > -45:   # a low swing: the whole approach stays below the nose
        theta_kf = [(-2.0, 85), (-1.25, 85), (-1.0, 20), (-0.3, 40),
                    (-0.08, 25), (0.0, contact_theta), (0.2, 30), (1.0, 60)]
    if not swing:
        flex_kf = [(-2.0, 80), (1.0, 80)]
        theta_kf = [(-2.0, 85), (1.0, 85)]
    # `pace` below 1 plays the arm's part of the script slower about contact.
    flex = np.radians(_interp_kf(flex_kf, t * pace))
    theta = np.radians(_interp_kf(theta_kf, t * pace))

    torso = 70.0
    sh = np.array([400.0, 300.0]) if right_handed else np.array([380.0, 300.0])
    sh_other = np.array([380.0, 300.0]) if right_handed else np.array([400.0, 300.0])
    el = sh + 75.0 * np.column_stack([np.cos(theta), np.sin(theta)])
    f = theta + np.pi + flex
    wr = el + 95.0 * np.column_stack([np.cos(f), np.sin(f)])

    toss_kf = [(-2.0, -0.8), (-1.25, -0.5), (-1.0, 0.2), (-0.7, 1.0),
               (-0.4, 1.1), (-0.2, 0.6), (0.0, 0.0), (0.3, -0.6), (1.0, -0.6)]
    toss_wr = np.column_stack([
        sh_other[0] + 15.0 + 0 * t,
        sh_other[1] - torso * _interp_kf(toss_kf, t)])

    xy = np.full((n, pose.N_LANDMARKS, 2), np.nan)
    vis = np.full((n, pose.N_LANDMARKS), 0.9)
    sway = np.column_stack([2.0 * np.sin(t * 2), 1.0 * np.cos(t * 3)])
    hit = (pose.R_SHOULDER, pose.R_ELBOW, pose.R_WRIST) if right_handed else \
          (pose.L_SHOULDER, pose.L_ELBOW, pose.L_WRIST)
    oth_sh = pose.L_SHOULDER if right_handed else pose.R_SHOULDER
    oth_wr = pose.L_WRIST if right_handed else pose.R_WRIST
    xy[:, hit[0]] = sh + sway
    xy[:, hit[1]] = el + sway
    xy[:, hit[2]] = wr + sway
    xy[:, oth_sh] = sh_other + sway
    xy[:, oth_wr] = toss_wr + sway
    xy[:, pose.NOSE] = np.array([390.0, 260.0]) + sway
    hip_r = np.array([400.0, 370.0]); hip_l = np.array([380.0, 370.0])
    xy[:, pose.R_HIP] = hip_r + sway
    xy[:, pose.L_HIP] = hip_l + sway
    # Legs, so the knee metrics have something to read: a crouch centred just
    # before the drop, from a straight-ish stance. Added after the events
    # cases were first generated; the draw below is unchanged (the noise array
    # was always full-size), so every events expectation is byte-identical.
    bend = np.exp(-(((t + 0.5) / 0.4) ** 2))
    for hip, knee_lm, ankle_lm, side in ((hip_r, pose.R_KNEE, pose.R_ANKLE, 1.0),
                                         (hip_l, pose.L_KNEE, pose.L_ANKLE, -1.0)):
        knee = hip + np.column_stack([side * 8 + 28 * bend, 55 - 6 * bend + 0 * t])
        ankle = knee + np.column_stack([-22 * bend + 0 * t, 52 + 0 * t])
        xy[:, knee_lm] = knee + sway
        xy[:, ankle_lm] = ankle + sway
    xy += rng.standard_normal(xy.shape) * noise
    vis[:, oth_wr] = toss_vis
    vis[contact_i, hit[2]] = contact_vis

    gone = list(nan_frames)
    if nan_fraction:
        gone += list(rng.choice(n, int(n * nan_fraction), replace=False))
    for g in gone:
        xy[g] = np.nan
        vis[g] = np.nan
    return pose.PoseTrack(serve_index=1, start_frame=start_frame, fps=fps,
                          xy=xy.astype(np.float32),
                          visibility=vis.astype(np.float32),
                          roi=(0, 0, 0, 0)), contact_i


def _true_nanmean(a: np.ndarray) -> np.ndarray:
    """What pose._nanmean is meant to compute: the mean over the landmark axis
    (axis 1), NaN where every landmark is NaN.
    """
    valid = np.isfinite(a).any(axis=1)          # (T, 2): per coordinate
    out = np.full((a.shape[0], a.shape[2]), np.nan, np.float32)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(a, axis=1) if valid.any() else out
    out[valid] = m[valid]
    return out


def _stats_fixtures() -> dict:
    """tennis/stats.py as the oracle. Sizes 1-41 cover every n % 4, where the
    nearest-rank estimator the desktop used to have disagreed with this one."""
    from tennis import stats
    rng = np.random.default_rng(SEED + 7)
    cases = []
    for n in list(range(1, 14)) + [17, 22, 41]:
        v = rng.normal(0.0, 3.0, n).round(4)
        q1, q3 = stats.quartiles(v)
        cases.append({"values": v.tolist(), "median": float(np.median(v)),
                      "q1": q1, "q3": q3, "iqr": stats.iqr(v)})
    cases.append({"values": [2.5] * 5, "median": 2.5, "q1": 2.5, "q3": 2.5, "iqr": 0.0})
    return {"cases": cases}


def _events_fixtures() -> dict:
    cases = []
    _real_nanmean = pose._nanmean
    pose._nanmean = _true_nanmean
    # The two gates denominated in torsos, converted along with the torso; see
    # Events.kt, DESKTOP_TORSO.
    _real_rise = events.MIN_OVERHEAD_RISE
    events.MIN_OVERHEAD_RISE = _real_rise * DESKTOP_TORSO

    def add(name, fps, *, note, right_handed=True, audio_offset=None,
            audio_shift=0, **kw):
        track, ci = _synth_serve(fps, right_handed=right_handed, **kw)
        default_off = int(round(events.DEFAULT_AUDIO_OFFSET_S * fps))
        off = default_off if audio_offset is None else audio_offset
        audio_frame = track.start_frame + ci + off + audio_shift
        ev = events.detect(track, audio_frame, right_handed=right_handed,
                           audio_offset=audio_offset,
                           min_peak_speed=events.MIN_PEAK_SPEED * DESKTOP_TORSO)
        lm = sorted({pose.NOSE, pose.L_SHOULDER, pose.R_SHOULDER, pose.L_ELBOW,
                     pose.R_ELBOW, pose.L_WRIST, pose.R_WRIST, pose.L_HIP,
                     pose.R_HIP, pose.L_KNEE, pose.R_KNEE, pose.L_ANKLE,
                     pose.R_ANKLE})
        # metrics.py's own per-serve arithmetic, same gate as its main().
        mvals: dict[str, float] = {}
        if not ev.rejected and "trophy" in ev.frames:
            acc: dict[str, list] = {k: [] for k in metrics.METRIC_KEYS}
            metrics.serve_values(track, ev, right_handed, None, None, None, acc)
            mvals = {k: v[0] for k, v in acc.items() if v}

        def nn(a):  # NaN is not JSON; null reads back as NaN
            return [None if not np.isfinite(v) else float(v) for v in a]
        cases.append({
            "name": name, "note": note, "fps": fps,
            "start_frame": track.start_frame, "n_frames": track.n_frames,
            "right_handed": right_handed, "audio_frame": audio_frame,
            "audio_offset": audio_offset,
            "landmarks": lm,
            "xy": {str(k): [nn(r) for r in track.xy[:, k].astype(float)] for k in lm},
            "visibility": {str(k): nn(track.visibility[:, k].astype(float)) for k in lm},
            "expected": {
                "contact": ev.contact, "frames": ev.frames, "fold": ev.fold,
                "peak_speed": ev.peak_speed, "rejected": ev.rejected,
                "shallow_drop": ev.shallow_drop,
                "drop_angle": None if not np.isfinite(ev.drop_angle) else ev.drop_angle,
                "metrics": mvals,
            },
        })

    add("clean-60", 60, seed=1, note="the whole path at 60 fps, right-handed")
    add("clean-30", 30, seed=2, note="same script at 30 fps; seconds-denominated windows")
    add("left-handed", 60, seed=3, right_handed=False, note="mirrored roles")
    add("gaps", 60, seed=4, nan_frames=(70, 71, 72, 73, 95, 96, 120),
        note="dropped frames are interpolated before smoothing")
    add("rear-toss-arm", 60, seed=5, toss_vis=0.27,
        note="toss arm unseen: trophy falls back to the elbow alone")
    add("shallow-overhead", 60, seed=6, drop_flex=105.0,
        note="no racket drop but overhead: kept, shallow_drop set")
    add("not-overhead", 60, seed=7, drop_flex=105.0, contact_theta=-20.0,
        note="shallow drop and never overhead: rejected")
    add("slow-swing", 60, seed=8, swing=False, note="no swing: slow-swing rejection")
    add("low-visibility", 60, seed=9, contact_vis=0.6,
        note="wrist unseen at contact: withheld")
    add("sparse", 60, seed=10, nan_fraction=0.45, note="detection_rate < 0.7")
    add("explicit-offset", 60, seed=11, audio_offset=3,
        note="an explicit frame count beats the seconds default")
    add("late-audio", 60, seed=12, audio_shift=400,
        note="contact far outside the window")
    add("early-audio", 60, seed=13, audio_shift=-400,
        note="contact before the window")
    add("gentle-swing", 60, seed=14, pace=0.55,
        note="6-8 true torso/s: a slow real serve, kept once the gate is in "
             "the same torso as the speed")
    for k in range(6):
        fps = (30, 60)[k % 2]
        add(f"noisy-{k}", fps, seed=100 + k, noise=2.5, nan_fraction=0.08,
            drop_flex=float(30 + 12 * k), right_handed=bool(k % 3),
            audio_shift=k - 2, note="noise, gaps and varied drop depth")
    pose._nanmean = _real_nanmean
    events.MIN_OVERHEAD_RISE = _real_rise
    return {"cases": cases}


def tossed(rng, fps: float, strike: float, *, ppm: float = 165.0,
           seconds: float = 1.6, lost: int = 0, fence: bool = False,
           junk: int = 3, seen: float = 0.95, off: float = 0.0):
    """(sightings, first frame, hitting wrist) of a scripted toss struck at
    `strike`, a frame and a part of one, `ppm` pixels to the metre.

    The ball flies one curve until the strike and is far away a picture later.
    Every picture also offers a few things that are not the ball. `lost` hides
    it for that many pictures before the strike, and `off` ends its flight that
    many metres from the hand.
    """
    n = int(round(seconds * fps))
    first = int(strike) - n + int(0.35 * fps)
    a = timing.GRAVITY * ppm / (2 * fps ** 2)
    apex = strike - 0.45 * fps
    y0, x0 = 260.0, 700.0
    top = y0 - a * (strike - apex) ** 2
    sightings = []
    for f in range(first, first + n):
        here = [(float(rng.uniform(300, 1100)), float(rng.uniform(0, 420)))
                for _ in range(junk)]
        if fence:
            here.append((520.0 + float(rng.normal(0, 0.4)), 210.0))
        if f <= strike - lost and rng.random() < seen:
            y = top + a * (f - apex) ** 2
            if 0 <= y < 420:
                here.insert(int(rng.integers(0, len(here) + 1)),
                            (x0 - 0.4 * (f - apex) + float(rng.normal(0, 0.6)),
                             y + float(rng.normal(0, 0.6))))
        sightings.append(np.array(here, float).reshape(-1, 2))
    hand = np.column_stack([
        np.full(n, x0 + 0.3 * ppm + off * ppm),
        y0 + 0.5 * ppm + 0 * np.arange(n)])
    return sightings, first, hand


def _timing_fixtures() -> dict:
    """tennis/timing.py as the oracle: where a toss ends, and the vote. And the
    racket drop, whose window hangs on the same contact."""
    rng = np.random.default_rng(20)
    tosses = []

    def add(name, fps, strike, *, torso=60.0, height=1080, note, **kw):
        s, first, hand = tossed(rng, fps, strike, **kw)
        s = [np.round(p, 3) for p in s]
        hand = np.round(hand, 3)
        end = timing.toss_end(s, first, fps, hand, torso, height)
        tosses.append({
            "name": name, "note": note, "fps": fps, "first": first,
            # The port measures the true torso; see Metrics.kt, DESKTOP_TORSO.
            "torso": torso / DESKTOP_TORSO, "height": height,
            "sightings": [[list(map(float, q)) for q in p] for p in s],
            "hand": [list(map(float, q)) for q in hand],
            "expected": None if end is None else
            {"frame": end.frame, "n": end.n, "x": end.x, "y": end.y}})

    add("plain-60", 60, 1000.4, note="struck between 1000 and 1001")
    add("plain-30", 30, 1000.7, note="the same at 30 fps")
    add("fence", 30, 1000.2, fence=True, note="a ball stuck in the fence")
    add("busy", 60, 1000.5, junk=10, note="leaves in the wind")
    add("patchy", 60, 1000.3, seen=0.7, note="seen in two pictures of three")
    add("lost-early", 60, 1000.5, lost=9, note="lost in the trees before the strike")
    add("far-from-hand", 60, 1000.5, off=2.0,
        note="the flight ends where no racket is")
    add("no-ball", 30, 1000.5, seen=0.0, note="nothing but leaves")

    votes = []
    for fps, delay, n, slips, wobble in (
            (30, 0.012, 12, 0, 0.0), (30, 0.170, 18, 5, 0.002),
            (60, 0.000, 12, 4, 0.002), (25, -0.02, 6, 0, 0.0),
            (30, 0.010, 2, 0, 0.0), (30, 0.150, 2, 0, 0.0),
            (30, 0.060, 1, 0, 0.0), (60, 0.010, 4, 3, 0.0), (30, 0.0, 0, 0, 0.0)):
        strike = rng.uniform(100, 5000, n)
        last = np.floor(strike).astype(int)
        last[:slips] -= rng.integers(2, 8, slips)
        heard = np.round(strike + fps * (delay + rng.normal(0, 1, n) * wobble), 4)
        ends = [(float(h), int(e)) for h, e in zip(heard, last)]
        d = timing.agree(ends, fps)
        votes.append({"fps": fps, "ends": [list(e) for e in ends],
                      "expected": {"seconds": d.seconds, "serves": d.serves,
                                   "of": d.of}})

    # Where the forearm hangs lowest, off the same clock.
    drops = []
    for fps, low, after in ((30, -4, 0), (60, -8, 0), (60, -9, 114), (240, -31, 0),
                            (25, -9, 0), (25, -1, 0), (30, None, 0)):
        t = (np.arange(3 * fps) - 2 * fps) / fps
        below = t * np.nan if low is None else \
            30 - 400 * np.abs(t - low / fps) + rng.normal(0, 0.5, len(t))
        drops.append({"fps": fps, "contact": 2 * fps, "after": after,
                      "below": [None if np.isnan(v) else float(v) for v in below],
                      "expected": events._lowest_forearm(below, 2 * fps, fps, after)})
    return {"tosses": tosses, "votes": votes, "drops": drops}


def _crop_fixtures() -> dict:
    """tennis/crop.py's `compute` as the oracle, on the scripted serves.

    The box is integers, so a float wobble can flip a truncation. The desktop
    keeps landmarks in float32 and the port works in Double, so every case is
    computed both ways here and kept only where the two agree -- which is the
    answer the Kotlin side has to reproduce.
    """
    import copy

    def both(track, w, h, **kw):
        t64 = copy.copy(track)
        t64.xy = track.xy.astype(np.float64)
        a = crop.compute(track, w, h, **kw).as_tuple()
        b = crop.compute(t64, w, h, **kw).as_tuple()
        if a != b:
            raise SystemExit(f"crop fixture is float-fragile: {a} vs {b}")
        return list(b)

    cases = []

    def add(name, track, w, h, note, frames=None, **kw):
        def nn(a):
            return [None if not np.isfinite(v) else float(v) for v in a]
        lm = sorted({pose.NOSE, pose.L_SHOULDER, pose.R_SHOULDER, pose.L_ELBOW,
                     pose.R_ELBOW, pose.L_WRIST, pose.R_WRIST, pose.L_HIP,
                     pose.R_HIP, pose.L_KNEE, pose.R_KNEE, pose.L_ANKLE,
                     pose.R_ANKLE})
        cases.append({
            "name": name, "note": note, "fps": track.fps,
            "start_frame": track.start_frame, "n_frames": track.n_frames,
            "landmarks": lm,
            "xy": {str(k): [nn(r) for r in track.xy[:, k].astype(float)] for k in lm},
            "visibility": {str(k): nn(track.visibility[:, k].astype(float)) for k in lm},
            "frame_w": w, "frame_h": h, "frames": frames,
            "kwargs": kw,
            "expected": both(track, w, h, frames=frames, **kw),
        })

    base, ci = _synth_serve(60, seed=31)
    add("whole-window", base, 1920, 1080, "every frame measured")
    span = [base.start_frame + ci + d for d in (-40, -25, -8, 0, 12)]
    add("checkpoint-span", base, 1920, 1080, "measured over the checkpoint frames only",
        frames=span)
    add("frames-outside", base, 1920, 1080,
        "frames that all miss the track fall back to the whole window",
        frames=[1, 2, 3])
    add("tight-frame", base, 640, 420,
        "the box slides back inside a small frame and is capped to it")
    add("other-factors", base, 1280, 720, "height_factor and head_bias passed",
        height_factor=1.9, head_bias=0.5)
    noisy, _ = _synth_serve(30, seed=32, noise=3.0, nan_fraction=0.2)
    add("noisy-gaps", noisy, 1920, 1080, "noise and dropped frames")
    left, _ = _synth_serve(60, seed=33, right_handed=False)
    add("left-handed", left, 1080, 1920, "portrait frame")
    nohips, _ = _synth_serve(60, seed=34)
    nohips.xy[:, [pose.L_HIP, pose.R_HIP]] = np.nan
    add("no-hips", nohips, 1920, 1080, "centre falls back to the median x")
    empty, _ = _synth_serve(60, seed=35)
    empty.xy[:] = np.nan
    add("nothing-seen", empty, 1920, 1080, "too few points: the fixed fallback box")
    return {"cases": cases}


def _metrics_csv_fixtures() -> dict:
    """metrics.csv, byte for byte, from `metrics.write_csv` as the oracle."""
    import tempfile as _tf
    rng = np.random.default_rng(SEED + 11)
    engine_keys = ["trophy_elbow_h", "trophy_knee_ang", "trophy_shoulder_tilt",
                   "trophy_toss_arm", "drop_elbow_ang", "contact_wrist_h",
                   "contact_elbow_ang", "min_knee_ang", "contact_x_lean",
                   "trophy_trunk_tilt"]
    scales = {"trophy_elbow_h": 0.3, "contact_wrist_h": 0.5, "contact_x_lean": 0.2}
    cases = []

    def add(name, per_key, reading=None):
        m = {k: [float(v) for v in per_key.get(k, [])] for k in metrics.METRIC_KEYS}
        with _tf.TemporaryDirectory() as tmp:
            dest = metrics.write_csv(Path(tmp) / "metrics.csv", m,
                                     reading=reading)
            text = dest.read_bytes().decode()
        cases.append({"name": name,
                      "values": {k: m[k] for k in engine_keys if m[k]},
                      "reading": reading or {},
                      "expected": text})

    add("typical", {k: rng.normal(150 if k not in scales else 0.0,
                                  scales.get(k, 12.0), 14).round(6).tolist()
                    for k in engine_keys})
    add("awkward-rounding", {
        "trophy_elbow_h": [2.675, 2.675, 2.675],
        "trophy_knee_ang": [-0.0004, -0.0004, 0.0001, -0.0002],
        "contact_elbow_ang": [170.0, 171.0, 172.0, 173.0],
        "contact_x_lean": [0.0005, 0.0015, 0.0025],
        "min_knee_ang": [1e-7, 2e-7, 3e-7],
    })
    add("too-few", {"trophy_elbow_h": [0.1, 0.2],
                    "drop_elbow_ang": [40.0, 50.0, 60.0]})
    add("empty", {})
    add("read-twice", {"trophy_elbow_h": [0.1, 0.2, 0.3],
                       "contact_elbow_ang": [160.0, 161.0, 163.0],
                       "min_knee_ang": [110.0, 120.0, 130.0]},
        {"trophy_elbow_h": 0.01234, "min_knee_ang": 4.5})
    return {"cases": cases}


def _readings_fixtures() -> dict:
    """tennis/readings.py and stats.margin as the oracle for the port's."""
    from tennis import readings, stats
    rng = np.random.default_rng(SEED + 17)
    keys = list(readings.TOL)

    def one(shift=0.0, drop=()):
        return {k: round((150.0 if t > 1 else 0.3)
                         + t * (shift + rng.normal(0, 0.3)), 4)
                for k, t in readings.TOL.items() if k not in drop}

    sessions = [
        [[one(), one()], [one(), one(3.0), one()]],
        [[one(2.0), one(), one()], [one()], [one(drop=keys[:4]), one()]],
        [[one(drop=keys[1:]), one(), one(drop=keys[:1])]],
        [[one()]],
    ]
    return {
        "sessions": [{"serves": s,
                      "kept": [readings.central(r) for r in s],
                      "disagree": [readings.disagree(r[0], r[-1]) for r in s],
                      "margins": readings.margins(s)} for s in sessions],
        "windows": [{"contact": c, "fps": f, "k": k,
                     "expected": list(readings.window(c, f, k))}
                    for c in (500, 40) for f in (25.0, 59.94) for k in (0, 1)],
        "margin": [{"iqr": i, "n": n, "reading": r,
                    "expected": stats.margin(i, n, r)}
                   for i in (0.0, 0.1, 12.0) for n in (3, 5, 40)
                   for r in (0.0, 4.0)],
        "moved": [{"a": a, "b": b, "floor": f,
                   "expected": bool(stats.moved(a, b, f))}
                  for a, b in [
                      ({"median": 160.0, "iqr": 6.0, "n": 9},
                       {"median": 158.0, "iqr": 4.0, "n": 9}),
                      ({"median": 160.0, "iqr": 6.0, "n": 30},
                       {"median": 150.0, "iqr": 12.0, "n": 30}),
                      ({"median": 160.0, "iqr": 0.0, "n": 9, "reading": 12.0},
                       {"median": 156.0, "iqr": 0.0, "n": 9})]
                  for f in (0.0, 20.0)],
    }


def synth_court_audio(sr: int, seconds: float, impacts: list, seed: int = 1,
                      noise: float = 0.004) -> np.ndarray:
    """Court noise and impacts from a recipe short enough to commit.

    The Kotlin test builds the same samples from the same recipe, so the
    fixture holds a dozen numbers instead of a few hundred thousand. Noise is
    a 31-bit linear congruential generator, because numpy's own cannot be
    reproduced elsewhere. An impact is `(time, amplitude, hz, decay_s)`.
    """
    n = int(sr * seconds)
    x = np.empty(n)
    state = seed
    for i in range(n):
        state = (1103515245 * state + 12345) % 2147483648
        x[i] = noise * (state / 1073741824.0 - 1.0)
    for t0, amp, hz, decay in impacts:
        a = int(round(t0 * sr))
        t = np.arange(min(n - a, int(8 * decay * sr))) / sr
        x[a:a + t.size] += amp * np.exp(-t / decay) * np.sin(2 * np.pi * hz * t)
    return x.astype(np.float32)


def _transients_fixtures() -> dict:
    """audio.find_transients as the oracle, on synthetic court sound: dull
    bounces and one bright strike per serve, plus one impact inside the last
    part hop, where the refinement has to look past the last envelope."""
    cases = []

    def add(name, sr, seconds, impacts, note):
        x = synth_court_audio(sr, seconds, impacts)
        real = audio.sf.read
        audio.sf.read = lambda *a, **k: (x, sr)
        try:
            found, _ = audio.find_transients("synthetic")
        finally:
            audio.sf.read = real
        cases.append({"name": name, "note": note, "sample_rate": sr,
                      "seconds": seconds, "impacts": impacts, "seed": 1,
                      "noise": 0.004,
                      "expected": [[t.time, t.strength, t.hf_ratio] for t in found]})

    serve = [[0.50, 0.20, 700.0, 0.020], [0.95, 0.22, 650.0, 0.020],
             [2.10, 0.60, 4200.0, 0.006], [2.90, 0.08, 500.0, 0.030]]
    add("one-serve-44100", 44100, 3.3, serve, "two bounces, strike, landing")
    add("one-serve-48000", 48000, 3.3, serve, "the other rate phones record at")
    add("strike-at-the-end", 44100, 2.0, [[0.6, 0.2, 700.0, 0.02],
                                          [1.9925, 0.6, 4200.0, 0.006]],
        "the strike's loudest sample may fall in the last, partial hop")
    return {"cases": cases}


def _pose_serves_fixtures() -> dict:
    """segment.serves_from_pose as the oracle, on wrist and nose heights only."""
    cases = []

    def add(name, fps, wrist, note, right_handed=True, start_frame=0, ankles=True,
            elbow=None):
        n = len(wrist)
        xy = np.full((n, pose.N_LANDMARKS, 2), np.nan)
        hit, toss = ((pose.R_WRIST, pose.L_WRIST) if right_handed
                     else (pose.L_WRIST, pose.R_WRIST))
        xy[:, pose.NOSE] = (500.0, 300.0)
        xy[:, hit, 0] = 520.0
        xy[:, hit, 1] = wrist
        if elbow is not None:
            xy[:, pose.R_SHOULDER] = (500.0, 330.0)
            xy[:, pose.R_ELBOW] = elbow
        # The tossing arm goes up in every case and must never count.
        xy[:, toss] = (480.0, 200.0)
        if ankles:
            xy[:, pose.L_ANKLE] = (490.0, 800.0)
            xy[:, pose.R_ANKLE] = (510.0, 805.0)
        got = segment.serves_from_pose(xy, fps, 1080, right_handed=right_handed,
                                       start_frame=start_frame)
        cases.append({
            "name": name, "note": note, "fps": fps, "right_handed": right_handed,
            "start_frame": start_frame, "ankles": ankles,
            "wrist_y": [None if not np.isfinite(v) else float(v) for v in wrist],
            "elbow": None if elbow is None else elbow.tolist(),
            "expected": [{"frame": c.frame, "time": c.time, "reach": c.reach,
                          "bottom_y": None if not np.isfinite(c.bottom_y) else c.bottom_y}
                         for c in got]})

    def swing(n, peaks, width=8, low=600.0, top=120.0):
        w = np.full(n, low)
        for p in peaks:
            i = np.arange(n)
            w = np.minimum(w, top + (np.abs(i - p) / width) ** 2 * (low - top))
        return w.round(3)

    add("one", 30, swing(120, [60]), "one swing")
    add("two-far-apart", 30, swing(240, [60, 160]), "more than 1.6 s of quiet between")
    add("two-close", 30, swing(160, [60, 90]), "inside 1.6 s: one serve, its higher point")
    add("flicker", 60, np.where(np.arange(90) == 40, 150.0, 600.0), "one frame up is noise")
    gap = swing(120, [60])
    gap[58:61] = np.nan
    add("lost-at-the-top", 30, gap, "wrist unseen at its highest")
    add("left-handed", 25, swing(120, [70]), "watches the other arm", right_handed=False,
        start_frame=200)
    add("no-ankles", 30, swing(120, [60]), "no height to measure reach against", ankles=False)
    # The elbow swings under the wrist as the arm opens, a little after the peak.
    x = np.arange(120.0)
    late = np.stack([620.0 - 22 * np.clip(x - 58, 0, 9), np.full(120, 230.0)], 1)
    add("arm-opens-late", 60, swing(120, [60], width=16), "straightest near the peak",
        elbow=late)
    # At 25 fps the wrist has already dropped a hand's width when the arm is straight.
    x = np.arange(120.0)
    low = np.stack([620.0 - 49 * np.clip(x - 60, 0, 5), np.full(120, 230.0)], 1)
    add("arm-opens-low", 25, swing(120, [60]), "straightest two pictures after the peak",
        elbow=low)
    add("never-up", 30, np.full(60, 600.0), "nothing overhead")
    return {"cases": cases}


def _motion_roi_fixtures() -> dict:
    """pose._motion_roi as the oracle. Frames are flat grey with moving
    rectangles, so the recipe is committed and not the pixels."""
    cases = []

    def add(name, w, h, frames, note):
        # frames: per frame, a list of [x0, y0, x1, y1, grey]
        a = np.full((len(frames), h, w, 3), 90.0)
        for t, rects in enumerate(frames):
            for x0, y0, x1, y1, g in rects:
                a[t, y0:y1, x0:x1] = g
        cases.append({"name": name, "note": note, "w": w, "h": h,
                      "frames": frames, "expected": list(pose._motion_roi(a))})

    # The 99th percentile sets the threshold, so what moves hard has to be under
    # 1% of the frame to give an inner box: a racket arm, not a whole body.
    add("player", 320, 180, [[[150, 90, 190, 150, 100 + 2 * (t % 2)],
                              [160 + 4 * t, 40, 164 + 4 * t, 48, 200]] for t in range(10)],
        "a body that barely moves and an arm that does")
    add("still", 320, 180, [[[100, 50, 130, 150, 200]]] * 6, "nothing moves: whole frame")
    add("faint", 320, 180, [[[100, 50, 130, 150, 90 + (t % 2) * 9]] for t in range(6)],
        "a change under the 12-level floor is not motion")
    add("corner", 180, 320, [[[0, 300 - 5 * t, 6, 306 - 5 * t, 220]] for t in range(8)],
        "portrait, box pushed against two edges")
    add("two-movers", 320, 180, [[[60, 70 + 3 * t, 66, 76 + 3 * t, 200],
                                  [150, 100, 156, 104, 40 + 15 * t]] for t in range(6)],
        "the box holds everything that moved")
    add("wide", 320, 180, [[[40 + 20 * t, 80, 46 + 20 * t, 84, 210]] for t in range(9)],
        "wider than tall: no portrait minimum on the width")
    return {"cases": cases}


# One character a colour. Several sit a step either side of a limit in
# `ball.py`, where a port that rounds HSV its own way shows first.
_PALETTE = {".": (120, 118, 110), ",": (131, 125, 121), "Y": (200, 220, 60),
            "y": (170, 175, 96), "g": (120, 200, 90), "o": (210, 170, 60),
            "d": (88, 90, 40), "s": (180, 190, 132), "b": (60, 90, 190),
            "k": (30, 30, 34), "w": (240, 240, 235), "z": (139, 137, 129)}


def _ball_pixel_fixtures() -> dict:
    """Small pictures through both of `ball.py`'s detectors, as they read files."""
    import tempfile

    import cv2

    rng = np.random.default_rng(11)
    names = "".join(_PALETTE)
    w, h, n = 72, 48, 14
    pictures = []
    for t in range(n):
        im = np.full((h, w), ".")
        im[rng.random((h, w)) < 0.02] = ","
        im[30:36, 50:62] = "Y"                       # a shirt: big, not round
        im[8:13, 60:65] = "g"                        # lies still
        im[20:24, 2 + t:16 + t] = "b"                # an arm
        for k, (ox, oy, r, c) in enumerate((
                (20, 6 + (t - 7) ** 2 * 0.6, 3.4, "Y"), (4 * t + 3, 40, 2.6, "y"),
                (35, 4 + 2 * t, 4.2, "o"), (66 - 3 * t, 25, 2.2, "s"),
                (28 + t, 44 - 2 * t, 3.0, "z"))):
            yy, xx = np.mgrid[0:h, 0:w]
            im[(xx - ox) ** 2 + (yy - oy) ** 2 <= r * r] = c
        if t % 3 == 0:                               # a ring, whose hole counts as filled
            yy, xx = np.mgrid[0:h, 0:w]
            d = np.hypot(xx - 45, yy - 12)
            im[(d <= 6) & (d >= 3)] = "w"
        im[rng.random((h, w)) < 0.03] = rng.choice(list(names))
        pictures.append(im)
    rgb = np.array([_PALETTE[c] for c in names], np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        written = {}
        for t, im in enumerate(pictures):
            idx = np.vectorize(names.index)(im)
            p = Path(tmp) / f"{t}.png"
            cv2.imwrite(str(p), rgb[idx][:, :, ::-1])
            written[100 + t] = p
        motion = ball.detect(None, 100, n, tmp, h, written=written)
        colour, moving = ball.detect_colour_both(written, h)

    def out(t):
        return {"frames": [int(v) for v in t.frames], "x": _arr(t.x), "y": _arr(t.y)}

    cube = [[r, g, b] for r in range(0, 256, 51) for g in range(0, 256, 17)
            for b in range(0, 256, 51)]
    hsv = cv2.cvtColor(np.array([cube], np.uint8), cv2.COLOR_RGB2HSV)
    return {"palette": {k: list(v) for k, v in _PALETTE.items()}, "width": w,
            "height": h, "start": 100,
            "pictures": ["".join(im.ravel()) for im in pictures],
            "motion": out(motion), "colour": out(colour), "colour_still": out(moving),
            "colours": cube,
            "is_ball": [int(v) for v in cv2.inRange(hsv, ball.BALL_LO, ball.BALL_HI)[0] > 0]}


def _toss_fixtures() -> dict:
    """Whole sessions of scripted tosses through `_reject_outliers` and `resolve`."""
    import tempfile

    import toss

    rng = np.random.default_rng(5)
    keep = ball.PLAUSIBLE_TORSO_M
    # The engine's torso is the real one and its band is this one converted
    # (Toss.kt); here the band moves so both read the same numbers.
    ball.PLAUSIBLE_TORSO_M = tuple(v / DESKTOP_TORSO for v in keep)
    # And it asks colour first (Toss.kt says why).
    order, ball.INCUMBENTS = ball.INCUMBENTS, ball.INCUMBENTS[::-1]

    def arc(fps, contact, scale, apex_m, x0, vx, y_c, *, miss=0.1, noise=0.8,
            apex_gap=False, hidden_above=None, rise_only=False):
        up = np.sqrt(2 * apex_m / 9.81)              # apex to contact, s
        f = np.arange(contact - int(1.5 * fps), contact + 3)
        t = (f - contact) / fps
        y = y_c - apex_m * scale + 0.5 * 9.81 * scale * (t + up) ** 2
        x = x0 + vx * t
        ok = (y < 700) & (rng.random(len(f)) >= miss)
        if apex_gap:
            ok &= np.abs(t + up) > 0.08
        if hidden_above is not None:
            ok &= y > hidden_above
        if rise_only:
            ok &= t < -up
        return (f[ok], x[ok] + rng.normal(0, noise, ok.sum()),
                y[ok] + rng.normal(0, noise, ok.sum()))

    def junk(track, n, lo, hi):
        f, x, y = track
        g = rng.integers(lo, hi, n)
        at = {int(k): (a, b) for k, a, b in zip(g, rng.uniform(0, 1900, n),
                                                  rng.uniform(0, 690, n))}
        at.update({int(k): (a, b) for k, a, b in zip(f, x, y)
                   if int(k) not in at or rng.random() < 0.6})
        ks = np.array(sorted(at))
        return ks, np.array([at[k][0] for k in ks]), np.array([at[k][1] for k in ks])

    def session(name, fps, n, scale, *, torso_m=0.55, slowed=1.0, motion=None,
                colour=None, still=None, y_c=(250, 300), body_scale=None):
        dets, serves = [], []
        for i in range(n):
            contact = 1000 + 700 * i
            apex = rng.uniform(0.5, 1.1)
            args = (fps, contact, scale, apex, rng.uniform(700, 800),
                    rng.uniform(-40, 40), rng.uniform(*y_c))
            tracks = {}
            for det, how in (("motion", motion), ("colour", colour),
                             ("colour-still", still)):
                if how is None:
                    continue
                t = arc(*args, **{k: v for k, v in how.items() if k != "junk"})
                t = junk(t, how.get("junk", 0), contact - int(1.5 * fps), contact + 3)
                # Two decimals keep the file small; both sides read the same ones.
                tracks[det] = ball.BallTrack(t[0], np.round(t[1], 2), np.round(t[2], 2))
            torso, mid = scale * torso_m + rng.normal(0, 2), rng.uniform(700, 760)
            cleaned = {k: ball._reject_outliers(t, fps=fps) for k, t in tracks.items()}
            dets.append((cleaned, i + 1, contact, torso, mid))
            serves.append({"serve": i + 1, "contact": contact, "torso": torso,
                           "midline": mid, "tracks": {
                               k: {"frames": [int(v) for v in t.frames],
                                   "x": _arr(t.x), "y": _arr(t.y),
                                   "kept": [int(v) for v in cleaned[k].frames]}
                               for k, t in tracks.items()}})
        r = ball.resolve(dets, fps, [d[3] for d in dets], slowed, body_scale)
        with tempfile.TemporaryDirectory() as tmp:
            csv_text = toss._write(Path(tmp), r.results, r.detectors, "flag", body_scale,
                                   r.by_height).read_bytes().decode()
        more = {} if body_scale is None else {"body_scale": body_scale, "by_height": r.by_height}
        return {"name": name, **more, "csv": csv_text, "fps": fps, "slowed": slowed, "serves": serves,
                "scale": r.scale, "detectors": {str(k): v for k, v in r.detectors.items()},
                "results": [{k: (v if isinstance(v, (str, int)) else
                                 None if not np.isfinite(v) else float(v))
                             for k, v in vars(m).items()} for m in r.results]}

    good = {"apex_gap": True, "junk": 6}
    out = {"hidden_above": 8, "rise_only": True}
    try:
        cases = [
            session("clear day, 60 fps", 59.94, 6, 230.0, motion=good, colour={}, still={}),
            session("30 fps with junk", 29.97, 6, 230.0, motion={"junk": 14}, colour={"junk": 9, "miss": 0.4}, still={"junk": 4}),
            session("ball out of the top", 60.0, 5, 300.0, motion=out, colour=out, still=out, y_c=(100, 130)),
            session("out of the top, wrong size of player", 60.0, 4, 300.0, torso_m=1.5, motion=out, colour=out, y_c=(100, 130)),
            session("lost on the way up", 60.0, 5, 230.0, motion={"rise_only": True, "miss": 0.5}, colour={"rise_only": True, "hidden_above": 200}, still={"junk": 40, "miss": 0.9}),
            session("mostly junk, filler rescues", 60.0, 7, 230.0, motion={"miss": 0.9, "junk": 30}, colour={"miss": 0.92, "junk": 25}, still={}),
            session("half lost, filler fills in", 60.0, 9, 230.0, motion={"miss": 0.86, "junk": 6}, colour={"miss": 0.8, "junk": 6}, still={"junk": 3}),
            session("slowed twice", 30.0, 5, 230.0 / 4, torso_m=2.2, slowed=2.0, motion=good, colour={}, still={}),
            session("two serves only", 60.0, 2, 230.0, motion={"miss": 0.5}, colour={}, still={}),
            session("nothing but junk", 60.0, 4, 230.0, motion={"miss": 1.0, "junk": 20}, colour={"miss": 1.0, "junk": 3}, still={"miss": 1.0, "junk": 12}),
            # With the player's height. These come last: each draws from `rng`.
            session("the height agrees", 60.0, 5, 230.0, motion=good, colour={}, still={}, body_scale=250.0),
            session("the height does not agree", 60.0, 5, 175.0, torso_m=0.68, motion=good, colour={}, still={}, body_scale=230.0),
            session("no scale but the height", 60.0, 5, 230.0, motion={"rise_only": True, "hidden_above": 180}, colour={"rise_only": True, "hidden_above": 200}, still={"rise_only": True, "hidden_above": 220}, body_scale=230.0),
            session("one arc, and not at that height", 60.0, 1, 230.0, motion=good, colour={}, still={}, body_scale=300.0),
            session("the ones that fall at it are kept", 60.0, 6, 222.0, motion={"miss": 0.9, "noise": 5}, colour={"miss": 0.6, "noise": 6}, still={"noise": 4, "miss": 0.5}, body_scale=270.0),
            session("slowed, with a height", 30.0, 5, 230.0 / 4, torso_m=2.2, slowed=2.0, motion=good, colour={}, still={}, body_scale=230.0),
            session("a small player's rise", 60.0, 4, 300.0, torso_m=0.4, motion=out, colour=out, y_c=(100, 130), body_scale=310.0),
        ]
    finally:
        ball.PLAUSIBLE_TORSO_M, ball.INCUMBENTS = keep, order
    return {"cases": cases}


def _stature_fixtures() -> dict:
    """The body added up along its segments, over the toss: `stature.body_px`."""
    from tennis import stature

    rng = np.random.default_rng(11)
    joints = (7, 8, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30)
    where = {7: (500, 210), 8: (505, 210), 11: (490, 255), 12: (510, 258), 23: (492, 350),
             24: (508, 352), 25: (520, 425), 26: (480, 430), 27: (500, 500), 28: (470, 505),
             29: (492, 512), 30: (462, 515)}
    cases = []
    for name, fps, n, contact, unseen in (
            ("whole", 30.0, 60, 155, ()), ("one leg", 30.0, 60, 155, (25,)),
            ("cut at the waist", 30.0, 60, 155, (25, 26, 27, 28, 29, 30)),
            ("opens late", 59.94, 40, 130, ()), ("lost for a while", 30.0, 60, 150, ("gap",))):
        xy = np.full((n, 33, 2), np.nan, np.float32)
        vis = np.zeros((n, 33), np.float32)
        for j in joints:
            xy[:, j] = np.round(np.array(where[j]) + rng.normal(0, 4, (n, 2)), 1)
            vis[:, j] = 0.1 if j in unseen else 0.9
        if "gap" in unseen:
            xy[5:40] = np.nan
        tr = pose.PoseTrack(1, 100, fps, xy, vis, (0, 0, 0, 0))
        v = stature.body_px(tr, contact)
        cases.append({"name": name, "fps": fps, "start": 100, "contact": contact,
                      "body_px": v if np.isfinite(v) else None,
                      "visible": [j for j in joints if j not in unseen],
                      "xy": {str(j): [[None, None] if not np.isfinite(p[0]) else
                                      [round(float(p[0]), 1), round(float(p[1]), 1)]
                                      for p in xy[:, j]] for j in joints}})
    return {"scale": stature.scale([400.0, 420.0, 410.0], 1.78), "cases": cases}


def turning(name: str, fps: float = 30.0) -> tuple[pose.PoseTrack, np.ndarray]:
    """Somebody who turns on the spot for 1.5 s, as the pose model sees it, and
    where their legs (hip to ankle) really were. What `name` says happens
    half-way: see `_legs_fixtures`. Also used by test_pipeline.py."""
    rng = np.random.default_rng(sum(map(ord, name)))
    n, mid, k = int(1.5 * fps), int(0.7 * fps), fps / 30
    where = {11: (535, 250), 12: (465, 250), 23: (522, 352), 24: (478, 352),
             25: (535, 425), 26: (462, 428), 27: (545, 500), 28: (455, 503)}
    true = np.full((n, 33, 2), np.nan)
    for j, at in where.items():
        true[:, j] = at
    t = np.arange(n)
    went = np.clip((t - mid) / (4 * k), 0, 1)[:, None]        # 0 before, 1 after
    legs_ = [23, 24, 25, 26, 27, 28]
    other = [24, 23, 26, 25, 28, 27]
    if name in ("jumps", "steps off"):
        # Off the ground the turn is real, and the legs change sides with it.
        after = (t - mid) * (20 / k) * (t > mid)
        if name == "jumps":
            true[:, legs_] += (true[:, other] - true[:, legs_]) * went[..., None]
            true[:, legs_ + [11, 12], 1] -= np.minimum(after, 60)[:, None]
        seen = true.copy()
        if name == "steps off":        # tangled on the ground, and then away
            half = np.clip((t - mid) / (3 * k), 0, 1)[:, None] * 0.45
            seen[:, legs_] += (true[:, other] - true[:, legs_]) * half[..., None]
            gone = t > mid + 4 * k
            seen[gone] += np.column_stack([after, -after / 4])[gone][:, None]
            true = seen.copy()
    elif name == "one foot drawn up":  # the back foot slides, the front one stays
        true[:, [26, 28], 0] += 60 * went
        seen = true.copy()
    else:
        seen = true.copy()
        amount = {"changed over": went, "at once": (went > 0) * 1.0,
                  "and back": 0.5 * np.exp(-(((t - mid) / (2 * k)) ** 2))[:, None],
                  "over and back again": went * (t < mid + 12 * k)[:, None]}[name]
        seen[:, legs_] += (true[:, other] - true[:, legs_]) * amount[..., None]
    seen = np.round(seen + rng.normal(0, 1.0, seen.shape), 1)
    vis = np.where(np.isfinite(seen[..., 0]), 0.9, 0.0)
    return (pose.PoseTrack(1, 100, fps, seen.astype(np.float32),
                           vis.astype(np.float32), (0, 0, 0, 0)), true)


def _legs_fixtures() -> dict:
    """Legs that change places under a turning player: `legs.mend`."""
    from tennis import legs

    def line(xy, digits):      # a number a line would make this file 20,000 long
        return " ".join("nan" if not np.isfinite(v) else f"{v:.{digits}f}"
                        for v in xy.ravel())

    joints = (11, 12, 23, 24, 25, 26, 27, 28)
    cases = []
    for name, fps in (("changed over", 30.0), ("changed over", 59.94),
                      ("at once", 30.0), ("and back", 30.0),
                      ("over and back again", 30.0), ("steps off", 30.0),
                      ("jumps", 30.0), ("one foot drawn up", 30.0)):
        tr, _ = turning(name, fps)
        got = legs.mend(tr)
        cases.append({"name": f"{name}, {fps:g}", "fps": fps,
                      "xy": {str(j): line(tr.xy[:, j], 1) for j in joints},
                      "expected": {str(j): line(got.xy[:, j], 2) for j in joints[2:]},
                      "unseen": np.flatnonzero(got.visibility[:, 28] == 0).tolist()})
    return {"cases": cases}


def build_dsp_fixtures(out_dir: Path) -> list[Path]:
    written = []
    written.append(_write(out_dir / "dsp" / "butterworth.json",
                          _butterworth_fixtures()))
    written.append(_write(out_dir / "dsp" / "sosfilt.json",
                          _sosfilt_fixtures()))
    written.append(_write(out_dir / "dsp" / "band_envelope.json",
                          _band_envelope_fixtures()))
    written.append(_write(out_dir / "dsp" / "find_peaks.json",
                          _find_peaks_fixtures()))
    written.append(_write(out_dir / "dsp" / "savgol.json",
                          _savgol_fixtures()))
    written.append(_write(out_dir / "dsp" / "polyfit.json",
                          _polyfit_fixtures()))
    written.append(_write(out_dir / "segment" / "cases.json",
                          _segment_fixtures()))
    written.append(_write(out_dir / "stats" / "cases.json", _stats_fixtures()))
    written.append(_write(out_dir / "events" / "cases.json",
                          _events_fixtures()))
    written.append(_write(out_dir / "timing" / "cases.json",
                          _timing_fixtures()))
    written.append(_write(out_dir / "crop" / "cases.json", _crop_fixtures()))
    written.append(_write(out_dir / "session" / "metrics_csv.json",
                          _metrics_csv_fixtures()))
    written.append(_write(out_dir / "audio" / "transients.json",
                          _transients_fixtures()))
    written.append(_write(out_dir / "segment" / "pose_serves.json",
                          _pose_serves_fixtures()))
    written.append(_write(out_dir / "toss" / "pixels.json", _ball_pixel_fixtures()))
    written.append(_write(out_dir / "toss" / "cases.json", _toss_fixtures()))
    written.append(_write(out_dir / "pose" / "motion_roi.json",
                          _motion_roi_fixtures()))
    written.append(_write(out_dir / "pose" / "stature.json", _stature_fixtures()))
    written.append(_write(out_dir / "pose" / "legs.json", _legs_fixtures()))
    written.append(_write(out_dir / "pose" / "readings.json",
                          _readings_fixtures()))
    return written


# How far a regenerated number may sit from the committed one. The default is
# the tolerance the Kotlin tests hold; events/cases.json carries landmarks the
# desktop smooths in float32, which is worth ~5e-5 deg on a short baseline.
CHECK_TOL = {"events/cases.json": (1e-5, 1e-4)}


def check_dsp_fixtures(committed: Path) -> list[str]:
    """Differences between the committed fixtures and what the Python pipeline
    produces today, as `file: path: committed -> now` lines.

    Fixtures are only an oracle while they are what the desktop does. A change
    to `metrics.py` or `events.py` on main reaches the Kotlin port as a failed
    check here, instead of as two apps that quietly disagree: the trunk-lean
    metric went missing from this branch exactly that way, dropped by a merge.
    """
    import math
    import tempfile as _tf
    out: list[str] = []

    def walk(where, a, b, rel, atol):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    out.append(f"{where}/{k}: only {'now' if k in b else 'committed'}")
                else:
                    walk(f"{where}/{k}", a[k], b[k], rel, atol)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out.append(f"{where}: {len(a)} items -> {len(b)}")
            for i, (x, y) in enumerate(zip(a, b)):
                walk(f"{where}[{i}]", x, y, rel, atol)
        elif (isinstance(a, float) or isinstance(b, float)) and \
                all(isinstance(v, (int, float)) for v in (a, b)):
            if not math.isclose(a, b, rel_tol=rel, abs_tol=atol):
                out.append(f"{where}: {a} -> {b}")
        elif a != b:
            out.append(f"{where}: {a!r} -> {b!r}")

    with _tf.TemporaryDirectory() as tmp:
        for fresh in build_dsp_fixtures(Path(tmp)):
            name = fresh.relative_to(tmp).as_posix()
            old = committed / name
            if not old.exists():
                out.append(f"{name}: not committed")
                continue
            walk(name, json.loads(old.read_text()), json.loads(fresh.read_text()),
                 *CHECK_TOL.get(name, (1e-6, 1e-8)))
    return out


# --------------------------------------------------------------------------
# --clip: thin reader of one session's existing cache/output
# --------------------------------------------------------------------------

def build_clip_fixtures(video: Path) -> dict:
    info = videoio.probe(video)
    cache_dir = ROOT / "cache" / info.stem
    out_dir = ROOT / "output" / info.stem

    trace_path = cache_dir / "traces.npz"
    if not trace_path.exists():
        raise SystemExit(f"no cached traces for {info.stem} -- run pass1.py "
                         f"first, this script does not recompute them")
    z = np.load(trace_path, allow_pickle=True)
    transients = [audio.Transient(*row) for row in z["transients"]]

    pcm_stats = {
        "sample_count": int(z["energy"].shape[0]) if "energy" in z else None,
        "fps": float(z["fps"]),
    }

    from tennis import motion as motionmod
    trace = motionmod.MotionTrace(
        energy=z["energy"], centroid_y=z["centroid_y"],
        centroid_x=z["centroid_x"], top_y=z["top_y"], bottom_y=z["bottom_y"],
        box_h=z["box_h"], box_w=z["box_w"], fps=float(z["fps"]))

    candidates = segment.score_transients(transients, trace, info.fps)
    serves = segment.select_serves(candidates)

    candidate_rows = [c.as_row() for c in candidates]

    pose_tracks = []
    pose_path = cache_dir / "pose.npz"
    if pose_path.exists():
        for tr in pose.load(pose_path):
            pose_tracks.append({
                "serve_index": tr.serve_index,
                "start_frame": tr.start_frame,
                "fps": tr.fps,
                "roi": list(tr.roi),
                "n_frames": tr.n_frames,
                "xy": _arr(tr.xy),
                "visibility": _arr(tr.visibility),
            })

    checkpoints = []
    cp_path = out_dir / "checkpoints.csv"
    if cp_path.exists():
        import csv as csvmod
        with cp_path.open() as fh:
            checkpoints = [row for row in csvmod.DictReader(fh)
                          if row.get("is_primary") in ("1", "True", "true")]

    serve_metrics = []
    sm_path = out_dir / "serve_metrics.csv"
    if sm_path.exists():
        import csv as csvmod
        with sm_path.open() as fh:
            serve_metrics = list(csvmod.DictReader(fh))

    return {
        "stem": info.stem, "angle": info.angle, "fps": info.fps,
        "width": info.width, "height": info.height,
        "pcm_stats": pcm_stats,
        "transients": [{"time": t.time, "strength": t.strength,
                        "hf_ratio": t.hf_ratio} for t in transients],
        "candidates": candidate_rows,
        "accepted_serve_times": [s.time for s in serves],
        "pose_tracks": pose_tracks,
        "checkpoints_primary": checkpoints,
        "serve_metrics": serve_metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsp", action="store_true",
                    help="write synthetic Layer-1 fixtures (committed)")
    ap.add_argument("--check", action="store_true",
                    help="compare the committed Layer-1 fixtures with what the "
                         "pipeline produces now; writes nothing")
    ap.add_argument("--clip", type=Path,
                    help="write Layer-2 fixtures for one session (gitignored)")
    ap.add_argument("--out", type=Path, default=None,
                    help="override the destination directory")
    args = ap.parse_args()

    if not (args.dsp or args.check or args.clip):
        ap.error("pass --dsp, --check, --clip VIDEO, or several")

    if args.check:
        diffs = check_dsp_fixtures(args.out or RESOURCES)
        for d in diffs[:60]:
            print(f"  {d}")
        if diffs:
            print(f"\n  {len(diffs)} differences: the Kotlin fixtures no longer say "
                  "what the Python does.\n  If the Python change is meant, "
                  "regenerate with --dsp and port it.", file=sys.stderr)
            return 1
        print("  committed fixtures match the pipeline")

    if args.dsp:
        out_dir = args.out or RESOURCES
        for p in build_dsp_fixtures(out_dir):
            print(f"  {p.relative_to(ROOT)}")

    if args.clip:
        if not args.clip.exists():
            print(f"no such video: {args.clip}", file=sys.stderr)
            return 1
        fixtures = build_clip_fixtures(args.clip)
        info = videoio.probe(args.clip)
        dest = (args.out or (ROOT / "output" / info.stem)) / \
            "fixtures_android.json"
        _write(dest, fixtures)
        print(f"  {dest.relative_to(ROOT)}")
        print(f"  {len(fixtures['transients'])} transients, "
              f"{len(fixtures['candidates'])} candidates, "
              f"{len(fixtures['accepted_serve_times'])} accepted serves, "
              f"{len(fixtures['pose_tracks'])} pose windows, "
              f"{len(fixtures['checkpoints_primary'])} checkpoint rows, "
              f"{len(fixtures['serve_metrics'])} serve_metrics rows")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
