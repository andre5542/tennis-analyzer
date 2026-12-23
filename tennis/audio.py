"""Impact-transient detection from the audio track.

A basket of serves has a legible acoustic signature: a cluster of low-mid
pre-serve bounces, a gap, then a sharp broadband racket "pock", then a distant
landing thud. Racket impact carries far more high-frequency energy than a ball
bounce on court, so we score every transient on its HF/LF ratio and let the
motion pass do the final gating.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HOP = 256           # 5.8 ms at 44.1 kHz - finer than a 30 fps video frame
LOW_BAND = (200, 1200)
HIGH_BAND = (2500, 9000)


@dataclass
class Transient:
    time: float          # seconds, refined to the sample of peak amplitude
    strength: float      # onset strength, normalised
    hf_ratio: float      # high-band / low-band energy; racket >> bounce


def _band_envelope(x: np.ndarray, sr: int, band: tuple[int, int]) -> np.ndarray:
    lo, hi = band
    nyq = sr / 2
    sos = signal.butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band", output="sos")
    filtered = signal.sosfilt(sos, x)

    n_hops = len(filtered) // HOP
    framed = filtered[: n_hops * HOP].reshape(n_hops, HOP)
    return np.sqrt((framed ** 2).mean(axis=1) + 1e-12)


def find_transients(wav_path: str | Path,
                    min_separation: float = 0.15,
                    percentile: float = 97.0) -> tuple[list[Transient], dict]:
    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)

    env_hi = _band_envelope(x, sr, HIGH_BAND)
    env_lo = _band_envelope(x, sr, LOW_BAND)

    # Onset strength: positive change in log HF energy. Rewards sharp attacks
    # and ignores sustained loudness (wind, traffic, distant voices).
    log_hi = np.log(env_hi)
    onset = np.diff(log_hi, prepend=log_hi[0])
    onset = np.maximum(onset, 0)
    onset /= onset.max() + 1e-12

    threshold = np.percentile(onset, percentile)
    peaks, props = signal.find_peaks(
        onset,
        height=threshold,
        distance=max(1, int(min_separation * sr / HOP)),
    )

    transients: list[Transient] = []
    for hop_idx, strength in zip(peaks, props["peak_heights"]):
        # Refine to the true amplitude peak within the hop's neighbourhood.
        centre = hop_idx * HOP
        lo = max(0, centre - HOP * 2)
        hi = min(len(x), centre + HOP * 3)
        refined = lo + int(np.argmax(np.abs(x[lo:hi])))

        transients.append(Transient(
            time=refined / sr,
            strength=float(strength),
            hf_ratio=float(env_hi[hop_idx] / (env_lo[hop_idx] + 1e-12)),
        ))

    diagnostics = {
        "sample_rate": sr,
        "duration": len(x) / sr,
        "hop_seconds": HOP / sr,
        "onset": onset,
        "threshold": float(threshold),
        "n_transients": len(transients),
    }
    return transients, diagnostics
