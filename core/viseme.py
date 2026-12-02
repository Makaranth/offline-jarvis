"""Cheap lip-sync: mouth openness from RMS, mouth shape from formant-ish band ratios."""
from __future__ import annotations

import numpy as np


def _band(spec: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs < hi)
    return float(np.sum(spec[m] ** 2))


def analyze(pcm: np.ndarray, sr: int = 24000) -> tuple[float, str]:
    """Return (openness 0..1, shape) where shape is rest|aa|ee|oo|ss."""
    if pcm.size < 64:
        return 0.0, "rest"
    x = pcm.astype(np.float32) / 32768.0
    energy = float(np.sqrt(np.mean(x * x)))
    if energy < 0.008:
        return 0.0, "rest"
    openness = float(np.clip(energy * 7.0, 0.05, 1.0))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    f1 = _band(spec, freqs, 250, 900)        # first-formant region (jaw opening)
    f2 = _band(spec, freqs, 900, 2800)       # second-formant region (tongue / lip rounding)
    hi = _band(spec, freqs, 3000, 8000)      # fricatives
    total = f1 + f2 + hi + 1e-9
    r2 = f2 / (f1 + 1e-9)
    if hi / total > 0.35:
        return openness * 0.5, "ss"
    if r2 > 0.7:
        return openness * 0.7, "ee"
    if r2 < 0.25:
        return openness, "oo"
    return openness, "aa"
