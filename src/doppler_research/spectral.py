"""Causal daily spectral features. All windows end at the forecast as-of close."""
from __future__ import annotations

import numpy as np

BASELINE = 60
RECENT = 20
GRID = np.linspace(1 / BASELINE, 0.5, 32)
FEATURES = ["js", "js_velocity", "js_acceleration", "centroid_log_ratio", "centroid_velocity", "centroid_acceleration", "log_energy_recent", "log_energy_ratio", "high_energy_share"]


def _spectrum(values: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(values, dtype=float)
    x = (x - x.mean()) * np.hanning(len(x))
    raw = np.abs(np.fft.rfft(x)) ** 2
    freq = np.fft.rfftfreq(len(x), d=1.0)
    power = np.interp(GRID, freq[1:], raw[1:], left=0.0, right=0.0)
    energy = float(power.sum() / len(x))
    if energy <= 1e-18:
        return np.full(len(GRID), 1 / len(GRID)), 0.0
    return power / power.sum(), energy


def snapshot(returns: np.ndarray) -> dict[str, float]:
    """Use exactly the last 80 returns: disjoint 60-day baseline and 20-day recent."""
    r = np.asarray(returns, dtype=float)
    if len(r) < BASELINE + RECENT or not np.isfinite(r[-80:]).all():
        raise ValueError("spectral snapshot requires 80 finite daily log returns")
    base, eb = _spectrum(r[-80:-20])
    recent, er = _spectrum(r[-20:])
    mid = (base + recent) / 2
    # 0 log 0 is defined as zero. Natural-log JS is bounded by ln(2).
    js = 0.5 * (np.sum(np.where(base > 0, base * np.log(np.maximum(base, 1e-300) / mid), 0)) +
                np.sum(np.where(recent > 0, recent * np.log(np.maximum(recent, 1e-300) / mid), 0)))
    cb = float(GRID @ base)
    cr = float(GRID @ recent)
    return {"js": float(js), "centroid_log_ratio": float(np.log(cr / cb)),
            "log_energy_recent": float(np.log(er + 1e-18)),
            "log_energy_ratio": float(np.log((er + 1e-18) / (eb + 1e-18))),
            "high_energy_share": float(recent[GRID >= 0.25].sum())}


def _js(left: np.ndarray, right: np.ndarray) -> float:
    mid = (left + right) / 2
    def kl(source: np.ndarray) -> float:
        return float(np.sum(np.where(source > 0, source * np.log(np.maximum(source, 1e-300) / np.maximum(mid, 1e-300)), 0.0)))
    return 0.5 * (kl(left) + kl(right))


def _warp_density(density: np.ndarray, scale: float) -> np.ndarray:
    """Map ``p(f)`` to ``p(f / scale) / scale`` on the fixed frequency grid.

    ``scale > 1`` compresses the baseline spectrum toward higher frequencies.
    """
    sampled = np.interp(GRID / scale, GRID, density, left=0.0, right=0.0) / scale
    total = float(sampled.sum())
    if total <= 1e-18:
        return np.full(len(GRID), 1.0 / len(GRID))
    return sampled / total


def doppler_log_shift(returns: np.ndarray) -> float:
    """Log frequency scale that best warps the 60-day spectrum onto the last 20 days.

    This is the Doppler object: one scale ``s`` with ``log(s) > 0`` when recent
    fluctuations are higher frequency than the baseline. A small penalty keeps an
    unidentified scale at zero. It is not added to the default ridge feature list.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) < BASELINE + RECENT or not np.isfinite(r[-80:]).all():
        raise ValueError("Doppler shift requires 80 finite daily log returns")
    base, _ = _spectrum(r[-80:-20])
    recent, _ = _spectrum(r[-20:])
    scales = np.exp(np.linspace(-0.7, 0.7, 41))
    best_scale, best_score = 1.0, np.inf
    for scale in scales:
        score = _js(recent, _warp_density(base, float(scale))) + 0.01 * float(np.log(scale) ** 2)
        if score < best_score:
            best_score = score
            best_scale = float(scale)
    return float(np.log(best_scale))


def features(returns: np.ndarray) -> dict[str, float]:
    """Three consecutive causal snapshots give first and second differences."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 82:
        raise ValueError("spectral dynamics require 82 returns")
    now, prev, prev2 = snapshot(r), snapshot(r[:-1]), snapshot(r[:-2])
    now["js_velocity"] = now["js"] - prev["js"]
    now["js_acceleration"] = now["js"] - 2 * prev["js"] + prev2["js"]
    now["centroid_velocity"] = now["centroid_log_ratio"] - prev["centroid_log_ratio"]
    now["centroid_acceleration"] = now["centroid_log_ratio"] - 2 * prev["centroid_log_ratio"] + prev2["centroid_log_ratio"]
    return now
