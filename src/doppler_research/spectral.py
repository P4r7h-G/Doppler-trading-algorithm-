"""Causal daily spectral features. All windows end at the forecast as-of close."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

BASELINE = 60
RECENT = 20
GRID = np.linspace(1 / BASELINE, 0.5, 32)
FEATURES = ["js", "js_velocity", "js_acceleration", "centroid_log_ratio", "centroid_velocity", "centroid_acceleration", "log_energy_recent", "log_energy_ratio", "high_energy_share"]
ENERGY_FEATURES = ["log_energy_recent", "log_energy_ratio", "high_energy_share"]
SHAPE_FEATURES = ["js", "js_velocity", "js_acceleration", "centroid_log_ratio", "centroid_velocity", "centroid_acceleration"]
# Log-spaced scales from one octave down to one octave up. Count is odd so 1.0 is included.
DOPPLER_SCALES = np.geomspace(0.5, 2.0, 41)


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


def _warp_spectrum(density: np.ndarray, scale: float) -> np.ndarray:
    """Move baseline power from frequency f/scale onto frequency f, then renormalize.

    ``scale > 1`` slides the baseline toward higher frequencies (faster cycles).
    Dividing by the bin mass removes level, so the match uses shape only.
    """
    sampled = np.interp(GRID / scale, GRID, density, left=0.0, right=0.0)
    total = float(sampled.sum())
    if total <= 1e-18:
        return np.full(len(GRID), 1.0 / len(GRID))
    return sampled / total


def doppler_factor(returns: np.ndarray, n_base: int = BASELINE, n_recent: int = RECENT) -> dict[str, float]:
    """One causal frequency-shift factor from the last ``n_base + n_recent`` returns.

    Baseline spectrum is the ``n_base`` returns before the last ``n_recent``,
    both Hann-windowed, rFFT, DC dropped, and interpolated onto the 32-point
    grid from 1/60 to 1/2. ``scale`` is the grid point in
    ``geomspace(0.5, 2, 41)`` that minimizes the Jensen-Shannon divergence
    between the recent spectrum and the renormalized warped baseline.
    ``delta = log(scale)``. Positive delta means the recent spectrum sits at
    higher frequencies. Exact ties break toward scale 1. ``distance`` is that
    minimized divergence; forecasts use delta, not the distance.

    Grid points below a window's first Fourier frequency are set to zero
    power, and with ``n_recent < n_base`` that empties the recent spectrum's
    low end, which pulls the estimate toward ``scale > 1``. ``doppler_whittle``
    does not zero-fill.

    The caller must pass only returns realized at or before the as-of close.
    The nine snapshot features are not this scale: a centroid ratio is not a
    fitted time-scale.
    """
    r = np.asarray(returns, dtype=float)
    total = n_base + n_recent
    if len(r) < total or not np.isfinite(r[-total:]).all():
        raise ValueError(f"Doppler factor requires {total} finite daily log returns")
    base, _ = _spectrum(r[-total:-n_recent])
    recent, _ = _spectrum(r[-n_recent:])
    distances = np.array([_js(recent, _warp_spectrum(base, float(scale))) for scale in DOPPLER_SCALES])
    best = float(distances.min())
    tied = np.flatnonzero(np.abs(distances - best) <= 1e-12)
    choice = int(tied[np.argmin(np.abs(np.log(DOPPLER_SCALES[tied])))])
    scale = float(DOPPLER_SCALES[choice])
    return {"delta": float(np.log(scale)), "scale": scale, "distance": float(distances[choice])}


def doppler_log_shift(returns: np.ndarray) -> float:
    """δ only. See ``doppler_factor`` for the distance and the scale definition."""
    return doppler_factor(returns)["delta"]


WHITTLE_LOG_BOUNDS = (float(np.log(0.25)), float(np.log(4.0)))
WHITTLE_GRID = np.linspace(WHITTLE_LOG_BOUNDS[0], WHITTLE_LOG_BOUNDS[1], 241)
LR_CRITICAL = 3.841458820694124  # chi-square(1) 95% quantile
PROFILE_DROP = LR_CRITICAL / 2
CURVATURE_STEP = 0.02
BOUNDARY_TOL = 1e-3
MT_NW = 2.0
MT_TAPERS = 3
WINDOWS = ((60, 20), (20, 20), (40, 40), (60, 60))
SERIES = ("ret", "vol")
TAPERS = ("hann", "mt")
_POWER_FLOOR = 1e-300


@lru_cache(maxsize=None)
def _dpss(n: int) -> np.ndarray:
    from scipy.signal.windows import dpss
    return np.asarray(dpss(n, MT_NW, Kmax=MT_TAPERS), dtype=float)


def taper_periodogram(values: np.ndarray, taper: str) -> tuple[np.ndarray, np.ndarray]:
    """Power at ``k/n`` for ``k = 1 .. floor((n-1)/2)``: no DC, no Nyquist.

    ``hann`` is one Hann taper normalized to unit energy. ``mt`` averages
    ``MT_TAPERS`` DPSS tapers with ``NW = MT_NW``. The window is demeaned first.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 6:
        raise ValueError("a periodogram needs at least 6 observations")
    x = x - x.mean()
    k = np.arange(1, (n - 1) // 2 + 1)
    if taper == "hann":
        w = np.hanning(n)
        w = w / np.sqrt(np.sum(w ** 2))
        power = np.abs(np.fft.rfft(x * w)) ** 2
    elif taper == "mt":
        power = np.mean(np.abs(np.fft.rfft(x[None, :] * _dpss(n), axis=1)) ** 2, axis=0)
    else:
        raise ValueError(f"unknown taper {taper!r}")
    return k / n, power[k]


def _fold(freq: np.ndarray) -> np.ndarray:
    """Map any frequency into [0, 1/2] with S(f) = S(-f) = S(1 - f)."""
    g = np.mod(np.abs(freq), 1.0)
    return np.where(g > 0.5, 1.0 - g, g)


@dataclass(frozen=True)
class WhittleSetup:
    recent_freq: np.ndarray
    recent_power: np.ndarray
    base_freq: np.ndarray
    base_log_power: np.ndarray
    weight: float
    degenerate: bool

    def profile(self, deltas: np.ndarray) -> np.ndarray:
        """Profiled Whittle negative log-likelihood at each log scale in ``deltas``."""
        d = np.atleast_1d(np.asarray(deltas, dtype=float))
        if self.degenerate:
            return np.zeros(len(d))
        args = _fold(self.recent_freq[None, :] / np.exp(d)[:, None])
        log_s = np.interp(args, self.base_freq, self.base_log_power)
        n = self.recent_freq.size
        level = np.mean(self.recent_power[None, :] * np.exp(-log_s), axis=1)
        return self.weight * (n * np.log(np.maximum(level, _POWER_FLOOR)) + log_s.sum(axis=1) + n)


def whittle_setup(returns: np.ndarray, series: str = "ret", n_base: int = 60, n_recent: int = 20,
                  taper: str = "hann") -> WhittleSetup:
    """Recent periodogram and baseline log density from the last ``n_base + n_recent`` returns.

    ``series="vol"`` uses absolute returns. The Hann baseline is smoothed by a
    3-point moving average across frequency; the multitaper baseline is not.
    Outside the baseline's Fourier frequencies the log density is held at its
    end values, and arguments outside [0, 1/2] are folded, so no frequency is
    ever given zero power.
    """
    r = np.asarray(returns, dtype=float)
    total = n_base + n_recent
    if len(r) < total or not np.isfinite(r[-total:]).all():
        raise ValueError(f"Whittle Doppler factor requires {total} finite daily log returns")
    if series == "ret":
        x = r[-total:]
    elif series == "vol":
        x = np.abs(r[-total:])
    else:
        raise ValueError(f"unknown series {series!r}")
    base_freq, base_power = taper_periodogram(x[:n_base], taper)
    recent_freq, recent_power = taper_periodogram(x[n_base:], taper)
    if taper == "hann" and base_power.size >= 3:
        counts = np.convolve(np.ones(base_power.size), np.ones(3), mode="same")
        base_power = np.convolve(base_power, np.ones(3), mode="same") / counts
    weight = float(MT_TAPERS) if taper == "mt" else 1.0
    degenerate = bool(base_power.max() <= 1e-24 or recent_power.max() <= 1e-24)
    return WhittleSetup(recent_freq, recent_power, base_freq,
                        np.log(np.maximum(base_power, _POWER_FLOOR)), weight, degenerate)


def doppler_whittle(returns: np.ndarray, series: str = "ret", n_base: int = 60, n_recent: int = 20,
                    taper: str = "hann", setup: WhittleSetup | None = None) -> dict[str, float]:
    """Doppler factor ``δ = log s`` by profiled Whittle likelihood.

    The recent periodogram at its own Fourier frequencies is matched to the
    baseline density stretched by ``s``, ``S_s(f) = S_base(f/s)``, with a free
    level, so only spectral shape moves ``δ``. Search is a 241-point grid on
    ``log s`` in [log 1/4, log 4], refined by bounded Brent minimization.

    Returns ``delta``; ``delta_thr`` (``delta`` if the likelihood-ratio test of
    ``s = 1`` rejects at 5%, else 0); ``lr``; ``boundary``; ``curvature`` of the
    objective at ``delta`` (missing near a bound); the profile 95% set
    ``ci_low``/``ci_high`` from the grid; and ``weak_id`` if that set reaches a bound.
    """
    from scipy.optimize import minimize_scalar

    s = setup if setup is not None else whittle_setup(returns, series, n_base, n_recent, taper)
    lo, hi = WHITTLE_LOG_BOUNDS
    if s.degenerate:
        return {"delta": 0.0, "delta_thr": 0.0, "lr": 0.0, "boundary": False, "curvature": np.nan,
                "ci_low": lo, "ci_high": hi, "weak_id": True, "degenerate": True}
    grid_values = s.profile(WHITTLE_GRID)
    i = int(np.argmin(grid_values))
    left = WHITTLE_GRID[max(i - 1, 0)]
    right = WHITTLE_GRID[min(i + 1, len(WHITTLE_GRID) - 1)]
    best_delta, best_value = float(WHITTLE_GRID[i]), float(grid_values[i])
    if right > left:
        refined = minimize_scalar(lambda d: float(s.profile(np.array([d]))[0]), bounds=(left, right),
                                  method="bounded", options={"xatol": 1e-5})
        if refined.success and float(refined.fun) < best_value:
            best_delta, best_value = float(refined.x), float(refined.fun)
    at_zero = float(s.profile(np.array([0.0]))[0])
    lr = max(0.0, 2.0 * (at_zero - best_value))
    curvature = np.nan
    if lo + CURVATURE_STEP <= best_delta <= hi - CURVATURE_STEP:
        around = s.profile(np.array([best_delta - CURVATURE_STEP, best_delta, best_delta + CURVATURE_STEP]))
        curvature = float((around[0] - 2 * around[1] + around[2]) / CURVATURE_STEP ** 2)
    inside = WHITTLE_GRID[grid_values - best_value <= PROFILE_DROP]
    ci_low = float(min(inside.min(), best_delta)) if inside.size else best_delta
    ci_high = float(max(inside.max(), best_delta)) if inside.size else best_delta
    return {"delta": best_delta, "delta_thr": best_delta if lr > LR_CRITICAL else 0.0, "lr": lr,
            "boundary": bool(best_delta - lo < BOUNDARY_TOL or hi - best_delta < BOUNDARY_TOL),
            "curvature": curvature, "ci_low": ci_low, "ci_high": ci_high,
            "weak_id": bool(ci_low <= lo + 1e-12 or ci_high >= hi - 1e-12), "degenerate": False}


def energy_ratio(returns: np.ndarray, n_base: int = 60, n_recent: int = 20) -> float:
    """Clock-speed measure ``δ_E = log(mean r² recent / mean r² baseline)``.

    Under a pure clock change of a Brownian log price, per-day variance scales
    with ``s``, so ``δ_E`` is about ``δ``. For near-white returns this is the
    same thing as a volatility change.
    """
    r = np.asarray(returns, dtype=float)
    total = n_base + n_recent
    if len(r) < total or not np.isfinite(r[-total:]).all():
        raise ValueError(f"energy ratio requires {total} finite daily log returns")
    recent = float(np.mean(r[-n_recent:] ** 2))
    base = float(np.mean(r[-total:-n_recent] ** 2))
    return float(np.log(max(recent, 1e-18) / max(base, 1e-18)))


def variant_name(series: str, n_base: int, n_recent: int, taper: str) -> str:
    return f"whittle_{series}_{n_base}_{n_recent}_{taper}"


JSGRID_WINDOWS = ((60, 20), (40, 40), (60, 60))
WHITTLE_FIELDS = ("delta", "delta_thr", "lr", "boundary", "curvature", "ci_low", "ci_high", "weak_id")


def all_variants(returns: np.ndarray) -> dict[str, float]:
    """Every protocol estimator on returns through the as-of close.

    Keys are ``{whittle config}__{field}`` for the 16 Whittle configurations,
    ``jsgrid_ret_{nb}_{nr}__delta``, and ``delta_energy`` on the 60/20 windows.
    A configuration needing more returns than are available is NaN.
    """
    r = np.asarray(returns, dtype=float)
    out: dict[str, float] = {}
    for series in SERIES:
        for n_base, n_recent in WINDOWS:
            for taper in TAPERS:
                name = variant_name(series, n_base, n_recent, taper)
                if len(r) >= n_base + n_recent:
                    fit = doppler_whittle(r, series, n_base, n_recent, taper)
                    for field in WHITTLE_FIELDS:
                        out[f"{name}__{field}"] = float(fit[field])
                else:
                    for field in WHITTLE_FIELDS:
                        out[f"{name}__{field}"] = np.nan
    for n_base, n_recent in JSGRID_WINDOWS:
        key = f"jsgrid_ret_{n_base}_{n_recent}__delta"
        out[key] = doppler_factor(r, n_base, n_recent)["delta"] if len(r) >= n_base + n_recent else np.nan
    out["delta_energy"] = energy_ratio(r, 60, 20) if len(r) >= 80 else np.nan
    return out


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
