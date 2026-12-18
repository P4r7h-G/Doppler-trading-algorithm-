"""Walk-forward pieces for a one-factor Doppler adjustment of a variance baseline.

Training rows are events whose realized window ended strictly before the
forecast as-of. Nothing here reads a price after that close.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import FLOOR, PARTIAL_POOL_MIN_EVENTS, PARTIAL_POOL_PRIOR


def expanding_origins(window_end: np.ndarray, asof: np.ndarray, eligible: np.ndarray,
                      min_train: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Index pairs ``(train, test)`` sharing an as-of date.

    A row trains a forecast only when it is eligible and its ``window_end`` is
    strictly before that as-of. Eligible test rows at the same as-of share the
    training slice. An open target window cannot train, even if its as-of is earlier.
    """
    window_end = np.asarray(window_end, dtype="datetime64[ns]")
    asof = np.asarray(asof, dtype="datetime64[ns]")
    eligible = np.asarray(eligible, dtype=bool)
    if not (len(window_end) == len(asof) == len(eligible)):
        raise ValueError("origin arrays must be aligned")
    if len(asof) == 0:
        return []
    order = np.argsort(asof, kind="mergesort")
    asof_sorted = asof[order]
    splits = np.flatnonzero(np.r_[True, asof_sorted[1:] != asof_sorted[:-1]])
    origins = []
    for group in np.split(order, splits[1:]):
        stamp = asof[group[0]]
        train = np.flatnonzero((window_end < stamp) & eligible)
        test = group[eligible[group]]
        if len(train) < min_train or len(test) == 0:
            continue
        if np.intersect1d(train, test).size:
            raise RuntimeError("a forecast row is inside its own training set")
        origins.append((train, test))
    return origins


def variance_components(returns: np.ndarray) -> dict[str, float]:
    """Daily, weekly and monthly realized variance from returns through the as-of close.

    ``rv_d`` is the last squared return, ``rv_w`` the mean of the last 5, and
    ``rv_m`` the mean of the last 22. The caller passes only returns known at the as-of.
    """
    sq = np.asarray(returns, dtype=float) ** 2
    if len(sq) < 22 or not np.isfinite(sq).all():
        raise ValueError("HAR components need 22 finite returns")
    return {"rv_d": float(sq[-1]), "rv_w": float(sq[-5:].mean()), "rv_m": float(sq[-22:].mean())}


def har_coefficients(rv_d: np.ndarray, rv_w: np.ndarray, rv_m: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """OLS ``y = b0 + b1 rv_d + b2 rv_w + b3 rv_m`` on training events."""
    y = np.asarray(realized, dtype=float)
    design = np.column_stack([np.ones(len(y)), rv_d, rv_w, rv_m])
    if len(y) < 4 or not np.isfinite(design).all() or not np.isfinite(y).all():
        raise ValueError("HAR needs four finite training rows")
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(coef, dtype=float)


def har_predict(coef: np.ndarray, rv_d: np.ndarray, rv_w: np.ndarray, rv_m: np.ndarray) -> np.ndarray:
    """Linear HAR forecast of the h-day variance sum, floored at 1e-10."""
    pred = (coef[0] + coef[1] * np.asarray(rv_d, dtype=float) + coef[2] * np.asarray(rv_w, dtype=float)
            + coef[3] * np.asarray(rv_m, dtype=float))
    return np.maximum(pred, FLOOR)


def partial_pool_weight(n_company: int, minimum: int = PARTIAL_POOL_MIN_EVENTS,
                        prior: int = PARTIAL_POOL_PRIOR) -> float:
    """Weight on the company slope. Zero until ``minimum`` training events, then ``n/(n+prior)``."""
    n = int(n_company)
    if n < minimum:
        return 0.0
    return n / (n + prior)


def partial_pool_slope(n_company: int, company_slope: float, pooled_slope: float,
                       minimum: int = PARTIAL_POOL_MIN_EVENTS, prior: int = PARTIAL_POOL_PRIOR) -> float:
    """Shrink the company Doppler slope toward the pooled slope. The intercept stays pooled."""
    weight = partial_pool_weight(n_company, minimum, prior)
    return weight * float(company_slope) + (1.0 - weight) * float(pooled_slope)


def ridge_slope_standardized(z: np.ndarray, target: np.ndarray, alpha: float) -> tuple[float, float]:
    """Unpenalized intercept and ridge slope.

    ``z`` must already be in the pooled training's standard units. This recenters
    within the rows it is given and does not divide by their own standard deviation,
    so a company slope stays in the same units as the pooled slope.
    """
    z = np.asarray(z, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(z) != len(target) or len(z) < 1:
        raise ValueError("slope inputs must be aligned and nonempty")
    if not np.isfinite(z).all() or not np.isfinite(target).all():
        raise ValueError("slope inputs must be finite")
    intercept = float(target.mean())
    centered = z - float(z.mean())
    slope = float(np.dot(centered, target - intercept) / (float(np.dot(centered, centered)) + alpha))
    return intercept, slope


def qlike_loss(forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    p = np.maximum(np.asarray(forecast, dtype=float), FLOOR)
    y = np.asarray(realized, dtype=float)
    return np.log(p) + y / p


def paired_bootstrap(delta: np.ndarray, clusters: np.ndarray, replicates: int = 1000,
                     seed: int = 17) -> dict[str, float]:
    """Week-cluster bootstrap of a paired mean. Negative delta means the first model has lower QLIKE."""
    delta = np.asarray(delta, dtype=float)
    clusters = np.asarray(clusters)
    if len(delta) != len(clusters) or len(delta) == 0:
        raise ValueError("bootstrap delta and clusters must be aligned and nonempty")
    codes, unique = pd.factorize(clusters, sort=False)
    sums = np.zeros(len(unique), dtype=float)
    counts = np.zeros(len(unique), dtype=float)
    np.add.at(sums, codes, delta)
    np.add.at(counts, codes, 1.0)
    out = {"mean_delta": float(delta.mean()), "n_clusters": int(len(unique)),
           "fraction_negative": float(np.mean(delta < 0)), "replicates": int(replicates), "seed": int(seed)}
    if len(unique) < 2:
        out["ci_low"] = np.nan
        out["ci_high"] = np.nan
        return out
    rng = np.random.default_rng(seed)
    draw_ix = rng.integers(0, len(unique), size=(replicates, len(unique)))
    draws = sums[draw_ix].sum(axis=1) / counts[draw_ix].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    out["ci_low"] = float(low)
    out["ci_high"] = float(high)
    out["p_value"] = float(min(1.0, 2.0 * min(np.mean(draws <= 0), np.mean(draws >= 0))))
    return out


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="mergesort")
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class QlikeFit:
    intercept: float
    coef: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    iterations: int
    converged: bool
    train_mean_ratio: float


ETA_CLIP = 50.0


def _standardize(x: np.ndarray | None, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    design = np.zeros((n, 0)) if x is None else np.asarray(x, dtype=float).reshape(n, -1)
    mean = design.mean(axis=0) if design.shape[1] else np.zeros(0)
    scale = design.std(axis=0) if design.shape[1] else np.zeros(0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return (design - mean) / scale, mean, scale


def fit_qlike_offset(offset_log_b: np.ndarray, x: np.ndarray | None, realized: np.ndarray, lam: float,
                     tol: float = 1e-10, max_iter: int = 100) -> QlikeFit:
    """Minimize ``Σ [log v + RV/v] + (λ/2)|β|²`` for ``v = exp(offset + a + zβ)``.

    ``z`` is ``x`` standardized with its own (training) mean and sd, ddof 0;
    the intercept is not penalized. The objective is convex, so penalized Newton
    with step halving reaches the unique optimum. With an unpenalized intercept
    the optimum satisfies ``mean(RV/v) = 1`` on the training rows.
    """
    offset = np.asarray(offset_log_b, dtype=float)
    y = np.asarray(realized, dtype=float)
    n = len(y)
    if len(offset) != n or n == 0:
        raise ValueError("offset and realized must be aligned and nonempty")
    if not np.isfinite(offset).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("QLIKE fit needs finite offsets and nonnegative finite realized variance")
    z, mean, scale = _standardize(x, n)
    if not np.isfinite(z).all():
        raise ValueError("QLIKE fit needs finite regressors")
    design = np.column_stack([np.ones(n), z])
    penalty = np.r_[0.0, np.full(z.shape[1], float(lam))]
    theta = np.zeros(design.shape[1])
    theta[0] = np.log(max(np.mean(y / np.exp(offset)), 1e-300))

    def objective(t: np.ndarray) -> float:
        eta = np.clip(offset + design @ t, -ETA_CLIP, ETA_CLIP)
        return float(np.sum(eta + y * np.exp(-eta)) + 0.5 * np.sum(penalty * t ** 2))

    current = objective(theta)
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        eta = np.clip(offset + design @ theta, -ETA_CLIP, ETA_CLIP)
        w = y * np.exp(-eta)
        grad = design.T @ (1.0 - w) + penalty * theta
        hess = design.T @ (design * w[:, None]) + np.diag(penalty)
        hess[np.diag_indices_from(hess)] += 1e-12
        step = np.linalg.solve(hess, grad)
        size = 1.0
        while size > 1e-8:
            candidate = theta - size * step
            value = objective(candidate)
            if value <= current + 1e-12 * abs(current):
                break
            size *= 0.5
        theta, current = candidate, value
        if np.max(np.abs(size * step)) < tol:
            converged = True
            break
    eta = np.clip(offset + design @ theta, -ETA_CLIP, ETA_CLIP)
    return QlikeFit(float(theta[0]), theta[1:].copy(), mean, scale, iterations, converged,
                    float(np.mean(y * np.exp(-eta))))


def predict_qlike_offset(fit: QlikeFit, offset_log_b: np.ndarray, x: np.ndarray | None) -> np.ndarray:
    offset = np.asarray(offset_log_b, dtype=float)
    n = len(offset)
    design = np.zeros((n, 0)) if x is None else np.asarray(x, dtype=float).reshape(n, -1)
    z = (design - fit.mean) / fit.scale if design.shape[1] else design
    return np.exp(np.clip(offset + fit.intercept + z @ fit.coef, -ETA_CLIP, ETA_CLIP))
