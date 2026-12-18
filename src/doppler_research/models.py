"""Simple train-only standardized ridge models for nonnegative variance."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spectral import FEATURES as DOPPLER

STATE = ["rv20", "volume_z"]
EVENT = ["log_prior_event_mean"]
CALIBRATION = ["log_event_garch_ratio"]
MODEL_FEATURES = {
    "state_only": STATE,
    "doppler_only": DOPPLER,
    "doppler_state": STATE + DOPPLER,
    "event_state": EVENT + STATE,
    "event_state_doppler": EVENT + STATE + DOPPLER,
    "event_state_doppler_calibrated": EVENT + CALIBRATION + STATE + DOPPLER,
}
BASELINE_MODELS = ["garch", "historical_event_mean", "historical_event_median", "event_adjusted_garch"]
ALL_MODELS = BASELINE_MODELS + list(MODEL_FEATURES)
FLOOR = 1e-10
LOG_CLIP = (-23.0, 2.0)
RETRANSFORMATIONS = ("exp", "lognormal", "smearing")
# Company slope is used only with at least this many training events, then
# weighted n/(n+8) toward that slope and the rest toward the pooled slope.
PARTIAL_POOL_MIN_EVENTS = 8
PARTIAL_POOL_PRIOR = 8


@dataclass
class RidgeFit:
    """Train-slice ridge on an already logged target. Residuals are in-sample on that slice."""

    intercept: float
    coef: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    categories: tuple[str, ...]
    residual_variance: float
    smear: float
    n: int
    n_features: int
    residuals: np.ndarray


def _ticker_categories(train_tickers: np.ndarray) -> tuple[str, ...]:
    """Dummies for every training ticker except the alphabetically first.

    That reference ticker's level is the intercept. A ticker absent from
    training matches no dummy, so its forecast equals the reference ticker.
    It does not inherit a non-reference company's coefficient. Doppler
    adjustments do not pass tickers at all.
    """
    labels = np.asarray(train_tickers, dtype=str)
    ordered = sorted(set(labels.tolist()))
    return tuple(ordered[1:])


def fit_log_target(train_x: np.ndarray, log_target: np.ndarray, alpha: float,
                   train_tickers: np.ndarray | None = None) -> RidgeFit:
    """Ridge of a log target with train-only scaling and an unpenalized intercept.

    ``residual_variance`` is the mean squared training residual of
    ``log_target - (intercept + zβ)``, before the prediction clip.
    ``smear`` is the mean of ``exp(residual)`` on those same training rows.
    """
    x = np.asarray(train_x, dtype=float)
    target = np.asarray(log_target, dtype=float)
    if x.ndim != 2 or len(target) != len(x):
        raise ValueError("invalid ridge shapes")
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("ridge inputs must be finite")
    n_features = int(x.shape[1])
    categories: tuple[str, ...] = ()
    if train_tickers is not None:
        labels = np.asarray(train_tickers, dtype=str)
        if len(labels) != len(x):
            raise ValueError("ticker effect inputs must match training rows")
        categories = _ticker_categories(labels)
        if categories:
            x = np.column_stack([x, *[(labels == category).astype(float) for category in categories]])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    xs = (x - mean) / scale
    intercept = float(target.mean())
    coef = np.linalg.solve(xs.T @ xs + alpha * np.eye(x.shape[1]), xs.T @ (target - intercept))
    residuals = target - (intercept + xs @ coef)
    return RidgeFit(intercept=intercept, coef=np.asarray(coef, dtype=float), mean=mean, scale=scale,
                    categories=categories, residual_variance=float(np.mean(residuals ** 2)),
                    smear=float(np.mean(np.exp(residuals))), n=int(len(target)),
                    n_features=n_features, residuals=np.asarray(residuals, dtype=float))


def predict_mu(fit: RidgeFit, test_x: np.ndarray, test_tickers: np.ndarray | str | None = None) -> np.ndarray:
    """Unclipped linear predictor on the training standardization. Shape ``(n,)``."""
    z = np.asarray(test_x, dtype=float)
    if z.ndim == 1:
        z = z.reshape(1, -1)
    if z.shape[1] != fit.n_features or not np.isfinite(z).all():
        raise ValueError("invalid ridge test shape")
    if fit.categories:
        if isinstance(test_tickers, str) or (isinstance(test_tickers, np.ndarray) and test_tickers.ndim == 0):
            labels = np.array([str(test_tickers)] * len(z))
        else:
            if test_tickers is None:
                raise ValueError("ticker effect inputs must match training rows")
            labels = np.asarray(test_tickers, dtype=str)
            if len(labels) != len(z):
                raise ValueError("ticker effect inputs must match test rows")
        z = np.column_stack([z, *[(labels == category).astype(float) for category in fit.categories]])
    zs = (z - fit.mean) / fit.scale
    return fit.intercept + zs @ fit.coef


def retransform(mu: np.ndarray, residual_variance: float, smear: float, method: str) -> np.ndarray:
    """Map a log prediction to a variance scale.

    ``exp`` is ``exp(clip(mu))`` and matches the historical ridge forecast.
    ``lognormal`` multiplies by ``exp(0.5 s²)`` and ``smearing`` by the training
    mean of ``exp(residual)``. Both corrections use training residuals only and
    are applied after the clip.
    """
    if method not in RETRANSFORMATIONS:
        raise ValueError(f"unknown retransformation {method}")
    clipped = np.clip(np.asarray(mu, dtype=float), LOG_CLIP[0], LOG_CLIP[1])
    if method == "exp":
        return np.exp(clipped)
    if method == "lognormal":
        return np.exp(clipped + 0.5 * float(residual_variance))
    return np.exp(clipped) * float(smear)


def ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float,
                  train_tickers: np.ndarray | None = None, test_ticker: str | None = None) -> float:
    """Ridge on log variance with train-only scaling and optional ticker effects.

    There is no retransformation: the forecast is ``exp(clip(a + zβ))``, not
    ``exp(E[log y|x] + 0.5 s²)``. See the reference-ticker note on
    ``_ticker_categories``.
    """
    x = np.asarray(train_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    z = np.asarray(test_x, dtype=float)
    if x.ndim != 2 or z.shape != (x.shape[1],) or len(y) != len(x):
        raise ValueError("invalid ridge shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError("ridge inputs must be finite")
    if train_tickers is not None and test_ticker is None:
        raise ValueError("ticker effect inputs must match training rows")
    fit = fit_log_target(x, np.log(np.maximum(y, FLOOR)), alpha, train_tickers)
    mu = predict_mu(fit, z, test_ticker)
    return float(retransform(mu, fit.residual_variance, fit.smear, "exp")[0])


def fit_baseline_residual(train_x: np.ndarray, train_y: np.ndarray, train_baseline: np.ndarray,
                          alpha: float) -> RidgeFit:
    """Ridge of ``log y - log baseline`` with no ticker dummies."""
    target = (np.log(np.maximum(np.asarray(train_y, dtype=float), FLOOR))
              - np.log(np.maximum(np.asarray(train_baseline, dtype=float), FLOOR)))
    if not np.isfinite(target).all():
        raise ValueError("baseline residual target is not finite")
    return fit_log_target(train_x, target, alpha, train_tickers=None)


def adjust_baseline(fit: RidgeFit, test_x: np.ndarray, test_baseline: np.ndarray, method: str) -> np.ndarray:
    """``baseline * retransform(a + zβ)`` using a residual fit."""
    factor = retransform(predict_mu(fit, test_x), fit.residual_variance, fit.smear, method)
    base = np.maximum(np.asarray(test_baseline, dtype=float), FLOOR)
    return base * factor
