"""Does a one-factor Doppler shift improve event-adjusted GARCH?

The forecast is

    RV = RV_event_adjusted_garch * retransform(a + b * z)

where z is the training-standardized Doppler factor δ = log(s_hat), s_hat warps the
baseline spectrum onto the recent spectrum, and (a, b) is a ridge of
log(realized) - log(RV_event_adjusted_garch) with an unpenalized intercept.
No ticker dummies. Training rows are earlier events whose target window has
already closed. Reads outputs/earnings/event_features.csv and does not refit GARCH.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from doppler_research.adjustment import (  # noqa: E402
    expanding_origins,
    har_coefficients,
    har_predict,
    paired_bootstrap,
    partial_pool_slope,
    qlike_loss,
    ridge_slope_standardized,
    variance_components,
)
from doppler_research.models import (  # noqa: E402
    FLOOR,
    MODEL_FEATURES,
    PARTIAL_POOL_MIN_EVENTS,
    PARTIAL_POOL_PRIOR,
    RETRANSFORMATIONS,
    adjust_baseline,
    fit_baseline_residual,
    fit_log_target,
    predict_mu,
    retransform,
)
from doppler_research.pipeline import Config, asof_index  # noqa: E402
from doppler_research.spectral import (  # noqa: E402
    ENERGY_FEATURES,
    FEATURES,
    SHAPE_FEATURES,
    doppler_factor,
    features,
)
from holdout_decade import TEST_END, frozen_comparables  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "earnings" / "event_features.csv"
WALK_PATH = ROOT / "outputs" / "earnings" / "all_forecasts.csv"
HOLDOUT_PATH = ROOT / "outputs" / "earnings_decade_holdout" / "holdout_forecasts.csv"
CONFIG_PATH = ROOT / "config.kaggle.json"
PRICE_PATH = ROOT / "data" / "earnings" / "prices.csv"
EVENT_PATH = ROOT / "data" / "earnings" / "events.csv"
OUTPUT = ROOT / "outputs" / "doppler_adjustment"
SPLIT = pd.Timestamp("2015-01-01")
CACHE_VERSION = "js-geomspace-0.5-2-41-unpenalized-v1"
LEGACY = ["state_only", "doppler_state", "event_state_doppler"]
BENCHMARKS = ["event_adjusted_garch", "historical_event_mean"]
DEFINITION = (
    "delta = log(s_hat). s_hat is the point on geomspace(0.5, 2.0, 41) minimizing "
    "Jensen-Shannon divergence between the recent spectrum (last 20 returns) and the "
    "renormalized baseline spectrum (returns [-80:-20]) after the map p(f) -> p(f/s). "
    "Both spectra use a Hann window, rFFT, dropped DC, and the 32-point grid from 1/60 to 1/2. "
    "delta > 0 means the recent spectrum is shifted toward higher frequencies. "
    "RV_enhanced = RV_event_adjusted_garch * retransform(a + b * z), "
    "z = (delta - training mean) / training sd (ddof 0), "
    "a and b from ridge of log(y) - log(RV_event_adjusted_garch) with penalty alpha, "
    "unpenalized intercept, and no ticker dummies. "
    "retransform is exp(clip(mu, -23, 2)), or that times exp(0.5 s^2) or the training "
    "Duan smear mean(exp(residual)). Residuals are training-slice only."
)


def _finite_mask(predictions: dict[str, np.ndarray]) -> np.ndarray:
    mask = np.ones(len(next(iter(predictions.values()))), dtype=bool)
    for values in predictions.values():
        mask &= np.isfinite(np.asarray(values, dtype=float))
    return mask


def score_block(frame: pd.DataFrame, predictions: dict[str, np.ndarray], experiment: str,
                extra_mask: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = _finite_mask(predictions)
    if extra_mask is not None:
        mask &= np.asarray(extra_mask, dtype=bool)
    if not mask.any():
        raise RuntimeError(f"{experiment}: empty common sample")
    idx = np.flatnonzero(mask)
    sub = frame.iloc[idx]
    pieces = []
    for model, values in predictions.items():
        pieces.append(pd.DataFrame({
            "event_id": sub["event_id"].to_numpy(),
            "horizon_sessions": sub["horizon_sessions"].to_numpy(),
            "ticker": sub["ticker"].to_numpy(),
            "asof_date": sub["asof_date"].to_numpy(),
            "observed_variance": sub["realized_variance"].to_numpy(dtype=float),
            "model": model,
            "forecast_variance": np.maximum(np.asarray(values, dtype=float)[idx], FLOOR),
        }))
    long = pd.concat(pieces, ignore_index=True)
    long["asof_date"] = pd.to_datetime(long["asof_date"])
    long["qlike"] = qlike_loss(long["forecast_variance"], long["observed_variance"])
    long["cluster"] = long["asof_date"].dt.to_period("W").astype(str)
    rows = []
    for (horizon, model), part in long.groupby(["horizon_sessions", "model"], sort=False):
        forecast = part["forecast_variance"].to_numpy(dtype=float)
        realized = part["observed_variance"].to_numpy(dtype=float)
        rows.append({
            "experiment": experiment, "horizon_sessions": int(horizon), "model": model, "n": int(len(part)),
            "qlike": float(part["qlike"].mean()),
            "bias": float(forecast.mean() - realized.mean()),
            "mean_forecast": float(forecast.mean()), "mean_realized": float(realized.mean()),
            "forecast_over_realized": float(forecast.mean() / realized.mean()),
        })
    boots = []
    for horizon, part in long.groupby("horizon_sessions", sort=False):
        wide = part.pivot(index="event_id", columns="model", values="qlike")
        clusters = part.drop_duplicates("event_id").set_index("event_id")["cluster"]
        for model in wide.columns:
            if model in BENCHMARKS:
                continue
            for benchmark in BENCHMARKS:
                if benchmark not in wide.columns:
                    continue
                paired = wide[[model, benchmark]].dropna()
                stats = paired_bootstrap(paired[model].to_numpy() - paired[benchmark].to_numpy(),
                                         clusters.loc[paired.index].to_numpy(), replicates=1000, seed=17)
                boots.append({"experiment": experiment, "horizon_sessions": int(horizon), "model": model,
                              "benchmark": benchmark, "n": int(len(paired)), **stats})
    return pd.DataFrame(rows), pd.DataFrame(boots)


def _origins(frame: pd.DataFrame, eligible: np.ndarray, min_train: int):
    return expanding_origins(frame["window_end_date"].to_numpy(), frame["asof_date"].to_numpy(),
                             eligible, min_train)


def _scored_mask(n: int, origins) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for _, test in origins:
        mask[test] = True
    return mask


def legacy_forecasts(frame: pd.DataFrame, origins, alpha: float) -> dict[str, np.ndarray]:
    y = frame["realized_variance"].to_numpy(dtype=float)
    tickers = frame["ticker"].to_numpy()
    out = {}
    for name in LEGACY:
        x = frame[MODEL_FEATURES[name]].to_numpy(dtype=float)
        stored = {method: np.full(len(frame), np.nan) for method in RETRANSFORMATIONS}
        for train, test in origins:
            fit = fit_log_target(x[train], np.log(np.maximum(y[train], FLOOR)), alpha, tickers[train])
            mu = predict_mu(fit, x[test], tickers[test])
            for method in RETRANSFORMATIONS:
                stored[method][test] = retransform(mu, fit.residual_variance, fit.smear, method)
        for method, values in stored.items():
            out[f"{name}__{method}"] = values
    return out


def residual_forecasts(x: np.ndarray, y: np.ndarray, baseline: np.ndarray, origins, alpha: float,
                       prefix: str) -> dict[str, np.ndarray]:
    design = x.reshape(-1, 1) if np.asarray(x).ndim == 1 else np.asarray(x, dtype=float)
    stored = {method: np.full(len(y), np.nan) for method in RETRANSFORMATIONS}
    for train, test in origins:
        fit = fit_baseline_residual(design[train], y[train], baseline[train], alpha)
        for method in RETRANSFORMATIONS:
            stored[method][test] = adjust_baseline(fit, design[test], baseline[test], method)
    return {f"{prefix}__{method}": values for method, values in stored.items()}


def partial_pool_forecasts(delta: np.ndarray, y: np.ndarray, baseline: np.ndarray, tickers: np.ndarray,
                           origins, alpha: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    stored = {method: np.full(len(y), np.nan) for method in RETRANSFORMATIONS}
    weights = np.full(len(y), np.nan)
    log_y = np.log(np.maximum(y, FLOOR))
    log_base = np.log(np.maximum(baseline, FLOOR))
    target = log_y - log_base
    for train, test in origins:
        fit = fit_baseline_residual(delta[train].reshape(-1, 1), y[train], baseline[train], alpha)
        mean = float(fit.mean[0])
        scale = float(fit.scale[0])
        pooled_slope = float(fit.coef[0])
        z_train = (delta[train] - mean) / scale
        train_tickers = np.asarray(tickers[train])
        company_slope = {}
        company_n = {}
        for ticker in np.unique(train_tickers):
            chosen = train_tickers == ticker
            company_n[ticker] = int(chosen.sum())
            if company_n[ticker] >= PARTIAL_POOL_MIN_EVENTS:
                _, company_slope[ticker] = ridge_slope_standardized(z_train[chosen], target[train][chosen], alpha)
        z_test = (delta[test] - mean) / scale
        slope = np.empty(len(test), dtype=float)
        weight = np.empty(len(test), dtype=float)
        for i, ticker in enumerate(np.asarray(tickers[test])):
            n_company = company_n.get(str(ticker), 0)
            weight[i] = 0.0 if n_company < PARTIAL_POOL_MIN_EVENTS else n_company / (n_company + PARTIAL_POOL_PRIOR)
            slope[i] = partial_pool_slope(n_company, company_slope.get(str(ticker), pooled_slope), pooled_slope)
        mu = fit.intercept + slope * z_test
        for method in RETRANSFORMATIONS:
            factor = retransform(mu, fit.residual_variance, fit.smear, method)
            stored[method][test] = np.maximum(baseline[test], FLOOR) * factor
        weights[test] = weight
    return {f"doppler_shift_partial__{method}": values for method, values in stored.items()}, weights


def har_forecasts(frame: pd.DataFrame, origins) -> np.ndarray:
    y = frame["realized_variance"].to_numpy(dtype=float)
    rv_d = frame["rv_d"].to_numpy(dtype=float)
    rv_w = frame["rv_w"].to_numpy(dtype=float)
    rv_m = frame["rv_m"].to_numpy(dtype=float)
    out = np.full(len(frame), np.nan)
    for train, test in origins:
        coef = har_coefficients(rv_d[train], rv_w[train], rv_m[train], y[train])
        out[test] = har_predict(coef, rv_d[test], rv_w[test], rv_m[test])
    return out


def benchmarks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "garch": frame["garch"].to_numpy(dtype=float),
        "event_adjusted_garch": frame["event_adjusted_garch"].to_numpy(dtype=float),
        "historical_event_mean": frame["historical_event_mean"].to_numpy(dtype=float),
    }


def compute_factors(prices: pd.DataFrame, events: pd.DataFrame, panel_ids: set[str], config: Config) -> pd.DataFrame:
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    if prices.duplicated(["ticker", "date"]).any():
        raise RuntimeError("duplicate ticker-date prices")
    if (prices["close"] <= 0).any():
        raise RuntimeError("nonpositive close in the earnings price file")
    groups = {ticker: part.reset_index(drop=True) for ticker, part in prices.groupby("ticker", sort=False)}
    eligible = events[events["confidence"].isin(config.eligible_confidence)].copy()
    rows = []
    clean_names = [f"clean_{name}" for name in FEATURES]
    for ticker, ev in eligible.groupby("ticker", sort=False):
        if ticker not in groups:
            continue
        g = groups[ticker]
        dates = pd.to_datetime(g["date"]).to_numpy()
        close = g["close"].to_numpy(dtype=float)
        prev_i = None
        for rec in ev.sort_values(["announcement_date", "event_id"]).itertuples(index=False):
            asof_i, _reason = asof_index(dates, pd.Timestamp(rec.announcement_date), rec.session)
            if asof_i is None:
                continue
            if rec.event_id in panel_ids:
                returns = np.diff(np.log(close[: asof_i + 1]))
                if len(returns) < 80 or not np.isfinite(returns).all():
                    raise RuntimeError(f"{rec.event_id} does not have 80 finite returns through its as-of")
                factor = doppler_factor(returns)
                components = variance_components(returns)
                row = {"event_id": rec.event_id, "price_asof": pd.Timestamp(dates[asof_i]), **factor, **components,
                       "clean_ok": False, "clean_spectral_ok": False, "clean_reason": "no_prior_event",
                       "delta_clean": np.nan, "scale_clean": np.nan, "distance_clean": np.nan,
                       "prior_shock_in_window": False, "prior_gap_sessions": np.nan,
                       "prior_asof_date": pd.NaT}
                for name in clean_names:
                    row[name] = np.nan
                if prev_i is not None:
                    gap = int(asof_i - prev_i)
                    row["prior_gap_sessions"] = gap
                    row["prior_shock_in_window"] = 0 < gap <= 80
                    row["prior_asof_date"] = pd.Timestamp(dates[prev_i])
                    pre = np.diff(np.log(close[:prev_i]))
                    if len(pre) < 80 or not np.isfinite(pre).all():
                        row["clean_reason"] = "insufficient_history"
                    else:
                        shifted = doppler_factor(pre)
                        row.update({"clean_ok": True, "clean_reason": "stopped_before_prior_asof",
                                    "delta_clean": shifted["delta"], "scale_clean": shifted["scale"],
                                    "distance_clean": shifted["distance"]})
                        if len(pre) >= 82:
                            spectrum = features(pre)
                            row["clean_spectral_ok"] = True
                            for name, value in spectrum.items():
                                row[f"clean_{name}"] = value
                rows.append(row)
            prev_i = asof_i
    return pd.DataFrame(rows)


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def load_factors(panel: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, dict]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = OUTPUT / "doppler_factors.csv"
    meta_path = OUTPUT / "doppler_factors_meta.json"
    needed = set(panel["event_id"].unique())
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == CACHE_VERSION:
            cached = pd.read_csv(cache, parse_dates=["price_asof", "prior_asof_date"])
            if needed <= set(cached["event_id"]):
                print(f"reusing cached Doppler factors: {cache}", flush=True)
                for column in ("clean_ok", "clean_spectral_ok", "prior_shock_in_window"):
                    cached[column] = _as_bool(cached[column])
                return cached, meta
    print("computing Doppler factors from prices through each as-of", flush=True)
    prices = pd.read_csv(PRICE_PATH, usecols=["ticker", "date", "close"], parse_dates=["date"])
    events = pd.read_csv(EVENT_PATH, parse_dates=["announcement_date"])
    factors = compute_factors(prices, events, needed, config)
    missing = needed - set(factors["event_id"])
    if missing:
        raise RuntimeError(f"{len(missing)} panel events have no Doppler factor")
    for column in ("clean_ok", "clean_spectral_ok", "prior_shock_in_window"):
        factors[column] = _as_bool(factors[column])
    factors.to_csv(cache, index=False)
    meta = {"version": CACHE_VERSION, "n_events": int(factors["event_id"].nunique()),
            "definition": DEFINITION,
            "price_min": str(pd.to_datetime(prices["date"]).min().date()),
            "price_max": str(pd.to_datetime(prices["date"]).max().date())}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return factors, meta


def attach_factors(panel: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    merged = panel.merge(factors, on="event_id", how="left", validate="many_to_one")
    if merged["delta"].isna().any():
        raise RuntimeError("Doppler factor missing after merge")
    mismatch = pd.to_datetime(merged["asof_date"]) != pd.to_datetime(merged["price_asof"])
    if mismatch.any():
        sample = merged.loc[mismatch, ["event_id", "asof_date", "price_asof"]].head(5)
        raise RuntimeError(f"as-of dates disagree with the price file:\n{sample}")
    panel_flag = merged["prior_event_in_spectral_window"].fillna(False).to_numpy(dtype=bool)
    mine = merged["prior_shock_in_window"].fillna(False).to_numpy(dtype=bool)
    # The panel flag is on every horizon row; compare unique events.
    events = merged.drop_duplicates("event_id")
    disagree = int((events["prior_event_in_spectral_window"].fillna(False).to_numpy(dtype=bool)
                    != events["prior_shock_in_window"].fillna(False).to_numpy(dtype=bool)).sum())
    merged.attrs["prior_flag_disagreements"] = disagree
    if disagree:
        print(f"prior-shock flag disagreements vs panel: {disagree}", flush=True)
    del panel_flag, mine
    return merged


def keys_of(frame: pd.DataFrame, mask: np.ndarray) -> set[tuple]:
    idx = np.flatnonzero(mask)
    return set(zip(frame.iloc[idx]["event_id"].tolist(), frame.iloc[idx]["horizon_sessions"].astype(int).tolist()))


def check_walk_forward_ids(frame: pd.DataFrame, mask: np.ndarray, stored: pd.DataFrame, horizon: int) -> None:
    got = keys_of(frame, mask)
    expected = set(zip(stored.loc[stored["horizon_sessions"] == horizon, "event_id"], 
                       stored.loc[stored["horizon_sessions"] == horizon, "horizon_sessions"].astype(int)))
    if got != expected:
        raise RuntimeError(f"h={horizon}: scored events {len(got)} vs cached walk-forward {len(expected)}; "
                           f"missing {len(expected - got)} extra {len(got - expected)}")


def check_stored_forecast(frame: pd.DataFrame, values: np.ndarray, stored: pd.DataFrame, model: str,
                          label: str) -> dict:
    mine = pd.DataFrame({"event_id": frame["event_id"].to_numpy(),
                         "horizon_sessions": frame["horizon_sessions"].to_numpy(),
                         "mine": values})
    mine = mine[np.isfinite(mine["mine"])]
    ref = stored.loc[stored["model"] == model, ["event_id", "horizon_sessions", "forecast_variance"]]
    both = mine.merge(ref, on=["event_id", "horizon_sessions"], how="inner")
    if both.empty:
        return {"label": label, "n": 0}
    gap = (both["mine"] - both["forecast_variance"]).abs()
    scale = np.maximum(both["forecast_variance"].abs(), FLOOR)
    report = {"label": label, "n": int(len(both)), "max_abs": float(gap.max()),
              "median_abs": float(gap.median()), "max_relative": float((gap / scale).max())}
    print(f"match {label}: n={report['n']} max_abs={report['max_abs']:.3e} "
          f"max_rel={report['max_relative']:.3e}", flush=True)
    if report["max_relative"] > 1e-3 and report["max_abs"] > 1e-6:
        raise RuntimeError(f"{label} does not match the cached forecast: {report}")
    return report


def choose_method(scores: pd.DataFrame) -> dict:
    means = {}
    for method in RETRANSFORMATIONS:
        part = scores[(scores["experiment"] == "1_retransform") & scores["model"].str.endswith(f"__{method}")]
        means[method] = float(part["qlike"].mean())
    chosen = min(RETRANSFORMATIONS, key=lambda method: (means[method], method != "exp"))
    return {"chosen": chosen, "mean_pooled_qlike": means,
            "correction_improved_average_qlike": bool(chosen != "exp" and means[chosen] < means["exp"])}


def run_expanding(panel: pd.DataFrame, config: Config, stored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    score_parts, boot_parts = [], []
    diagnostics = {"partial_pool_weight_mean": {}, "partial_pool_fraction_positive": {},
                   "clip_fraction_exp": {}, "alpha_same_events": True}
    for horizon, frame in panel.groupby("horizon_sessions", sort=True):
        frame = frame.reset_index(drop=True)
        print(f"expanding h={horizon} rows={len(frame)}", flush=True)
        eligible = frame["comparable_level"].fillna(-1).to_numpy() >= 0
        origins = _origins(frame, eligible, config.min_train_events)
        scored = _scored_mask(len(frame), origins)
        check_walk_forward_ids(frame, scored, stored, int(horizon))
        y = frame["realized_variance"].to_numpy(dtype=float)
        baseline = frame["event_adjusted_garch"].to_numpy(dtype=float)
        tickers = frame["ticker"].astype(str).to_numpy()
        started = time.perf_counter()
        preds = benchmarks(frame)
        preds.update(legacy_forecasts(frame, origins, config.ridge_alpha))
        print(f"  legacy ridge {time.perf_counter() - started:.1f}s", flush=True)
        delta = frame["delta"].to_numpy(dtype=float)
        preds.update(residual_forecasts(delta, y, baseline, origins, config.ridge_alpha, "doppler_shift"))
        preds.update(residual_forecasts(frame[FEATURES].to_numpy(dtype=float), y, baseline, origins,
                                        config.ridge_alpha, "spectral_residual"))
        preds.update(residual_forecasts(frame[list(ENERGY_FEATURES)].to_numpy(dtype=float), y, baseline, origins,
                                        config.ridge_alpha, "energy_residual"))
        preds.update(residual_forecasts(frame[list(SHAPE_FEATURES)].to_numpy(dtype=float), y, baseline, origins,
                                        config.ridge_alpha, "shape_residual"))
        partial, weights = partial_pool_forecasts(delta, y, baseline, tickers, origins, config.ridge_alpha)
        preds.update(partial)
        preds["har_rv"] = har_forecasts(frame, origins)
        for alpha in (1.0, 100.0):
            tag = f"doppler_shift_alpha{int(alpha)}"
            preds.update(residual_forecasts(delta, y, baseline, origins, alpha, tag))
        preds["doppler_shift_alpha10__exp"] = preds["doppler_shift__exp"]
        preds["doppler_shift_alpha10__lognormal"] = preds["doppler_shift__lognormal"]
        preds["doppler_shift_alpha10__smearing"] = preds["doppler_shift__smearing"]
        # Benchmarks exist on every comparable row. Walk-forward forecasts exist only
        # after min_train_events, so compare the fitted models with each other and
        # require the benchmarks to be finite on that scored set.
        main_keys = [key for key in preds if not key.startswith("doppler_shift_alpha")
                     and key not in ("garch", "event_adjusted_garch", "historical_event_mean")]
        masks = {key: np.isfinite(preds[key]) for key in main_keys}
        reference = masks["doppler_shift__exp"]
        if any(not np.array_equal(masks[key], reference) for key in main_keys):
            bad = [key for key in main_keys if not np.array_equal(masks[key], reference)]
            raise RuntimeError(f"h={horizon}: expanding models are not on the same events: {bad}")
        for key in ("garch", "event_adjusted_garch", "historical_event_mean"):
            if not np.isfinite(preds[key][reference]).all():
                raise RuntimeError(f"h={horizon}: {key} is missing on a scored event")
        alpha_masks = [np.isfinite(preds[f"doppler_shift_alpha{int(alpha)}__exp"]) for alpha in (1, 10, 100)]
        if any(not np.array_equal(mask, reference) for mask in alpha_masks):
            diagnostics["alpha_same_events"] = False
            raise RuntimeError(f"h={horizon}: alpha sensitivity changed the event set")
        log_ratio = np.log(np.maximum(preds["doppler_shift__exp"], FLOOR) / np.maximum(baseline, FLOOR))
        diagnostics["clip_fraction_exp"][str(int(horizon))] = {
            "at_upper": float(np.nanmean(np.abs(log_ratio - 2) < 1e-6)),
            "at_lower": float(np.nanmean(np.abs(log_ratio + 23) < 1e-6)),
        }
        used = weights[reference]
        diagnostics["partial_pool_weight_mean"][str(int(horizon))] = float(np.nanmean(used))
        diagnostics["partial_pool_fraction_positive"][str(int(horizon))] = float(np.mean(used > 0))
        blocks = {
            "1_retransform": [f"{name}__{method}" for name in LEGACY for method in RETRANSFORMATIONS] + BENCHMARKS + ["garch"],
            "2_adjustment": [f"doppler_shift__{method}" for method in RETRANSFORMATIONS]
                            + [f"spectral_residual__{method}" for method in RETRANSFORMATIONS] + BENCHMARKS + ["garch"],
            "4_har": ["har_rv", "doppler_shift__exp", "doppler_shift__smearing"] + BENCHMARKS + ["garch"],
            "5_energy_shape": [f"{name}__{method}" for name in ("energy_residual", "shape_residual", "doppler_shift")
                               for method in RETRANSFORMATIONS] + BENCHMARKS,
            "6_partial_pool": [f"doppler_shift_partial__{method}" for method in RETRANSFORMATIONS]
                              + [f"doppler_shift__{method}" for method in RETRANSFORMATIONS] + BENCHMARKS,
            "alpha": [f"doppler_shift_alpha{int(alpha)}__{method}" for alpha in (1, 10, 100)
                      for method in RETRANSFORMATIONS] + BENCHMARKS,
        }
        for experiment, columns in blocks.items():
            scores, boots = score_block(frame, {key: preds[key] for key in columns}, experiment)
            score_parts.append(scores)
            boot_parts.append(boots)
        clean_eligible = eligible & frame["clean_ok"].to_numpy(dtype=bool) & np.isfinite(frame["delta_clean"])
        clean_origins = _origins(frame, clean_eligible, config.min_train_events)
        clean_preds = benchmarks(frame)
        clean_preds.update(residual_forecasts(frame["delta_clean"].to_numpy(dtype=float), y, baseline,
                                               clean_origins, config.ridge_alpha, "doppler_shift_clean"))
        spectral_eligible = clean_eligible & frame["clean_spectral_ok"].to_numpy(dtype=bool)
        spectral_origins = _origins(frame, spectral_eligible, config.min_train_events)
        clean_preds.update(residual_forecasts(frame[[f"clean_{name}" for name in FEATURES]].to_numpy(dtype=float),
                                               y, baseline, spectral_origins, config.ridge_alpha,
                                               "spectral_residual_clean"))
        # Score the Doppler clean model on its own rows, and the spectral clean model on its rows.
        d_scores, d_boots = score_block(frame, {key: clean_preds[key] for key in
                                                [f"doppler_shift_clean__{m}" for m in RETRANSFORMATIONS] + BENCHMARKS},
                                        "3_clean_doppler")
        s_scores, s_boots = score_block(frame, {key: clean_preds[key] for key in
                                                [f"spectral_residual_clean__{m}" for m in RETRANSFORMATIONS] + BENCHMARKS},
                                        "3_clean_spectral")
        shock = frame["prior_shock_in_window"].to_numpy(dtype=bool)
        shock_scores, shock_boots = score_block(
            frame, {key: clean_preds[key] for key in [f"doppler_shift_clean__{m}" for m in RETRANSFORMATIONS] + BENCHMARKS},
            "3_clean_doppler_shock_in_window", extra_mask=shock)
        score_parts.extend([d_scores, s_scores, shock_scores])
        boot_parts.extend([d_boots, s_boots, shock_boots])
        check_stored_forecast(frame, preds["event_state_doppler__exp"], stored, "event_state_doppler",
                              f"expanding event_state_doppler exp h={horizon}")
        print(f"  h={horizon} done {time.perf_counter() - started:.1f}s", flush=True)
    return pd.concat(score_parts, ignore_index=True), pd.concat(boot_parts, ignore_index=True), diagnostics


def run_frozen(panel: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    history = panel[panel["window_end_date"] < SPLIT].copy()
    test = panel[(panel["asof_date"] >= SPLIT) & (panel["asof_date"] < TEST_END)].copy()
    saved_ratio = test[["event_id", "horizon_sessions", "event_garch_ratio"]].rename(
        columns={"event_garch_ratio": "expanding_ratio"})
    comps = frozen_comparables(history, test, config)
    drop = [column for column in comps.columns if column in test.columns and column not in ("event_id", "horizon_sessions")]
    test = test.drop(columns=drop).merge(comps, on=["event_id", "horizon_sessions"], how="left")
    test["event_adjusted_garch"] = test["garch"].to_numpy(dtype=float) * test["event_garch_ratio"].to_numpy(dtype=float)
    ready = test[test["comparable_level"] >= 0].copy()
    compared = ready.merge(saved_ratio, on=["event_id", "horizon_sessions"], how="left")
    changed = (compared["event_garch_ratio"] - compared["expanding_ratio"]).abs() > 1e-8
    info = {"train_window_end_before": str(SPLIT.date()), "test_asof_from": str(SPLIT.date()),
            "test_asof_before": str(TEST_END.date()),
            "fraction_frozen_multiplier_differs_from_expanding": float(changed.mean()),
            "test_event_horizons": int(len(ready)), "test_events": int(ready["event_id"].nunique())}
    if history["window_end_date"].max() >= SPLIT:
        raise RuntimeError("frozen training window closes after the split")
    score_parts, boot_parts = [], []
    held = []
    for horizon, part in ready.groupby("horizon_sessions", sort=True):
        part = part.reset_index(drop=True)
        hist = history[(history["horizon_sessions"] == horizon) & (history["comparable_level"] >= 0)].reset_index(drop=True)
        if len(hist) < config.min_train_events:
            raise RuntimeError(f"frozen h={horizon} has only {len(hist)} training rows")
        if set(hist["event_id"]) & set(part["event_id"]):
            raise RuntimeError("frozen training overlaps test events")
        y_train = hist["realized_variance"].to_numpy(dtype=float)
        base_train = hist["event_adjusted_garch"].to_numpy(dtype=float)
        y_test = part["realized_variance"].to_numpy(dtype=float)
        base_test = part["event_adjusted_garch"].to_numpy(dtype=float)
        preds = benchmarks(part)
        for name in LEGACY:
            fit = fit_log_target(hist[MODEL_FEATURES[name]].to_numpy(dtype=float),
                                 np.log(np.maximum(y_train, FLOOR)), config.ridge_alpha,
                                 hist["ticker"].to_numpy())
            mu = predict_mu(fit, part[MODEL_FEATURES[name]].to_numpy(dtype=float), part["ticker"].to_numpy())
            for method in RETRANSFORMATIONS:
                preds[f"{name}__{method}"] = retransform(mu, fit.residual_variance, fit.smear, method)
        fit = fit_baseline_residual(hist[["delta"]].to_numpy(dtype=float), y_train, base_train, config.ridge_alpha)
        for method in RETRANSFORMATIONS:
            preds[f"doppler_shift__{method}"] = adjust_baseline(fit, part[["delta"]].to_numpy(dtype=float),
                                                                base_test, method)
        legacy_cols = [f"{name}__{method}" for name in LEGACY for method in RETRANSFORMATIONS] + BENCHMARKS + ["garch"]
        shift_cols = [f"doppler_shift__{method}" for method in RETRANSFORMATIONS] + BENCHMARKS + ["garch"]
        for experiment, columns in (("7_frozen_retransform", legacy_cols), ("7_frozen_doppler", shift_cols)):
            scores, boots = score_block(part, {key: preds[key] for key in columns}, experiment)
            score_parts.append(scores)
            boot_parts.append(boots)
        held.append(pd.DataFrame({
            "event_id": part["event_id"].to_numpy(), "horizon_sessions": part["horizon_sessions"].to_numpy(),
            "forecast_variance": preds["event_state_doppler__exp"], "model": "event_state_doppler",
        }))
    if HOLDOUT_PATH.exists():
        holdout = pd.read_csv(HOLDOUT_PATH)
        held_frame = pd.concat(held, ignore_index=True)
        check_stored_forecast(held_frame, held_frame["forecast_variance"].to_numpy(),
                              holdout, "event_state_doppler", "frozen event_state_doppler exp")
    return pd.concat(score_parts, ignore_index=True), pd.concat(boot_parts, ignore_index=True), info


def factor_summary(panel: pd.DataFrame) -> dict:
    events = panel.drop_duplicates("event_id")
    return {
        "n_events": int(len(events)),
        "mean_delta": float(events["delta"].mean()),
        "median_delta": float(events["delta"].median()),
        "mean_abs_delta": float(events["delta"].abs().mean()),
        "mean_distance": float(events["distance"].mean()),
        "fraction_scale_at_endpoint": float(((events["scale"] <= 0.5 + 1e-12) | (events["scale"] >= 2 - 1e-12)).mean()),
        "n_no_prior_event": int((events["clean_reason"] == "no_prior_event").sum()),
        "n_insufficient_history": int((events["clean_reason"] == "insufficient_history").sum()),
        "n_clean_ok": int(events["clean_ok"].sum()),
        "n_prior_shock_in_window": int(events["prior_shock_in_window"].sum()),
        "n_clean_and_shock_in_window": int((events["clean_ok"] & events["prior_shock_in_window"]).sum()),
        "prior_flag_disagreements": int(panel.attrs.get("prior_flag_disagreements", 0)),
        "n_events_asof_on_or_after_2025": int(events.loc[events["asof_date"] >= TEST_END, "event_id"].nunique()),
    }


def main() -> None:
    started = time.perf_counter()
    config = Config.from_dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    if not PANEL_PATH.exists():
        raise RuntimeError(f"missing cached panel {PANEL_PATH}; build outputs/earnings before this script")
    panel = pd.read_csv(PANEL_PATH, parse_dates=["announcement_date", "asof_date", "window_end_date"])
    factors, factor_meta = load_factors(panel, config)
    panel = attach_factors(panel, factors)
    panel["event_adjusted_garch"] = panel["garch"].to_numpy(dtype=float) * panel["event_garch_ratio"].to_numpy(dtype=float)
    stored = pd.read_csv(WALK_PATH)
    scores, boots, diagnostics = run_expanding(panel, config, stored)
    choice = choose_method(scores)
    print(f"chosen retransformation: {choice}", flush=True)
    frozen_scores, frozen_boots, frozen_info = run_frozen(panel, config)
    scores = pd.concat([scores, frozen_scores], ignore_index=True)
    boots = pd.concat([boots, frozen_boots], ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    boots.to_csv(OUTPUT / "bootstrap.csv", index=False)
    summary = {
        "definition": DEFINITION,
        "why_old_features_are_not_a_doppler_shift": (
            "The nine spectral features are a divergence, a centroid ratio, energies, a high-frequency share, "
            "and one-session changes of those. They do not estimate a single frequency-scale factor."
        ),
        "partial_pool": {
            "minimum_company_events": PARTIAL_POOL_MIN_EVENTS,
            "prior_strength": PARTIAL_POOL_PRIOR,
            "weight": "w = 0 if n_c < 8 else n_c / (n_c + 8)",
            "what_is_shrunk": "the Doppler slope b only; intercept, standardization, and retransformation stay pooled",
            "company_fit": "ridge alpha on that ticker, using the pooled mean and sd of delta so the slope shares units",
            "no_ticker_dummies": True,
        },
        "retransformation": choice,
        "diagnostics": diagnostics,
        "frozen": frozen_info,
        "factors": factor_summary(panel),
        "factor_cache": factor_meta,
        "not_tested": {
            "implied_volatility": "blocked: the repo has no implied-volatility file and none was downloaded or invented",
            "earnings_after_price_file": "cannot be scored; prices end inside the cached file and the frozen test stops at as-of dates before 2025-01-01",
        },
        "bootstrap": "each pair, 1000 week-cluster resamples, seed 17, independent across pairs",
        "alpha_grid": [1, 10, 100],
        "elapsed_seconds": time.perf_counter() - started,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {key: summary[key] for key in ("definition", "why_old_features_are_not_a_doppler_shift",
                                              "partial_pool", "retransformation", "frozen", "factors",
                                              "not_tested", "bootstrap", "alpha_grid", "diagnostics")}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    show = scores[scores["horizon_sessions"].isin([2, 5])][
        ["experiment", "horizon_sessions", "model", "n", "qlike", "bias", "forecast_over_realized"]]
    print(show.to_string(index=False), flush=True)
    print(f"wrote {OUTPUT} in {summary['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
