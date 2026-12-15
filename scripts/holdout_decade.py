"""Fit on 2005-2014 earnings and score 2015-2024 earnings.

Each event's spectral, GARCH and recent-volatility features still use only prices
through that event's own as-of close. The ridge coefficients, ticker effects and
comparable-event record are estimated from events whose target window closed
before 2015-01-01, then applied unchanged to every 2015-2024 event. Outcomes
from 2015 onward do not update the model. Price-range quantiles come from the
first decade's out-of-sample standardized returns only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from doppler_research.models import ALL_MODELS, FLOOR, MODEL_FEATURES, ridge_predict
from doppler_research.pipeline import (
    EMPTY_COMPARABLE,
    TARGET,
    Config,
    _comparable_mask,
    comparable_stats,
    training_rows,
)
from doppler_research.scoring import score_forecasts

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "outputs" / "earnings" / "event_features.csv"
WALK_PATH = ROOT / "outputs" / "earnings" / "all_forecasts.csv"
CONFIG_PATH = ROOT / "config.kaggle.json"
OUTPUT = ROOT / "outputs" / "earnings_decade_holdout"
SPLIT = pd.Timestamp("2015-01-01")
TEST_END = pd.Timestamp("2025-01-01")
DRIFT = 0.0


def ridge_predict_batch(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float,
                        train_tickers: np.ndarray, test_tickers: np.ndarray) -> np.ndarray:
    """Same ridge as ``ridge_predict``, applied to many test rows at once."""
    x = np.asarray(train_x, dtype=float)
    z = np.asarray(test_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    t = np.asarray(train_tickers, dtype=str)
    tt = np.asarray(test_tickers, dtype=str)
    categories = sorted(set(t))[1:]
    if categories:
        x = np.column_stack([x, *[(t == c).astype(float) for c in categories]])
        z = np.column_stack([z, *[(tt == c).astype(float) for c in categories]])
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    xs = (x - mean) / scale
    zs = (z - mean) / scale
    target = np.log(np.maximum(y, FLOOR))
    intercept = float(target.mean())
    coef = np.linalg.solve(xs.T @ xs + alpha * np.eye(x.shape[1]), xs.T @ (target - intercept))
    return np.exp(np.clip(intercept + zs @ coef, -23, 2))


def frozen_comparables(history: pd.DataFrame, test: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Comparable earnings drawn only from ``history`` for every test row."""
    rows = []
    for horizon, hist in history.groupby("horizon_sessions", sort=False):
        hist = hist.reset_index(drop=True)
        y = hist[TARGET].to_numpy(dtype=float)
        garch = hist["garch"].to_numpy(dtype=float)
        end = hist["window_end_date"].to_numpy()
        base = {k: hist[k].astype(str).to_numpy() for k in ("ticker", "industry", "event_type")}
        part = test[test["horizon_sessions"] == horizon]
        for row in part.itertuples(index=False):
            n = len(hist)
            prior = np.zeros(n + 1, dtype=bool)
            prior[:n] = end < np.datetime64(row.asof_date)
            arrays = {k: np.concatenate([v, np.asarray([getattr(row, k)], dtype=str)]) for k, v in base.items()}
            arrays["_min"] = config.min_comparable_events
            level, keys, mask = _comparable_mask(arrays, prior, n)
            stats = comparable_stats(y[mask[:-1]], garch[mask[:-1]]) if level >= 0 else dict(EMPTY_COMPARABLE)
            if level >= 0 and end[mask[:-1]].max() >= SPLIT:
                raise RuntimeError("comparable history crossed the decade split")
            rows.append({"event_id": row.event_id, "horizon_sessions": horizon,
                         "comparable_level": level, "comparable_level_keys": keys or "none", **stats})
    return pd.DataFrame(rows)


def forecast_holdout(history: pd.DataFrame, test: pd.DataFrame, config: Config) -> pd.DataFrame:
    records = []
    for horizon, part in test.groupby("horizon_sessions", sort=False):
        train = training_rows(history, int(horizon), SPLIT)
        if len(train) < config.min_train_events:
            raise RuntimeError(f"h={horizon}: only {len(train)} first-decade training events")
        part = part.reset_index(drop=True)
        baselines = {
            "garch": part["garch"].to_numpy(dtype=float),
            "historical_event_mean": part["historical_event_mean"].to_numpy(dtype=float),
            "historical_event_median": part["historical_event_median"].to_numpy(dtype=float),
            "event_adjusted_garch": part["garch"].to_numpy(dtype=float) * part["event_garch_ratio"].to_numpy(dtype=float),
        }
        ridge = {}
        for model, columns in MODEL_FEATURES.items():
            batch = ridge_predict_batch(train[columns].to_numpy(dtype=float), train[TARGET].to_numpy(dtype=float),
                                        part[columns].to_numpy(dtype=float), config.ridge_alpha,
                                        train["ticker"].to_numpy(), part["ticker"].to_numpy())
            check = ridge_predict(train[columns].to_numpy(dtype=float), train[TARGET].to_numpy(dtype=float),
                                  part.loc[0, columns].to_numpy(dtype=float), config.ridge_alpha,
                                  train["ticker"].to_numpy(), str(part.loc[0, "ticker"]))
            if abs(check - batch[0]) > 1e-8:
                raise RuntimeError(f"{model} batch ridge disagrees with ridge_predict")
            ridge[model] = batch
        for i, row in part.iterrows():
            base = {k: row[k] for k in ("event_id", "ticker", "industry", "event_type", "session",
                                        "horizon_sessions", "announcement_date", "asof_date", "window_end_date",
                                        "asof_close", "end_close", "realized_return", "comparable_level",
                                        "comparable_level_keys", "comparable_events")}
            base.update({"target": TARGET, "observed_variance": row[TARGET], "train_events": len(train)})
            values = {**baselines, **ridge}
            for model in ALL_MODELS:
                records.append({**base, "model": model,
                                "forecast_variance": max(float(values[model][i]), FLOOR)})
    return pd.DataFrame(records)


def frozen_price_ranges(first_decade_oos: pd.DataFrame, holdout: pd.DataFrame, min_prior: int) -> pd.DataFrame:
    """One 95% quantile pair per model and horizon, from the first decade only."""
    records = []
    for (model, horizon), group in first_decade_oos.groupby(["model", "horizon_sessions"]):
        z = group["realized_return"].to_numpy(dtype=float) / np.sqrt(group["forecast_variance"].to_numpy(dtype=float))
        z = z[np.isfinite(z)]
        if len(z) < min_prior:
            continue
        qlo, qhi = np.quantile(z, [0.025, 0.975])
        part = holdout[(holdout["model"] == model) & (holdout["horizon_sessions"] == horizon)]
        sd = np.sqrt(part["forecast_variance"].to_numpy(dtype=float))
        lower = part["asof_close"].to_numpy(dtype=float) * np.exp(qlo * sd)
        upper = part["asof_close"].to_numpy(dtype=float) * np.exp(qhi * sd)
        end = part["end_close"].to_numpy(dtype=float)
        for i, row in enumerate(part.itertuples(index=False)):
            records.append({"event_id": row.event_id, "ticker": row.ticker, "asof_date": row.asof_date,
                            "asof_close": float(row.asof_close),
                            "horizon_sessions": horizon, "model": model,
                            "drift_log_return_assumption": DRIFT, "calibration_events": int(len(z)),
                            "quantile_low": float(qlo), "quantile_high": float(qhi),
                            "lower_95_price": float(lower[i]), "upper_95_price": float(upper[i]),
                            "end_close": float(end[i]), "close_inside_range": bool(lower[i] <= end[i] <= upper[i]),
                            "method": "first_decade_oos_standardized_return_quantiles"})
    return pd.DataFrame(records)


def main() -> None:
    config = Config.from_dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    panel = pd.read_csv(PANEL_PATH, parse_dates=["announcement_date", "asof_date", "window_end_date"])
    history = panel[panel["window_end_date"] < SPLIT].copy()
    test = panel[(panel["asof_date"] >= SPLIT) & (panel["asof_date"] < TEST_END)].copy()
    if history.empty or test.empty:
        raise RuntimeError("decade split produced an empty train or test set")
    comps = frozen_comparables(history, test, config)
    test = test.drop(columns=[c for c in comps.columns if c in test.columns and c not in ("event_id", "horizon_sessions")])
    test = test.merge(comps, on=["event_id", "horizon_sessions"], how="left")
    ready = test[test["comparable_level"] >= 0].copy()
    holdout = forecast_holdout(history, ready, config)

    oos = pd.read_csv(WALK_PATH, parse_dates=["asof_date", "window_end_date"])
    train_ids = set(zip(history["event_id"], history["horizon_sessions"]))
    oos_key = list(zip(oos["event_id"], oos["horizon_sessions"]))
    oos = oos.loc[[key in train_ids for key in oos_key]].copy()
    if oos["window_end_date"].ge(SPLIT).any():
        raise RuntimeError("first-decade residual used a window that closed after the split")
    ranges = frozen_price_ranges(oos, holdout, config.min_interval_events)
    _, scores, comparisons = score_forecasts(holdout, config.bootstrap_replicates, config.seed, config.bootstrap_cluster)

    test_ids = set(zip(ready["event_id"], ready["horizon_sessions"]))
    walk = pd.read_csv(WALK_PATH, parse_dates=["asof_date", "window_end_date", "announcement_date"])
    walk_key = list(zip(walk["event_id"], walk["horizon_sessions"]))
    walk = walk.loc[[key in test_ids for key in walk_key]].copy()
    _, walk_scores, _ = score_forecasts(walk, config.bootstrap_replicates, config.seed, config.bootstrap_cluster)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(OUTPUT / "holdout_forecasts.csv", index=False)
    scores.to_csv(OUTPUT / "holdout_scores.csv", index=False)
    comparisons.to_csv(OUTPUT / "holdout_bootstrap.csv", index=False)
    ranges.to_csv(OUTPUT / "holdout_price_ranges.csv", index=False)
    pooled = scores[scores["panel"].eq("pooled")].sort_values(["horizon_sessions", "qlike"])
    walk_pooled = walk_scores[walk_scores["panel"].eq("pooled")][["horizon_sessions", "model", "n", "qlike"]]
    walk_pooled = walk_pooled.rename(columns={"qlike": "walk_forward_qlike", "n": "walk_forward_n"})
    side = pooled.merge(walk_pooled, on=["horizon_sessions", "model"], how="left")
    side.to_csv(OUTPUT / "holdout_vs_walk_forward.csv", index=False)
    ranges = ranges.copy()
    ranges["width_over_asof"] = (ranges["upper_95_price"] - ranges["lower_95_price"]) / ranges["asof_close"]
    coverage = (ranges.groupby(["horizon_sessions", "model"], as_index=False)
                .agg(n=("close_inside_range", "size"),
                     inside_rate=("close_inside_range", "mean"),
                     median_width_over_asof=("width_over_asof", "median")))
    coverage.to_csv(OUTPUT / "holdout_range_coverage.csv", index=False)
    manifest = {
        "test": "frozen first decade predicts the next decade",
        "train_window_end_before": str(SPLIT.date()),
        "test_asof_from": str(SPLIT.date()),
        "test_asof_before": str(TEST_END.date()),
        "train_event_horizons": int(len(history)),
        "train_events": int(history["event_id"].nunique()),
        "test_event_horizons_with_first_decade_comparables": int(len(ready)),
        "test_events": int(ready["event_id"].nunique()),
        "test_event_horizons_without_first_decade_comparables": int((test["comparable_level"] < 0).sum()),
        "events_after_2024_not_in_this_test": int(panel.loc[panel["asof_date"] >= TEST_END, "event_id"].nunique()),
        "comparable_levels": ready["comparable_level_keys"].value_counts().to_dict(),
        "feature_rule": "spectral, GARCH and rv20 at a 2015-2024 event use prices through that event's as-of close",
        "parameter_rule": "ridge coefficients, ticker effects and comparable earnings outcomes stay at their end-2014 values",
        "price_range_rule": "95% quantiles of standardized log returns are estimated on first-decade out-of-sample forecasts and held fixed",
        "drift_log_return_assumption": DRIFT,
        "config": config.to_dict(),
    }
    (OUTPUT / "holdout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(side[side["panel"].eq("pooled")][["horizon_sessions", "model", "n", "qlike", "walk_forward_qlike"]].to_string(index=False))
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
