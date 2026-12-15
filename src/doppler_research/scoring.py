"""Per-horizon common-sample losses and paired cluster-bootstrap diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import FLOOR

CLUSTER_UNITS = {"calendar_week", "calendar_quarter", "ticker"}
PAIRS = [("doppler_only", "garch"), ("doppler_state", "state_only"),
         ("event_state_doppler", "event_state"),
         ("event_state_doppler", "historical_event_mean"),
         ("event_state_doppler_calibrated", "event_state_doppler")]


def cluster_labels(frame: pd.DataFrame, unit: str) -> pd.Series:
    if unit == "calendar_week":
        return frame["asof_date"].dt.to_period("W").astype(str)
    if unit == "calendar_quarter":
        return frame["asof_date"].dt.to_period("Q").astype(str)
    if unit == "ticker":
        return frame["ticker"].astype(str)
    raise ValueError(f"bootstrap cluster must be one of {sorted(CLUSTER_UNITS)}")


def add_losses(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    p = np.maximum(f["forecast_variance"].to_numpy(dtype=float), FLOOR)
    y = f["observed_variance"].to_numpy(dtype=float)
    f["qlike_loss"] = np.log(p) + y / p
    f["absolute_error"] = np.abs(y - p)
    f["squared_error"] = (y - p) ** 2
    return f


def score_forecasts(forecasts: pd.DataFrame, replicates: int = 1000, seed: int = 17,
                    cluster: str = "calendar_week") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within each horizon, every model is scored on the same events."""
    f = forecasts.copy()
    if f.duplicated(["event_id", "horizon_sessions", "model"]).any():
        raise ValueError("duplicate event/horizon/model forecast")
    n_models = f["model"].nunique()
    f = f[f.groupby(["event_id", "horizon_sessions"])["model"].transform("nunique") == n_models]
    if f.empty:
        raise ValueError("no common-model forecast sample")
    f = add_losses(f)
    f["cluster"] = cluster_labels(f, cluster)
    summary = []
    stacked = pd.concat([f.assign(panel="pooled"), f.assign(panel=f["ticker"])], ignore_index=True)
    for (h, panel, model), part in stacked.groupby(["horizon_sessions", "panel", "model"]):
        summary.append({"horizon_sessions": h, "panel": panel, "target": part["target"].iloc[0],
                        "model": model, "n": len(part), "qlike": part["qlike_loss"].mean(),
                        "mae": part["absolute_error"].mean(),
                        "rmse": float(np.sqrt(part["squared_error"].mean())),
                        "bias": float((part["forecast_variance"] - part["observed_variance"]).mean())})
    scores = pd.DataFrame(summary).sort_values(["horizon_sessions", "panel", "qlike"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    diagnostics = []
    for h, fh in f.groupby("horizon_sessions"):
        wide = fh.pivot(index="event_id", columns="model", values="qlike_loss")
        meta = fh.drop_duplicates("event_id").set_index("event_id")
        for a, b in PAIRS:
            if a not in wide or b not in wide:
                continue
            paired = meta[["ticker", "cluster"]].join((wide[a] - wide[b]).rename("delta"))
            for panel_name, part in [("pooled", paired), *[(t, g) for t, g in paired.groupby("ticker")]]:
                clusters = part["cluster"].unique()
                if len(clusters) < 2:
                    lo = hi = np.nan
                else:
                    grouped = [part.loc[part["cluster"] == c, "delta"].to_numpy() for c in clusters]
                    draws = np.empty(replicates)
                    for i in range(replicates):
                        ix = rng.integers(0, len(grouped), size=len(grouped))
                        draws[i] = np.concatenate([grouped[k] for k in ix]).mean()
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                diagnostics.append({"horizon_sessions": h, "panel": panel_name, "model_a": a, "model_b": b,
                                    "n_events": len(part), "n_clusters": len(clusters),
                                    "mean_qlike_delta_a_minus_b": float(part["delta"].mean()),
                                    "bootstrap_ci_low": lo, "bootstrap_ci_high": hi,
                                    "fraction_a_better": float((part["delta"] < 0).mean()),
                                    "bootstrap_unit": cluster, "replicates": replicates})
    return f, scores, pd.DataFrame(diagnostics)
