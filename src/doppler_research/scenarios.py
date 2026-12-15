"""Price ranges with explicit drift, calibrated on earlier out-of-sample errors."""
from __future__ import annotations

import numpy as np
import pandas as pd

INTERVAL_COLUMNS = ["event_id", "ticker", "asof_date", "horizon_sessions", "model",
                    "drift_log_return_assumption", "calibration_events",
                    "lower_95_price", "upper_95_price", "method"]


def calibrated_price_intervals(forecasts: pd.DataFrame, drift_per_session: float,
                               min_prior: int = 40) -> pd.DataFrame:
    """Empirical 95% range for the close ``h`` sessions after the as-of close.

    Drift is an externally supplied log return per session (scaled by ``h``); no
    model predicts direction. For each model and horizon, the standardized
    returns ``(R - drift*h) / sqrt(forecast)`` of events whose window closed
    before the current as-of date set the quantiles, pooled across companies.
    """
    if not np.isfinite(drift_per_session):
        raise ValueError("finite explicit drift assumption required")
    if min_prior < 1:
        raise ValueError("invalid calibration count")
    records = []
    for (model, h), group in forecasts.groupby(["model", "horizon_sessions"]):
        group = group.sort_values(["asof_date", "event_id"])
        end = group["window_end_date"].to_numpy()
        ret = group["realized_return"].to_numpy(dtype=float)
        var = group["forecast_variance"].to_numpy(dtype=float)
        observed = np.isfinite(ret)
        drift = drift_per_session * h
        z_all = (ret - drift) / np.sqrt(var)
        for row in group.itertuples(index=False):
            prior = observed & (end < np.datetime64(row.asof_date))
            if prior.sum() < min_prior:
                continue
            qlo, qhi = np.quantile(z_all[prior], [0.025, 0.975])
            sd = np.sqrt(row.forecast_variance)
            records.append({"event_id": row.event_id, "ticker": row.ticker, "asof_date": row.asof_date,
                            "horizon_sessions": h, "model": model,
                            "drift_log_return_assumption": drift_per_session,
                            "calibration_events": int(prior.sum()),
                            "lower_95_price": row.asof_close * np.exp(drift + qlo * sd),
                            "upper_95_price": row.asof_close * np.exp(drift + qhi * sd),
                            "method": "prior_OOS_standardized_return_empirical_quantiles"})
    return pd.DataFrame(records, columns=INTERVAL_COLUMNS)
