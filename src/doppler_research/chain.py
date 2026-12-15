"""Per-company event chains: state before each event, forecasts, and what happened.

A chain is the walk-forward read one ticker at a time. Each later event's
features already contain the earlier events' reactions, and an earlier event
joins the training pool once its target window has closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import ALL_MODELS, FLOOR
from .spectral import FEATURES as DOPPLER

KEY = ["event_id", "horizon_sessions"]
BEFORE = ["event_id", "ticker", "industry", "event_type", "session", "confidence", "announcement_date",
          "horizon_sessions", "asof_date", "asof_close", "sessions_since_prior_event",
          "prior_event_in_spectral_window", "rv20", "volume_z", *DOPPLER, "garch_omega_pct2", "garch_alpha",
          "garch_beta", "garch", "comparable_level", "comparable_level_keys", "comparable_events"]
AFTER = ["window_end_date", "end_close", "realized_variance", "realized_return"]


def company_chains(panel: pd.DataFrame, skipped: pd.DataFrame, forecasts: pd.DataFrame,
                   intervals: pd.DataFrame, range_model: str) -> pd.DataFrame:
    chains = panel[BEFORE + AFTER].copy()
    if not forecasts.empty:
        f = forecasts.copy()
        p = np.maximum(f["forecast_variance"].to_numpy(dtype=float), FLOOR)
        f["qlike"] = np.log(p) + f["observed_variance"].to_numpy(dtype=float) / p
        wide = f.pivot_table(index=KEY, columns="model", values=["forecast_variance", "qlike"], aggfunc="first")
        wide.columns = [f"{'forecast' if kind == 'forecast_variance' else 'qlike'}_{model}"
                        for kind, model in wide.columns]
        ordered = [f"{kind}_{m}" for kind in ("forecast", "qlike") for m in ALL_MODELS if f"{kind}_{m}" in wide]
        chains = chains.merge(wide[ordered].reset_index(), on=KEY, how="left")
        train = f.drop_duplicates(KEY)[KEY + ["train_events"]]
        chains = chains.merge(train, on=KEY, how="left")
    else:
        chains["train_events"] = np.nan
    rng = intervals[intervals["model"] == range_model][KEY + ["calibration_events", "lower_95_price",
                                                               "upper_95_price"]]
    chains = chains.merge(rng, on=KEY, how="left")
    chains.insert(chains.columns.get_loc("calibration_events"), "range_model", range_model)
    has_range = chains["lower_95_price"].notna()
    inside = (chains["end_close"] >= chains["lower_95_price"]) & (chains["end_close"] <= chains["upper_95_price"])
    chains["close_inside_range"] = inside.where(has_range)
    forecast_col = f"forecast_{range_model}"
    has_forecast = chains[forecast_col].notna() if forecast_col in chains else pd.Series(False, index=chains.index)
    chains["status"] = np.select(
        [has_forecast & has_range, has_forecast, chains["comparable_level"] < 0],
        ["forecast", "forecast_no_range_yet", "no_comparable_history"], "insufficient_training_events")
    if not skipped.empty:
        excluded = skipped.assign(status="excluded:" + skipped["reason"]).drop(columns="reason")
        chains = pd.concat([chains, excluded], ignore_index=True)
    chains = chains.sort_values(["ticker", "announcement_date", "event_id", "horizon_sessions"],
                                na_position="first").reset_index(drop=True)
    order = chains.drop_duplicates("event_id")[["ticker", "event_id"]]
    order["chain_position"] = order.groupby("ticker").cumcount() + 1
    chains = chains.merge(order, on=["ticker", "event_id"], how="left")
    first = ["ticker", "chain_position", "event_id", "announcement_date", "event_type", "session",
             "horizon_sessions", "status"]
    return chains[first + [c for c in chains.columns if c not in first]]


def _num(value: object, fmt: str) -> str:
    return "n/a" if value is None or pd.isna(value) else format(value, fmt)


def format_chain(chains: pd.DataFrame, ticker: str, horizon: int | None = None,
                 model: str | None = None) -> str:
    rows = chains[chains["ticker"] == ticker]
    if rows.empty:
        raise ValueError(f"ticker {ticker} not in chains")
    if horizon is not None:
        rows = rows[rows["horizon_sessions"].isna() | (rows["horizon_sessions"] == horizon)]
    range_model = rows["range_model"].dropna().iloc[0] if rows["range_model"].notna().any() else None
    model = model or range_model or "event_state_doppler"
    lines = [f"{ticker}: {rows['event_id'].nunique()} events; forecast model {model}, "
             f"price range from {range_model} (95%, drift as configured)"]
    for event_id, ev in rows.groupby("event_id", sort=False):
        head = ev.iloc[0]
        lines.append("")
        lines.append(f"#{int(head.chain_position)} {event_id}  {head.event_type}  "
                     f"{pd.Timestamp(head.announcement_date).date()} ({head.session})")
        if pd.isna(head.get("asof_date")):
            lines.append(f"  {head.status}")
            continue
        lines.append(f"  before: as-of {pd.Timestamp(head.asof_date).date()} close {_num(head.asof_close, '.2f')}"
                     f"  rv20 {_num(head.rv20, '.6f')}  js {_num(head.js, '.3f')}"
                     f"  centroid {_num(head.centroid_log_ratio, '+.3f')}"
                     f"  sessions since prior event {_num(head.sessions_since_prior_event, '.0f')}")
        for r in ev.to_dict("records"):
            if pd.isna(r["horizon_sessions"]):
                lines.append(f"  {r['status']}")
                continue
            h = int(r["horizon_sessions"])
            if str(r["status"]).startswith("excluded"):
                lines.append(f"  h={h}: {r['status']}")
                continue
            fc = r.get(f"forecast_{model}")
            lines.append(f"  h={h}: forecast var {_num(fc, '.6f')} (garch {_num(r.get('garch'), '.6f')})"
                         f"  range {_num(r['lower_95_price'], '.2f')}-{_num(r['upper_95_price'], '.2f')}"
                         f"  | realized var {_num(r['realized_variance'], '.6f')}"
                         f"  close {_num(r['end_close'], '.2f')}"
                         f"  inside {'n/a' if pd.isna(r['close_inside_range']) else bool(r['close_inside_range'])}"
                         f"  qlike {_num(r.get(f'qlike_{model}'), '.3f')}  [{r['status']}]")
    return "\n".join(lines)
