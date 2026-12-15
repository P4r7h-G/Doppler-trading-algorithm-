"""Event alignment, causal feature assembly and expanding out-of-sample run.

The panel has one row per event and horizon. Features are frozen at the as-of
close; the target is the realized variance (sum of squared daily log returns)
over the next ``h`` sessions. A row can train or inform a later forecast only
after its whole target window has closed before that forecast's as-of date.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .garch import fit_garch
from .models import ALL_MODELS, FLOOR, MODEL_FEATURES, ridge_predict
from .schema import validate_events, validate_prices, validate_tickers
from .scoring import CLUSTER_UNITS
from .spectral import features

SPECTRAL_RETURNS = 82
SPECTRAL_WINDOW = 80
FALLBACK_LEVELS: tuple[tuple[str, ...], ...] = (("ticker", "event_type"), ("industry", "event_type"), ("event_type",))
# With unknown timing the reaction may land on the event day or the next one.
MIN_HORIZON = {"after_close": 1, "before_open": 1, "during_session": 1, "unknown": 2}
TARGET = "realized_variance"


@dataclass(frozen=True)
class Config:
    min_train_events: int = 12
    min_garch_returns: int = 120
    garch_window_returns: int = 1000
    min_comparable_events: int = 2
    ridge_alpha: float = 10.0
    horizons_sessions: tuple[int, ...] = (2, 5)
    allow_reported_events: bool = False
    range_model: str = "event_state_doppler"
    min_interval_events: int = 40
    bootstrap_replicates: int = 1000
    bootstrap_cluster: str = "calendar_week"
    seed: int = 17

    def __post_init__(self) -> None:
        horizons = tuple(int(h) for h in self.horizons_sessions)
        object.__setattr__(self, "horizons_sessions", horizons)
        if not horizons or min(horizons) < 1 or len(set(horizons)) != len(horizons):
            raise ValueError("horizons_sessions must be distinct positive session counts")
        if self.min_train_events < 2 or self.min_garch_returns < 30 or self.min_comparable_events < 1:
            raise ValueError("minimum history settings too small")
        if self.garch_window_returns < self.min_garch_returns:
            raise ValueError("garch_window_returns must be at least min_garch_returns")
        if self.ridge_alpha <= 0 or self.bootstrap_replicates < 100:
            raise ValueError("invalid ridge/bootstrap settings")
        if self.bootstrap_cluster not in CLUSTER_UNITS:
            raise ValueError(f"bootstrap_cluster must be one of {sorted(CLUSTER_UNITS)}")
        if self.range_model not in ALL_MODELS:
            raise ValueError(f"range_model must be one of {ALL_MODELS}")
        if self.min_interval_events < 1:
            raise ValueError("min_interval_events must be positive")

    @property
    def eligible_confidence(self) -> set[str]:
        return {"verified", "reported"} if self.allow_reported_events else {"verified"}

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown config keys {unknown}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})

    def to_dict(self) -> dict:
        return asdict(self)


def asof_index(dates: np.ndarray, announcement: pd.Timestamp, session: str) -> tuple[int | None, str]:
    """Index of the last close known before the news.

    after_close: the announcement day's close (must be a trading day).
    before_open, during_session, unknown: the last close strictly before the announcement date.
    """
    day = np.datetime64(announcement)
    if session == "after_close":
        i = int(np.searchsorted(dates, day, side="left"))
        if i < len(dates) and dates[i] == day:
            return i, ""
        return None, "after_close_announcement_not_trading_date"
    i = int(np.searchsorted(dates, day, side="left")) - 1
    if i < 0:
        return None, "no_pre_event_close"
    return i, ""


def origin_state(close: np.ndarray, volume: np.ndarray, asof_i: int, config: Config) -> dict:
    """Spectral, state and GARCH inputs from closes up to and including ``asof_i``."""
    history = np.diff(np.log(close[:asof_i + 1]))
    if len(history) < max(SPECTRAL_RETURNS, config.min_garch_returns):
        raise ValueError("insufficient_causal_price_history")
    spec = features(history)
    fit = fit_garch(history[-config.garch_window_returns:], config.min_garch_returns)
    vol_hist = np.log1p(volume[max(0, asof_i - 59):asof_i + 1])
    return {"spec": spec, "garch_fit": fit,
            "rv20": float(np.mean(history[-20:] ** 2)),
            "volume_z": float((vol_hist[-1] - vol_hist.mean()) / max(vol_hist.std(), 1e-12))}


def _state_columns(state: dict) -> dict:
    gf = state["garch_fit"]
    return {**state["spec"], "rv20": state["rv20"], "volume_z": state["volume_z"],
            "garch_one_step": gf.forecast_variance, "garch_omega_pct2": gf.omega,
            "garch_alpha": gf.alpha, "garch_beta": gf.beta, "garch_mu": gf.mu,
            "garch_nll": gf.negative_log_likelihood, "garch_observations": gf.observations}


def industries(tickers: pd.DataFrame | None) -> dict[str, str]:
    if tickers is None:
        return {}
    t = validate_tickers(tickers)
    return dict(zip(t["ticker"], t["industry"]))


def build_event_panel(prices: pd.DataFrame, events: pd.DataFrame, config: Config,
                      tickers: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    p, e = validate_prices(prices), validate_events(events)
    industry = industries(tickers)
    groups = {ticker: part.reset_index(drop=True) for ticker, part in p.groupby("ticker", sort=False)}
    event_dates = {t: np.sort(part["announcement_date"].to_numpy()) for t, part in e.groupby("ticker")}
    rows, skipped, cache = [], [], {}
    for ev in e.to_dict("records"):
        eid, ticker, date, session = ev["event_id"], ev["ticker"], ev["announcement_date"], ev["session"]

        def skip(reason: str, horizon: int | None = None) -> None:
            skipped.append({"event_id": eid, "ticker": ticker, "announcement_date": date,
                            "event_type": ev["event_type"], "session": session,
                            "horizon_sessions": horizon, "reason": reason})
        if ticker not in groups:
            skip("ticker_missing_prices"); continue
        if ev["confidence"] not in config.eligible_confidence:
            skip(f"confidence_{ev['confidence']}_not_eligible"); continue
        g = groups[ticker]
        dates = g["date"].to_numpy()
        asof_i, reason = asof_index(dates, date, session)
        if asof_i is None:
            skip(reason); continue
        if (ticker, asof_i) not in cache:
            try:
                cache[ticker, asof_i] = origin_state(g["close"].to_numpy(dtype=float),
                                                     g["volume"].to_numpy(dtype=float), asof_i, config)
            except ValueError as exc:
                cache[ticker, asof_i] = str(exc)
        state = cache[ticker, asof_i]
        if isinstance(state, str):
            skip(state); continue
        earlier = event_dates[ticker][event_dates[ticker] < np.datetime64(date)]
        since = (max(0, asof_i - int(np.searchsorted(dates, earlier[-1], side="left")))
                 if len(earlier) else np.nan)
        close = g["close"].to_numpy(dtype=float)
        r = np.diff(np.log(close))
        base = {**ev, "industry": industry.get(ticker, "unknown"), **_state_columns(state),
                "asof_date": g.loc[asof_i, "date"], "asof_close": float(close[asof_i]),
                "sessions_since_prior_event": since,
                "prior_event_in_spectral_window": bool(since < SPECTRAL_WINDOW) if len(earlier) else False}
        for h in config.horizons_sessions:
            if h < MIN_HORIZON[session]:
                skip("horizon_shorter_than_timing_uncertainty", h); continue
            end_i = asof_i + h
            if end_i >= len(g):
                skip("horizon_window_beyond_price_data", h); continue
            window = r[asof_i:end_i]
            rows.append({**base, "horizon_sessions": h, "window_end_date": g.loc[end_i, "date"],
                         "end_close": float(close[end_i]),
                         TARGET: float(np.sum(window ** 2)),
                         "realized_return": float(np.log(close[end_i] / close[asof_i])),
                         "garch": state["garch_fit"].horizon_variance(h)})
    skipped = pd.DataFrame(skipped, columns=["event_id", "ticker", "announcement_date", "event_type",
                                             "session", "horizon_sessions", "reason"])
    if not rows:
        raise ValueError("no usable events; inspect skipped reasons and input provenance")
    panel = (pd.DataFrame(rows).sort_values(["asof_date", "ticker", "event_id", "horizon_sessions"])
             .reset_index(drop=True))
    return attach_comparables(panel, config), skipped


def _comparable_mask(arrays: dict, prior: np.ndarray, row: int) -> tuple[int, str, np.ndarray]:
    """First fallback level with enough strictly earlier, fully observed events."""
    for level, keys in enumerate(FALLBACK_LEVELS):
        if "industry" in keys and arrays["industry"][row] == "unknown":
            continue
        mask = prior.copy()
        for k in keys:
            mask &= arrays[k] == arrays[k][row]
        if mask.sum() >= arrays["_min"]:
            return level, "+".join(keys), mask
    return -1, "", np.zeros_like(prior)


def comparable_stats(y: np.ndarray, garch: np.ndarray) -> dict:
    mean = float(y.mean())
    ratio = float(np.mean(y / np.maximum(garch, FLOOR)))
    return {"comparable_events": len(y), "historical_event_mean": mean,
            "historical_event_median": float(np.median(y)), "event_garch_ratio": ratio,
            "log_prior_event_mean": float(np.log(max(mean, FLOOR))),
            "log_event_garch_ratio": float(np.log(max(ratio, FLOOR)))}


EMPTY_COMPARABLE = {"comparable_events": 0, "historical_event_mean": np.nan, "historical_event_median": np.nan,
                    "event_garch_ratio": np.nan, "log_prior_event_mean": np.nan, "log_event_garch_ratio": np.nan}


def attach_comparables(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Comparable-event baselines: same ticker and type, then industry and type, then type."""
    arrays = {k: panel[k].astype(str).to_numpy() for k in ("ticker", "industry", "event_type")}
    arrays["_min"] = config.min_comparable_events
    horizon = panel["horizon_sessions"].to_numpy()
    end = panel["window_end_date"].to_numpy()
    asof = panel["asof_date"].to_numpy()
    y = panel[TARGET].to_numpy(dtype=float)
    garch = panel["garch"].to_numpy(dtype=float)
    out = []
    for i in range(len(panel)):
        prior = (horizon == horizon[i]) & (end < asof[i])
        level, keys, mask = _comparable_mask(arrays, prior, i)
        stats = comparable_stats(y[mask], garch[mask]) if level >= 0 else EMPTY_COMPARABLE
        out.append({"comparable_level": level, "comparable_level_keys": keys or "none", **stats})
    return pd.concat([panel, pd.DataFrame(out, index=panel.index)], axis=1)


def _forecasts(row: dict, train: pd.DataFrame, config: Config) -> dict:
    forecasts = {"garch": row["garch"],
                 "historical_event_mean": row["historical_event_mean"],
                 "historical_event_median": row["historical_event_median"],
                 "event_adjusted_garch": row["garch"] * row["event_garch_ratio"]}
    for model, columns in MODEL_FEATURES.items():
        forecasts[model] = ridge_predict(train[columns].to_numpy(dtype=float),
                                         train[TARGET].to_numpy(dtype=float),
                                         np.asarray([row[c] for c in columns], dtype=float),
                                         config.ridge_alpha, train["ticker"].to_numpy(), row["ticker"])
    return forecasts


def training_rows(panel: pd.DataFrame, horizon: int, asof_date: pd.Timestamp) -> pd.DataFrame:
    return panel[(panel["horizon_sessions"] == horizon) & (panel["window_end_date"] < asof_date) &
                 (panel["comparable_level"] >= 0)]


def walk_forward(panel: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Each event x horizon is predicted using strictly earlier, fully observed events."""
    records = []
    for row in panel.to_dict("records"):
        if row["comparable_level"] < 0:
            continue
        train = training_rows(panel, row["horizon_sessions"], row["asof_date"])
        if len(train) < config.min_train_events:
            continue
        base = {k: row[k] for k in ("event_id", "ticker", "industry", "event_type", "session",
                                    "horizon_sessions", "announcement_date", "asof_date", "window_end_date",
                                    "asof_close", "end_close", "realized_return", "comparable_level",
                                    "comparable_events")}
        base.update({"target": TARGET, "observed_variance": row[TARGET], "train_events": len(train)})
        for model, forecast in _forecasts(row, train, config).items():
            records.append({**base, "model": model, "forecast_variance": max(float(forecast), FLOOR)})
    if not records:
        raise ValueError("no out-of-sample forecasts; reduce minimum history only with a documented reason or add earlier events")
    return pd.DataFrame(records)


def forecast_latest(prices: pd.DataFrame, events: pd.DataFrame, event_id: str, config: Config,
                    drift: float | None = None,
                    tickers: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast an event whose as-of close is the latest close for its ticker.

    No price after the as-of close exists, so nothing realized can leak. Price
    ranges are calibrated from at least ``min_interval_events`` earlier
    out-of-sample events, not from in-sample residuals.
    """
    from .scenarios import calibrated_price_intervals

    p, e = validate_prices(prices), validate_events(events)
    candidate = e[e["event_id"] == event_id]
    if len(candidate) != 1:
        raise ValueError("event_id must identify exactly one event")
    ev = candidate.iloc[0].to_dict()
    if ev["confidence"] not in config.eligible_confidence:
        raise ValueError(f"event confidence {ev['confidence']} is not eligible under this config")
    g = p[p["ticker"] == ev["ticker"]].sort_values("date").reset_index(drop=True)
    if g.empty:
        raise ValueError("no prices for the event's ticker")
    asof_i, reason = asof_index(g["date"].to_numpy(), ev["announcement_date"], ev["session"])
    if asof_i is None:
        raise ValueError(reason)
    if asof_i != len(g) - 1:
        raise ValueError("the event's as-of close must be the latest available close for its ticker")
    try:
        state = origin_state(g["close"].to_numpy(dtype=float), g["volume"].to_numpy(dtype=float), asof_i, config)
    except ValueError as exc:
        raise ValueError(f"insufficient pre-event price history: {exc}") from exc
    industry = industries(tickers).get(ev["ticker"], "unknown")
    panel, _ = build_event_panel(p, e[e["event_id"] != event_id], config, tickers)
    origin = g.loc[asof_i, "date"]
    gf = state["garch_fit"]
    row_base = {**ev, "industry": industry, **_state_columns(state)}
    arrays = {k: np.r_[panel[k].astype(str).to_numpy(), [str(row_base[k])]] for k in ("ticker", "industry", "event_type")}
    arrays["_min"] = config.min_comparable_events
    results, candidates, reasons = [], [], []
    for h in config.horizons_sessions:
        if h < MIN_HORIZON[ev["session"]]:
            reasons.append(f"h={h}: shorter than timing uncertainty"); continue
        prior = np.r_[((panel["horizon_sessions"] == h) & (panel["window_end_date"] < origin)).to_numpy(), False]
        level, keys, mask = _comparable_mask(arrays, prior, len(panel))
        if level < 0:
            reasons.append(f"h={h}: no comparable earlier events"); continue
        mask = mask[:-1]
        row = {**row_base, "garch": gf.horizon_variance(h),
               **comparable_stats(panel.loc[mask, TARGET].to_numpy(dtype=float),
                                  panel.loc[mask, "garch"].to_numpy(dtype=float))}
        train = training_rows(panel, h, origin)
        if len(train) < config.min_train_events:
            reasons.append(f"h={h}: only {len(train)} fully observed training events"); continue
        for model, value in _forecasts(row, train, config).items():
            results.append({"event_id": event_id, "ticker": ev["ticker"], "horizon_sessions": h,
                            "asof_date": origin, "asof_close": float(g["close"].iloc[-1]), "target": TARGET,
                            "model": model, "forecast_variance": max(float(value), FLOOR),
                            "train_events": len(train), "comparable_level": level,
                            "comparable_level_keys": keys, "comparable_events": row["comparable_events"],
                            "garch_omega_pct2": gf.omega, "garch_alpha": gf.alpha,
                            "garch_beta": gf.beta, "garch_mu": gf.mu})
            candidates.append({"event_id": event_id, "ticker": ev["ticker"], "model": model,
                               "horizon_sessions": h, "asof_date": origin, "window_end_date": pd.NaT,
                               "forecast_variance": max(float(value), FLOOR),
                               "asof_close": float(g["close"].iloc[-1]), "realized_return": np.nan})
    if not results:
        raise ValueError("no horizon could be forecast: " + "; ".join(reasons))
    result = pd.DataFrame(results)
    intervals = pd.DataFrame(columns=["event_id", "ticker", "asof_date", "horizon_sessions", "model",
                                      "drift_log_return_assumption", "calibration_events",
                                      "lower_95_price", "upper_95_price", "method"])
    if drift is not None:
        try:
            past = walk_forward(panel[panel["window_end_date"] < origin], config)
        except ValueError as exc:
            if "no out-of-sample forecasts" not in str(exc):
                raise
        else:
            both = pd.concat([past, pd.DataFrame(candidates)], ignore_index=True)
            intervals = calibrated_price_intervals(both, drift, config.min_interval_events)
            intervals = intervals[intervals["event_id"] == event_id].reset_index(drop=True)
    return result, intervals
