"""Sealed confirmation set (protocol section 6 and its 2026-12-18 deviation note).

    python scripts/doppler_sealed.py fetch   download yfinance prices, compare with Kaggle v400; no scoring
    python scripts/doppler_sealed.py run     build the sealed rows and score the protocol contrasts once

Sealed rows are (event, horizon) pairs absent from the cached panel whose target
window ends after 2025-07-03. Earlier panel rows keep their version-400 features;
comparables are recomputed on the combined panel. ``run`` refuses to repeat once
outputs/doppler_sealed/contrasts.csv exists.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from doppler_research.adjustment import expanding_origins, qlike_loss, variance_components  # noqa: E402
from doppler_research.pipeline import Config, attach_comparables, build_event_panel  # noqa: E402
from doppler_research.spectral import all_variants  # noqa: E402
from doppler_qlike import (  # noqa: E402
    FACTOR_PATH,
    GATE_PATH,
    HAR_FLOOR,
    MIN_TRAIN,
    PANEL_PATH,
    eligible_rows,
    fit_and_predict,
    model_specs,
    run_contrasts,
    selected_column,
)

CONFIG_PATH = ROOT / "config.kaggle.json"
OLD_PRICES = ROOT / "data" / "earnings" / "prices.csv"
EVENTS = ROOT / "data" / "earnings" / "events.csv"
TICKERS = ROOT / "data" / "earnings" / "tickers.csv"
PRIVATE = ROOT / "private_data" / "sealed"
NEW_PRICES = PRIVATE / "prices_yfinance.csv"
OUTPUT = ROOT / "outputs" / "doppler_sealed"
LAST_V400 = pd.Timestamp("2025-07-03")
OVERLAP_START = pd.Timestamp("2024-07-01")
SOURCE = "yfinance daily auto-adjusted OHLCV, downloaded 2026-12-18 (Kaggle world-prices v400 has no later version)"
COMPARABLE_COLUMNS = ["comparable_level", "comparable_level_keys", "comparable_events", "historical_event_mean",
                      "historical_event_median", "event_garch_ratio", "log_prior_event_mean", "log_event_garch_ratio"]


def windows_ca_bundle() -> Path:
    """PEM of the system root store; curl_cffi does not read it, and TLS interception needs it."""
    import ssl

    context = ssl.create_default_context()
    context.load_default_certs()
    pem = "".join(ssl.DER_cert_to_PEM_cert(der) for der in context.get_ca_certs(binary_form=True))
    try:
        import certifi
        pem += Path(certifi.where()).read_text(encoding="utf-8")
    except ImportError:
        pass
    PRIVATE.mkdir(parents=True, exist_ok=True)
    path = PRIVATE / "ca_bundle.pem"
    path.write_text(pem, encoding="utf-8")
    return path


def yfinance_session():
    from curl_cffi import requests as curl_requests

    return curl_requests.Session(impersonate="chrome", verify=str(windows_ca_bundle()))


def download_one(ticker: str, session, end: str = "2026-12-19") -> pd.DataFrame | None:
    import yfinance as yf

    raw = yf.download(ticker, start="2000-01-01", end=end, auto_adjust=True, progress=False,
                      actions=False, threads=False, session=session)
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return pd.DataFrame({"ticker": ticker, "date": pd.to_datetime(raw.index).tz_localize(None).normalize(),
                         "open": raw["Open"].to_numpy(), "high": raw["High"].to_numpy(),
                         "low": raw["Low"].to_numpy(), "close": raw["Close"].to_numpy(),
                         "volume": raw["Volume"].to_numpy()})


def clean_prices(raw: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    """Rules of the 2026-12-18 deviation note: rounding misses below 1e-6 are widened, others dropped."""
    prices = raw.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
    bad = (prices[["open", "high", "low", "close"]] <= 0).any(axis=1) | (prices["volume"] < 0)
    top = prices[["open", "close"]].max(axis=1)
    bottom = prices[["open", "close"]].min(axis=1)
    high_gap = (top - prices["high"]).clip(lower=0) / top
    low_gap = (prices["low"] - bottom).clip(lower=0) / bottom
    rounding = ((high_gap > 0) | (low_gap > 0)) & (high_gap < 1e-6) & (low_gap < 1e-6)
    broken = (high_gap >= 1e-6) | (low_gap >= 1e-6) | bad
    prices.loc[rounding, "high"] = np.maximum(prices.loc[rounding, "high"], top[rounding])
    prices.loc[rounding, "low"] = np.minimum(prices.loc[rounding, "low"], bottom[rounding])
    dropped = prices[broken]
    prices = prices[~broken].drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    prices["adjustment"] = "split_adjusted"
    prices["source"] = source
    return prices, {"rows_missing_values": int(len(raw) - len(raw.dropna(subset=["open", "high", "low", "close",
                                                                                   "volume"]))),
                    "bars_widened_for_rounding": int(rounding.sum()), "bars_dropped": int(len(dropped))}


def download_prices(tickers: list[str], source: str) -> tuple[pd.DataFrame, list[str], dict]:
    session = yfinance_session()
    frames, missing = [], []
    for ticker in tickers:
        frame = download_one(ticker, session)
        if frame is None:
            missing.append(ticker)
        else:
            frames.append(frame)
    prices, report = clean_prices(pd.concat(frames, ignore_index=True), source)
    return prices, missing, report


def fetch() -> None:
    tickers = pd.read_csv(TICKERS)["ticker"].astype(str).tolist()
    prices, missing, cleaning = download_prices(tickers, SOURCE)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    prices.to_csv(NEW_PRICES, index=False)
    overlap = compare_with_v400(prices)
    report = {"tickers_requested": len(tickers), "tickers_missing": missing, "rows": int(len(prices)),
              "bars_widened_for_rounding": cleaning["bars_widened_for_rounding"],
              "bars_dropped": cleaning["bars_dropped"],
              "date_max": str(prices["date"].max().date()), "overlap": overlap}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def compare_with_v400(new: pd.DataFrame) -> dict:
    old = pd.read_csv(OLD_PRICES, usecols=["ticker", "date", "close"], parse_dates=["date"])
    out = {}
    pieces = []
    for label, frame in (("v400", old), ("yfinance", new)):
        f = frame[["ticker", "date", "close"]].sort_values(["ticker", "date"]).copy()
        f["ret"] = f.groupby("ticker")["close"].transform(lambda c: np.log(c).diff())
        f["prev"] = f.groupby("ticker")["date"].shift(1)
        f = f[(f["date"] >= OVERLAP_START) & (f["date"] <= LAST_V400)]
        pieces.append(f.set_index(["ticker", "date"])[["ret", "prev"]].add_prefix(f"{label}_"))
    both = pd.concat(pieces, axis=1, join="inner").dropna()
    same_span = both["v400_prev"] == both["yfinance_prev"]
    aligned = both[same_span]
    diff = (aligned["yfinance_ret"] - aligned["v400_ret"]).abs()
    per = aligned.groupby(level=0).apply(lambda g: float(np.corrcoef(g["v400_ret"], g["yfinance_ret"])[0, 1]))
    days = {}
    for label, frame in (("v400", old), ("yfinance", new)):
        aapl = frame.loc[frame["ticker"] == "AAPL", "date"]
        days[label] = aapl.dt.year.value_counts().sort_index().loc[2021:2025].astype(int).to_dict()
    out.update({"window": f"{OVERLAP_START.date()} to {LAST_V400.date()}", "paired_returns": int(len(both)),
                "share_with_same_previous_day": float(same_span.mean()),
                "aligned_median_abs_diff": float(diff.median()), "aligned_p99_abs_diff": float(diff.quantile(0.99)),
                "aligned_max_abs_diff": float(diff.max()),
                "aligned_share_abs_diff_below_1e-4": float((diff < 1e-4).mean()),
                "aligned_min_ticker_correlation": float(per.min()), "ticker_min_correlation": str(per.idxmin()),
                "aapl_trading_days_by_year": {str(k): v for k, v in days.items()},
                "note": "v400 is missing most Friday bars from late 2023, so a v400 return across a gap spans "
                        "two sessions; agreement is measured where both files share the previous trading day."})
    return out


def factor_rows(prices: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    groups = {t: g.sort_values("date").reset_index(drop=True) for t, g in prices.groupby("ticker")}
    for rec in rows.drop_duplicates("event_id").itertuples(index=False):
        g = groups[rec.ticker]
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        i = int(np.searchsorted(dates, np.datetime64(rec.asof_date, "ns")))
        if dates[i] != np.datetime64(rec.asof_date, "ns"):
            raise RuntimeError(f"{rec.event_id}: as-of not a price date")
        r = np.diff(np.log(g["close"].to_numpy(dtype=float)[: i + 1]))
        out.append({"event_id": rec.event_id, **all_variants(r), **variance_components(r)})
    return pd.DataFrame(out)


def run() -> None:
    started = time.perf_counter()
    if (OUTPUT / "contrasts.csv").exists():
        raise RuntimeError("the sealed test has already run; it runs once (protocol section 6)")
    if not NEW_PRICES.exists():
        raise RuntimeError("run `fetch` first")
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    config = Config.from_dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    old = pd.read_csv(PANEL_PATH, parse_dates=["announcement_date", "asof_date", "window_end_date"])
    events = pd.read_csv(EVENTS)
    tickers = pd.read_csv(TICKERS)
    prices = pd.read_csv(NEW_PRICES, parse_dates=["date"])
    recent = events[pd.to_datetime(events["announcement_date"]) >= pd.Timestamp("2024-01-01")]
    built, skipped = build_event_panel(prices, recent, config, tickers)
    have = set(zip(old["event_id"], old["horizon_sessions"]))
    new = built[[(e, h) not in have for e, h in zip(built["event_id"], built["horizon_sessions"])]]
    new = new[pd.to_datetime(new["window_end_date"]) > LAST_V400].copy()
    if new.empty:
        raise RuntimeError("no sealed rows could be built")
    combined = pd.concat([old.drop(columns=COMPARABLE_COLUMNS), new.drop(columns=COMPARABLE_COLUMNS)],
                         ignore_index=True)
    for column in ("announcement_date", "asof_date", "window_end_date"):
        combined[column] = pd.to_datetime(combined[column])
    combined = attach_comparables(combined, config)
    check = combined.iloc[: len(old)]
    drift = np.nanmax(np.abs(check["event_garch_ratio"].to_numpy(dtype=float)
                             - old["event_garch_ratio"].to_numpy(dtype=float)))
    if drift > 1e-9:
        raise RuntimeError(f"recomputing comparables changed earlier rows by {drift}")
    combined["sealed"] = np.r_[np.zeros(len(old), dtype=bool), np.ones(len(new), dtype=bool)]
    old_factors = pd.read_csv(FACTOR_PATH).drop(columns=["ticker", "asof_date", "n_returns"])
    new_factors = factor_rows(prices, combined[combined["sealed"]])
    factors = pd.concat([old_factors, new_factors[old_factors.columns]], ignore_index=True)
    frame = combined.merge(factors, on="event_id", how="left", validate="many_to_one")
    frame["B"] = frame["garch"] * frame["event_garch_ratio"]
    for name in ("rv_d", "rv_w", "rv_m"):
        frame[f"log_{name}"] = np.log(np.maximum(frame[name].to_numpy(dtype=float), HAR_FLOOR))
    z_col = selected_column(gate)
    specs = model_specs(z_col)
    specs = {k: v for k, v in specs.items() if k in ("calibration", "energy", "doppler")}
    pieces = []
    for horizon in (2, 5):
        part = frame[frame["horizon_sessions"] == horizon].reset_index(drop=True)
        eligible = eligible_rows(part, specs)
        origins = expanding_origins(part["window_end_date"].to_numpy(), part["asof_date"].to_numpy(),
                                    eligible, MIN_TRAIN)
        sealed = part["sealed"].to_numpy()
        for train, test in origins:
            test = test[sealed[test]]
            if len(test) == 0:
                continue
            preds, _ = fit_and_predict(part, train, test, specs)
            for model, values in preds.items():
                pieces.append(pd.DataFrame({"event_id": part["event_id"].to_numpy()[test],
                                            "ticker": part["ticker"].to_numpy()[test],
                                            "asof_date": part["asof_date"].to_numpy()[test],
                                            "horizon_sessions": horizon, "model": model,
                                            "realized_variance": part["realized_variance"].to_numpy()[test],
                                            "forecast_variance": values}))
    long = pd.concat(pieces, ignore_index=True)
    long["qlike"] = qlike_loss(long["forecast_variance"], long["realized_variance"])
    long["cluster"] = pd.to_datetime(long["asof_date"]).dt.to_period("W").astype(str)
    if gate["passed"]:
        plan = [("primary", "doppler", "calibration", 5), ("descriptive", "doppler", "calibration", 2)]
    else:
        plan = [("sealed_secondary", "calibration", "B", 5), ("sealed_secondary", "energy", "calibration", 5)]
    contrasts = run_contrasts(long, plan)
    scores = (long.groupby(["horizon_sessions", "model"])
              .apply(lambda p: pd.Series({"n": len(p), "qlike": p["qlike"].mean(),
                                          "mean_rv_over_forecast": np.mean(p["realized_variance"]
                                                                           / p["forecast_variance"])}))
              .reset_index())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUTPUT / "forecasts.csv", index=False)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    contrasts.to_csv(OUTPUT / "contrasts.csv", index=False)
    reasons = skipped[pd.to_datetime(skipped["announcement_date"]) > LAST_V400 - pd.Timedelta(days=14)]
    summary = {"gate_passed": bool(gate["passed"]), "source": SOURCE,
               "sealed_rows": {str(h): int(((new["horizon_sessions"] == h)).sum()) for h in (2, 5)},
               "sealed_events": int(new["event_id"].nunique()),
               "scored": {str(h): int(long[(long["horizon_sessions"] == h) & (long["model"] == "B")].shape[0])
                          for h in (2, 5)},
               "skipped_recent_reasons": reasons["reason"].value_counts().to_dict(),
               "asof_range": [str(new["asof_date"].min().date()), str(new["asof_date"].max().date())],
               "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(contrasts[["family", "model", "benchmark", "horizon_sessions", "n", "mean_delta", "ci_low", "ci_high",
                     "p_value", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    {"fetch": fetch, "run": run}[sys.argv[1]]()
