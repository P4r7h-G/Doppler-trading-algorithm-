"""New-company confirmation, family C1 (protocol addendum 2026-12-19b).

    python scripts/doppler_newcos.py select   S&P 500 snapshot, eligibility, seeded permutation; no prices
    python scripts/doppler_newcos.py fetch    yfinance prices for the first 100 usable candidates; no scoring
    python scripts/doppler_newcos.py run      build the panel and score the C1 contrasts once

The F5 models are refitted on an expanding walk-forward over these companies only.
``run`` refuses to repeat once outputs/doppler_newcos/contrasts.csv exists.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from doppler_research.earnings_calendar import calendar_events  # noqa: E402
from doppler_research.pipeline import Config, build_event_panel  # noqa: E402
from doppler_qlike import HORIZONS, run_contrasts  # noqa: E402
from doppler_reversion import finish_long, long_run_terms, run_horizon, score_table  # noqa: E402
from doppler_sealed import clean_prices, download_one, yfinance_session  # noqa: E402

CALENDAR = ROOT / "data" / "sources" / "yahoo-earnings-2005-2025-with-calendar-details.csv"
OLD_EVENTS = ROOT / "data" / "earnings" / "events.csv"
CONFIG_PATH = ROOT / "config.kaggle.json"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
PRIVATE = ROOT / "private_data" / "newcos"
OUTPUT = ROOT / "outputs" / "doppler_newcos"
SEED = 20261219
SAMPLE = 100
MIN_EVENTS = 20
MIN_BARS = 500
RENAMED_EXISTING = {"XYZ": "SQ"}
C1_PLAN = [("C1", "event_mr", "calibration", 2), ("C1", "event_mr", "calibration", 5),
           ("C1", "calibration", "B", 2), ("C1", "calibration", "B", 5),
           ("C1", "event_mr", "ridge12_qlike", 2), ("C1", "event_mr", "ridge12_qlike", 5),
           ("C1", "event_mr_doppler", "event_mr", 2), ("C1", "event_mr_doppler", "event_mr", 5)]
F5_SIGN = {("event_mr", "calibration"): -1, ("calibration", "B"): -1, ("event_mr", "ridge12_qlike"): -1,
           ("event_mr_doppler", "event_mr"): 1}


def select() -> None:
    html = yfinance_session().get(WIKI_URL, timeout=60).text
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    snapshot = table[["Symbol", "Security", "GICS Sector", "CIK"]].copy()
    snapshot["Symbol"] = snapshot["Symbol"].astype(str).str.replace(".", "-", regex=False)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    snapshot.to_csv(PRIVATE / "sp500_snapshot.csv", index=False)
    digest = hashlib.sha256((PRIVATE / "sp500_snapshot.csv").read_bytes()).hexdigest()

    old = set(pd.read_csv(OLD_EVENTS)["ticker"])
    used_ciks = set(snapshot.loc[snapshot["Symbol"].isin(old), "CIK"])
    pool = snapshot[~snapshot["CIK"].isin(used_ciks)].sort_values("Symbol").drop_duplicates("CIK", keep="first")
    calendar = pd.read_csv(CALENDAR)
    counts = calendar_events(calendar, pool["Symbol"], require_reported=True).groupby("ticker").size()
    pool = pool.assign(calendar_events=pool["Symbol"].map(counts).fillna(0).astype(int))
    eligible = pool[pool["calendar_events"] >= MIN_EVENTS].sort_values("Symbol").reset_index(drop=True)
    order = np.random.default_rng(SEED).permutation(len(eligible))
    candidates = eligible.iloc[order].reset_index(drop=True)
    candidates.insert(0, "draw_order", np.arange(1, len(candidates) + 1))
    candidates.to_csv(PRIVATE / "candidates.csv", index=False)
    report = {"retrieved": date.today().isoformat(), "url": WIKI_URL, "snapshot_sha256": digest,
              "constituent_rows": int(len(snapshot)), "companies": int(snapshot["CIK"].nunique()),
              "excluded_symbols_of_existing_companies":
                  sorted(snapshot.loc[snapshot["CIK"].isin(used_ciks), "Symbol"].tolist()),
              "pool_companies": int(len(pool)), "eligible": int(len(eligible)),
              "ineligible_fewer_than_20_events": int((pool["calendar_events"] < MIN_EVENTS).sum()), "seed": SEED}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "select_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def conversion_check(calendar: pd.DataFrame) -> dict:
    old = pd.read_csv(OLD_EVENTS)
    rebuilt = calendar_events(calendar, old["ticker"].unique(), id_prefix="KAGGLE")
    key = ["ticker", "announcement_date", "session"]
    a = set(map(tuple, old[key].astype(str).to_numpy()))
    b = set(map(tuple, rebuilt[key].astype(str).to_numpy()))
    return {"existing_events": len(a), "rebuilt_events": len(b), "missing": len(a - b), "extra": len(b - a),
            "identical": a == b}


def missing_sessions(prices: pd.DataFrame) -> dict:
    """Weekdays between first and last bar with no bar, net of the ~9 NYSE holidays a year."""
    out = {}
    for ticker, g in prices.groupby("ticker"):
        d = pd.DatetimeIndex(g["date"])
        weekdays = pd.bdate_range(d.min(), d.max())
        years = (d.max() - d.min()).days / 365.25
        out[ticker] = float(len(weekdays.difference(d)) - 9.0 * years)
    s = pd.Series(out)
    return {"median_excess_missing_weekdays": float(s.median()), "max_excess_missing_weekdays": float(s.max()),
            "ticker_max": str(s.idxmax())}


def fetch() -> None:
    calendar = pd.read_csv(CALENDAR)
    check = conversion_check(calendar)
    if not check["identical"]:
        raise RuntimeError(f"event conversion does not reproduce data/earnings/events.csv: {check}")
    candidates = pd.read_csv(PRIVATE / "candidates.csv")
    source = f"yfinance daily auto-adjusted OHLCV, downloaded {date.today().isoformat()}"
    session = yfinance_session()
    chosen, skipped, frames, cleaning = [], [], [], []
    for i, rec in enumerate(candidates.itertuples(index=False)):
        if len(chosen) == SAMPLE:
            break
        if rec.Symbol in RENAMED_EXISTING:
            skipped.append({"ticker": rec.Symbol, "reason": f"existing_company_renamed_from_{RENAMED_EXISTING[rec.Symbol]}"})
            continue
        raw = download_one(rec.Symbol, session)
        if raw is None:
            skipped.append({"ticker": rec.Symbol, "reason": "no_data"})
            continue
        prices, info = clean_prices(raw, source)
        if len(prices) < MIN_BARS:
            skipped.append({"ticker": rec.Symbol, "reason": f"only_{len(prices)}_bars"})
            continue
        chosen.append(i)
        frames.append(prices)
        cleaning.append(info)
        print(f"  {len(chosen):3d} {rec.Symbol}", flush=True)
    if len(chosen) < SAMPLE:
        raise RuntimeError(f"only {len(chosen)} usable candidates")
    prices = pd.concat(frames, ignore_index=True)
    chosen = candidates.iloc[chosen]
    tickers = pd.DataFrame({"ticker": chosen["Symbol"], "industry": chosen["GICS Sector"].str.lower(),
                            "country": "usa", "brand": chosen["Security"].str.lower()})
    events = calendar_events(calendar, chosen["Symbol"])
    prices.to_csv(PRIVATE / "prices.csv", index=False)
    tickers.to_csv(PRIVATE / "tickers.csv", index=False)
    events.to_csv(PRIVATE / "events.csv", index=False)
    report = {"source": source, "conversion_check": check, "tickers": int(len(chosen)),
              "candidates_tried": int(len(chosen) + len(skipped)), "skipped": skipped,
              "events": int(len(events)), "event_sessions": events["session"].value_counts().to_dict(),
              "events_by_sector": tickers.set_index("ticker")["industry"].reindex(events["ticker"])
                                  .value_counts().to_dict(),
              "price_rows": int(len(prices)), "date_min": str(prices["date"].min().date()),
              "date_max": str(prices["date"].max().date()),
              "bars_widened_for_rounding": int(sum(c["bars_widened_for_rounding"] for c in cleaning)),
              "bars_dropped": int(sum(c["bars_dropped"] for c in cleaning)),
              "missing_sessions": missing_sessions(prices)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "fetch_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


def run() -> None:
    started = time.perf_counter()
    if (OUTPUT / "contrasts.csv").exists():
        raise RuntimeError("the C1 confirmation has already run; it runs once (addendum 2026-12-19b)")
    config = Config.from_dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    prices = pd.read_csv(PRIVATE / "prices.csv", parse_dates=["date"])
    events = pd.read_csv(PRIVATE / "events.csv")
    tickers = pd.read_csv(PRIVATE / "tickers.csv")
    panel, skipped = build_event_panel(prices, events, config, tickers)
    print(f"panel: {len(panel)} rows, {panel['event_id'].nunique()} events "
          f"({time.perf_counter() - started:.0f}s)", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUTPUT / "event_features.csv", index=False)
    skipped.to_csv(OUTPUT / "skipped_events.csv", index=False)
    terms = long_run_terms(panel, prices[["ticker", "date", "close"]])
    frame = panel.merge(terms, on="event_id", how="left", validate="many_to_one")
    frame["B"] = frame["garch"] * frame["event_garch_ratio"]
    longs, info = [], {}
    for horizon in HORIZONS:
        part = frame[frame["horizon_sessions"] == horizon].reset_index(drop=True)
        long, info[str(horizon)] = run_horizon(part)
        longs.append(long)
        print(f"h={horizon}: {info[str(horizon)]['scored_events']} events ({time.perf_counter() - started:.0f}s)",
              flush=True)
    long = finish_long(pd.concat(longs, ignore_index=True))
    scores = score_table(long)
    contrasts = run_contrasts(long, C1_PLAN)
    expected = contrasts.apply(lambda r: F5_SIGN[(r["model"], r["benchmark"])], axis=1)
    contrasts["f5_sign"] = expected
    contrasts["confirmed"] = (contrasts["p_holm"] < 0.05) & (np.sign(contrasts["mean_delta"]) == expected)
    long.to_csv(OUTPUT / "forecasts.csv", index=False)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    contrasts.to_csv(OUTPUT / "contrasts.csv", index=False)
    summary = {"panel_rows": int(len(panel)), "panel_events": int(panel["event_id"].nunique()),
               "tickers": int(panel["ticker"].nunique()),
               "skipped_reasons": skipped["reason"].value_counts().to_dict(),
               "asof_range": [str(pd.Timestamp(panel["asof_date"].min()).date()),
                              str(pd.Timestamp(panel["asof_date"].max()).date())],
               "diagnostics": info, "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(contrasts[["model", "benchmark", "horizon_sessions", "n", "mean_delta", "ci_low", "ci_high", "p_value",
                     "p_holm", "f5_sign", "confirmed"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    {"select": select, "fetch": fetch, "run": run}[sys.argv[1]]()
