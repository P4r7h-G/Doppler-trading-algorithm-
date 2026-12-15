"""Command-line entry point. Outputs are reproducible CSV/JSON artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform

import pandas as pd
import numpy as np
import scipy

from .chain import company_chains, format_chain
from .io import convert_nasdaq, package_three, sha256
from .kaggle import convert_market_events, convert_world_prices, parse_mapping
from .pipeline import Config, build_event_panel, walk_forward, forecast_latest
from .schema import validate_events, validate_prices, validate_tickers
from .scenarios import calibrated_price_intervals
from .scoring import score_forecasts

TIMING_NOTE = ("reported events: dates and sessions were not shown to be known before each as-of close; "
               "results are retrospective, not a prospective test")


def load_config(path: Path | None) -> Config:
    return Config.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path else Config()


def run_files(prices_path: Path, events_path: Path, output: Path, config: Config,
              drift: float = 0.0, tickers_path: Path | None = None) -> dict:
    prices = pd.read_csv(prices_path)
    events = pd.read_csv(events_path)
    tickers = pd.read_csv(tickers_path) if tickers_path else None
    panel, skipped = build_event_panel(prices, events, config, tickers)
    forecasts = walk_forward(panel, config)
    scored, summary, comparisons = score_forecasts(forecasts, config.bootstrap_replicates, config.seed,
                                                   config.bootstrap_cluster)
    intervals = calibrated_price_intervals(forecasts, drift, config.min_interval_events)
    chains = company_chains(panel, skipped, forecasts, intervals, config.range_model)
    output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output / "event_features.csv", index=False)
    skipped.to_csv(output / "skipped_events.csv", index=False)
    forecasts.to_csv(output / "all_forecasts.csv", index=False)
    scored.to_csv(output / "per_event_forecasts.csv", index=False)
    summary.to_csv(output / "common_sample_scores.csv", index=False)
    comparisons.to_csv(output / "bootstrap_comparisons.csv", index=False)
    intervals.to_csv(output / "price_scenarios.csv", index=False)
    chains.to_csv(output / "company_chains.csv", index=False)
    used = panel["confidence"].value_counts().to_dict()
    manifest = {"software_version": "0.3.0", "status": "new_run_not_prior_study_replication",
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__, "scipy": scipy.__version__},
                "price_file_sha256": sha256(prices_path), "event_file_sha256": sha256(events_path),
                "ticker_file_sha256": sha256(tickers_path) if tickers_path else None,
                "config": config.to_dict(), "drift_log_return_assumption": drift,
                "target": "realized_variance over horizon_sessions",
                "event_confidence_used": used,
                "timing_note": TIMING_NOTE if used.get("reported") else "verified events only",
                "usable_event_horizons": len(panel), "usable_events": panel["event_id"].nunique(),
                "skipped_rows": len(skipped),
                "common_oos_event_horizons": int(scored.drop_duplicates(["event_id", "horizon_sessions"]).shape[0]),
                "price_ranges": len(intervals),
                "tickers": sorted(panel["ticker"].unique().tolist())}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def convert_kaggle_files(prices_path: Path, events_path: Path, output: Path, source: str, adjustment: str,
                         price_columns: str | None = None, event_columns: str | None = None) -> dict:
    prices, tickers, rejected_prices, price_summary = convert_world_prices(
        prices_path, source, adjustment, parse_mapping(price_columns))
    events, rejected_events, event_summary = convert_market_events(
        events_path, sorted(prices["ticker"].unique()), parse_mapping(event_columns), brands=tickers)
    matched = set(events["ticker"])
    price_summary["price_tickers_before_event_filter"] = int(prices["ticker"].nunique())
    price_summary["price_tickers_dropped_without_events"] = int(prices["ticker"].nunique() - len(matched & set(prices["ticker"])))
    prices = prices[prices["ticker"].isin(matched)].copy()
    tickers = tickers[tickers["ticker"].isin(matched)].copy()
    price_summary["tickers_kept"] = sorted(prices["ticker"].unique())
    output.mkdir(parents=True, exist_ok=True)
    out = prices.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(output / "prices.csv", index=False)
    ev = events.copy()
    ev["announcement_date"] = ev["announcement_date"].dt.strftime("%Y-%m-%d")
    ev["verified_at"] = ""
    ev.to_csv(output / "events.csv", index=False)
    tickers.to_csv(output / "tickers.csv", index=False)
    rejected_prices.to_csv(output / "rejected_price_rows.csv", index=False)
    rejected_events.to_csv(output / "rejected_event_rows.csv", index=False)
    manifest = {"price_input": str(prices_path), "price_input_sha256": sha256(prices_path),
                "event_input": str(events_path), "event_input_sha256": sha256(events_path),
                "adjustment_attestation": adjustment, "source": source,
                "prices": price_summary, "events": event_summary,
                "next_step": "set allow_reported_events true in the run config to use these events"}
    (output / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="doppler-research", description="Causal stock event volatility research")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="Validate canonical user CSVs")
    v.add_argument("--prices", type=Path, required=True)
    v.add_argument("--events", type=Path, required=True)
    v.add_argument("--tickers", type=Path)
    c = sub.add_parser("convert-nasdaq", help="Convert a NASDAQ download with explicit provenance")
    c.add_argument("--input", type=Path, required=True)
    c.add_argument("--ticker", required=True)
    c.add_argument("--source", required=True)
    c.add_argument("--adjustment", required=True, choices=["split_adjusted"])
    c.add_argument("--output", type=Path, required=True)
    k = sub.add_parser("convert-kaggle", help="Convert Kaggle world stock prices and market events")
    k.add_argument("--prices", type=Path, required=True)
    k.add_argument("--events", type=Path, required=True)
    k.add_argument("--output", type=Path, required=True)
    k.add_argument("--source", required=True, help="Provenance text, e.g. dataset name and download date")
    k.add_argument("--adjustment", required=True, choices=["split_adjusted"],
                   help="Your attestation that all OHLC fields share one split-adjusted basis")
    k.add_argument("--price-columns", help="Override column names, e.g. ticker=Symbol,date=Date")
    k.add_argument("--event-columns", help="Override column names, e.g. date=Event_Date,event_type=Event")
    r = sub.add_parser("run", help="Walk forward and write per-event, per-company and pooled outputs")
    r.add_argument("--prices", type=Path, required=True)
    r.add_argument("--events", type=Path, required=True)
    r.add_argument("--tickers", type=Path, help="Optional ticker,industry,country table for comparable fallback")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--config", type=Path)
    r.add_argument("--drift-log-return", type=float, default=0.0,
                   help="Assumed log return per session for price ranges (default 0)")
    ch = sub.add_parser("chain", help="Print one company's event chain from a run directory")
    ch.add_argument("--run", type=Path, required=True)
    ch.add_argument("--ticker", required=True)
    ch.add_argument("--horizon", type=int)
    ch.add_argument("--model", help="Model whose forecast is shown (default: the run's range model)")
    d = sub.add_parser("package-data", help="Make three separate data ZIPs from validated canonical inputs")
    d.add_argument("--prices", type=Path, required=True)
    d.add_argument("--events", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    n = sub.add_parser("forecast-next", help="Forecast an event whose as-of close is the latest available close")
    n.add_argument("--prices", type=Path, required=True)
    n.add_argument("--events", type=Path, required=True)
    n.add_argument("--tickers", type=Path)
    n.add_argument("--event-id", required=True)
    n.add_argument("--output", type=Path, required=True)
    n.add_argument("--config", type=Path)
    n.add_argument("--drift-log-return", type=float, default=0.0,
                   help="Assumed log return per session; ranges need min_interval_events earlier OOS events")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "validate":
        a = validate_prices(pd.read_csv(args.prices))
        b = validate_events(pd.read_csv(args.events))
        out = {"prices": len(a), "events": len(b), "tickers": sorted(a.ticker.unique().tolist())}
        if args.tickers:
            out["ticker_metadata"] = len(validate_tickers(pd.read_csv(args.tickers)))
        print(json.dumps(out))
    elif args.command == "convert-nasdaq":
        converted = convert_nasdaq(args.input, args.ticker, args.source, args.adjustment)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        converted.to_csv(args.output, index=False)
        print(json.dumps({"output": str(args.output), "rows": len(converted), "input_sha256": sha256(args.input)}))
    elif args.command == "convert-kaggle":
        print(json.dumps(convert_kaggle_files(args.prices, args.events, args.output, args.source,
                                              args.adjustment, args.price_columns, args.event_columns),
                         indent=2, default=str))
    elif args.command == "run":
        config = load_config(args.config)
        print(json.dumps(run_files(args.prices, args.events, args.output, config, args.drift_log_return,
                                   args.tickers), indent=2, default=str))
    elif args.command == "chain":
        chains = pd.read_csv(args.run / "company_chains.csv", parse_dates=["announcement_date", "asof_date"])
        print(format_chain(chains, args.ticker, args.horizon, args.model))
    elif args.command == "package-data":
        print("\n".join(map(str, package_three(args.prices, args.events, args.output))))
    elif args.command == "forecast-next":
        config = load_config(args.config)
        prices, events = pd.read_csv(args.prices), pd.read_csv(args.events)
        tickers = pd.read_csv(args.tickers) if args.tickers else None
        result, intervals = forecast_latest(prices, events, args.event_id, config, args.drift_log_return, tickers)
        args.output.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output / "next_event_variance_forecasts.csv", index=False)
        intervals.to_csv(args.output / "next_event_price_intervals.csv", index=False)
        manifest = {"status": "conditional_variance_forecast", "event_id": args.event_id,
                    "price_file_sha256": sha256(args.prices), "event_file_sha256": sha256(args.events),
                    "config": config.to_dict(), "drift_log_return_assumption": args.drift_log_return,
                    "horizons_forecast": sorted(result["horizon_sessions"].unique().tolist()),
                    "interval_rows": len(intervals)}
        (args.output / "forecast_manifest.json").write_text(json.dumps(manifest, indent=2, default=str),
                                                             encoding="utf-8")
        print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
