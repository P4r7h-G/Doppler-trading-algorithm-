"""Stale-benchmark hypothesis, family F4 (protocol section 5). Exploratory.

Schedules refit on a date R and use only events whose target window closed before R:
every event (R = as-of), yearly (1 January), every three years (1 January 2008, 2011, ...),
and frozen (2015-01-01). Under a schedule the test baseline is B_R = garch * k_R, with the
comparable multiplier k_R built from events closed before R. Training rows keep their own
as-of baseline. EWMA recalibration is B_R * sum w_j (RV_j / B_j) / sum w_j over rows closed
before the as-of, w_j = 0.5 ** (age days / 365). Scored on as-of dates in [2015-01-01, 2025-01-01).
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

from doppler_research.adjustment import fit_qlike_offset, predict_qlike_offset, qlike_loss  # noqa: E402
from doppler_research.pipeline import Config, _comparable_mask, comparable_stats  # noqa: E402
from doppler_qlike import (  # noqa: E402
    GATE_PATH,
    HORIZONS,
    LAMBDA,
    MIN_TRAIN,
    eligible_rows,
    load_frame,
    model_specs,
    run_contrasts,
)

CONFIG_PATH = ROOT / "config.kaggle.json"
OUTPUT = ROOT / "outputs" / "doppler_staleness"
TEST_START = pd.Timestamp("2015-01-01")
TEST_END = pd.Timestamp("2025-01-01")
FROZEN = pd.Timestamp("2015-01-01")
THREE_YEAR = [pd.Timestamp(f"{y}-01-01") for y in range(2008, 2026, 3)]
HALF_LIFE_DAYS = 365.0
SCHEDULES = ("every", "yearly", "three_year", "frozen")


def refit_date(schedule: str, asof: pd.Timestamp) -> pd.Timestamp:
    if schedule == "every":
        return asof
    if schedule == "yearly":
        return pd.Timestamp(year=asof.year, month=1, day=1)
    if schedule == "three_year":
        return max(d for d in THREE_YEAR if d <= asof)
    if schedule == "frozen":
        return FROZEN
    raise ValueError(schedule)


def multiplier_at(part: pd.DataFrame, row: int, cutoff: pd.Timestamp, config: Config) -> float:
    """Comparable event/GARCH ratio for ``row`` from events closed before ``cutoff``; NaN if none."""
    arrays = {k: part[k].astype(str).to_numpy() for k in ("ticker", "industry", "event_type")}
    arrays["_min"] = config.min_comparable_events
    prior = part["window_end_date"].to_numpy() < np.datetime64(cutoff)
    prior[row] = False
    level, _, mask = _comparable_mask(arrays, prior, row)
    if level < 0:
        return np.nan
    return comparable_stats(part["realized_variance"].to_numpy(dtype=float)[mask],
                            part["garch"].to_numpy(dtype=float)[mask])["event_garch_ratio"]


def run_horizon(part: pd.DataFrame, specs: dict, config: Config) -> pd.DataFrame:
    eligible = eligible_rows(part, specs)
    asof = pd.to_datetime(part["asof_date"])
    end = part["window_end_date"].to_numpy()
    y = part["realized_variance"].to_numpy(dtype=float)
    log_b = np.log(part["B"].to_numpy(dtype=float))
    ratio = y / part["B"].to_numpy(dtype=float)
    tests = np.flatnonzero(eligible & (asof >= TEST_START).to_numpy() & (asof < TEST_END).to_numpy())
    garch = part["garch"].to_numpy(dtype=float)
    records = []
    for schedule in SCHEDULES:
        cache_fit: dict[pd.Timestamp, dict] = {}
        for i in tests:
            stamp = asof.iloc[i]
            cutoff = refit_date(schedule, stamp)
            train = np.flatnonzero(eligible & (end < np.datetime64(cutoff)))
            if len(train) < MIN_TRAIN:
                continue
            k = part["event_garch_ratio"].iloc[i] if schedule == "every" else multiplier_at(part, i, cutoff, config)
            if not np.isfinite(k) or k <= 0:
                continue
            log_b_r = np.log(garch[i] * k)
            if cutoff not in cache_fit:
                fits = {}
                for name, (offset, columns, lam) in specs.items():
                    if name == "har_exp" or name.startswith("doppler_lam") or name == "doppler_energy":
                        continue
                    x = part[columns].to_numpy(dtype=float)[train] if columns else None
                    fits[name] = (fit_qlike_offset(log_b[train], x, y[train], lam), columns)
                cache_fit[cutoff] = fits
            row = {"event_id": part["event_id"].iloc[i], "asof_date": stamp, "schedule": schedule,
                   "horizon_sessions": int(part["horizon_sessions"].iloc[i]), "realized_variance": y[i],
                   "refit_date": cutoff, "B": float(np.exp(log_b_r))}
            for name, (fit, columns) in cache_fit[cutoff].items():
                x = part[columns].to_numpy(dtype=float)[[i]] if columns else None
                row[name] = float(predict_qlike_offset(fit, np.array([log_b_r]), x)[0])
            closed = np.flatnonzero(eligible & (end < np.datetime64(stamp)))
            age = (np.datetime64(stamp) - end[closed]).astype("timedelta64[D]").astype(float)
            w = 0.5 ** (age / HALF_LIFE_DAYS)
            row["ewma"] = float(np.exp(log_b_r) * np.sum(w * ratio[closed]) / np.sum(w))
            records.append(row)
    return pd.DataFrame(records)


def main() -> None:
    started = time.perf_counter()
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    config = Config.from_dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    frame = load_frame(gate)
    specs = model_specs(frame.attrs["z_col"])
    wide = []
    for horizon in HORIZONS:
        part = frame[frame["horizon_sessions"] == horizon].reset_index(drop=True)
        out = run_horizon(part, specs, config)
        print(f"h={horizon}: {len(out)} schedule-event rows ({time.perf_counter() - started:.0f}s)", flush=True)
        wide.append(out)
    wide = pd.concat(wide, ignore_index=True)
    counts = wide.groupby(["horizon_sessions", "event_id"])["schedule"].nunique()
    common = set(counts[counts == len(SCHEDULES)].index)
    keep = [(h, e) in common for h, e in zip(wide["horizon_sessions"], wide["event_id"])]
    wide = wide[keep].reset_index(drop=True)
    models = [m for m in ("B", "calibration", "ewma", "doppler") if m in wide.columns]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUTPUT / "forecasts_wide.csv", index=False)
    score_rows, plan, longs = [], [], []
    for schedule in SCHEDULES:
        sub = wide[wide["schedule"] == schedule]
        long = sub.melt(id_vars=["event_id", "asof_date", "horizon_sessions", "realized_variance"],
                        value_vars=models, var_name="model", value_name="forecast_variance")
        long["qlike"] = qlike_loss(long["forecast_variance"], long["realized_variance"])
        long["cluster"] = pd.to_datetime(long["asof_date"]).dt.to_period("W").astype(str)
        long["model"] = schedule + ":" + long["model"]
        longs.append(long)
        for (h, model), p in long.groupby(["horizon_sessions", "model"]):
            f = p["forecast_variance"].to_numpy()
            r = p["realized_variance"].to_numpy()
            score_rows.append({"schedule": schedule, "horizon_sessions": int(h), "model": model.split(":")[1],
                               "n": len(p), "qlike": float(p["qlike"].mean()),
                               "mean_rv_over_forecast": float(np.mean(r / f)),
                               "mean_forecast_over_mean_rv": float(f.mean() / r.mean())})
        for h in HORIZONS:
            plan += [("F4", f"{schedule}:calibration", f"{schedule}:B", h),
                     ("F4", f"{schedule}:ewma", f"{schedule}:B", h)]
            if "doppler" in models:
                plan += [("F4", f"{schedule}:doppler", f"{schedule}:calibration", h),
                         ("F4", f"{schedule}:doppler", f"{schedule}:ewma", h)]
    all_long = pd.concat(longs, ignore_index=True)
    scores = pd.DataFrame(score_rows)
    contrasts = run_contrasts(all_long, plan)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    contrasts.to_csv(OUTPUT / "contrasts.csv", index=False)
    summary = {"gate_passed": bool(gate["passed"]), "models": models, "schedules": list(SCHEDULES),
               "three_year_refits": [str(d.date()) for d in THREE_YEAR], "frozen_refit": str(FROZEN.date()),
               "half_life_days": HALF_LIFE_DAYS, "min_train_events": MIN_TRAIN, "lambda": LAMBDA,
               "common_events_per_horizon": {str(h): int(sum(1 for k in common if k[0] == h)) for h in HORIZONS},
               "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(contrasts[["model", "benchmark", "horizon_sessions", "n", "mean_delta", "ci_low", "ci_high",
                     "p_value", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(f"wrote {OUTPUT} in {summary['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
