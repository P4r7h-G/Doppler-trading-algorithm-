"""Mean-reversion terms, family F5 (protocol addendum 2026-12-19). Exploratory.

    mr_gap = log(mean r^2, last 20) - log(mean r^2, last 250)

measures how far recent volatility sits from the stock's own long-run level.
Models are fitted by direct QLIKE on the expanding walk-forward and scored on
the same rows. For every forecast the in-sample QLIKE of the fit that produced
it is kept, so the out-of-sample minus in-sample gap measures overfitting.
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

from doppler_research.adjustment import (  # noqa: E402
    expanding_origins,
    fit_qlike_offset,
    predict_qlike_offset,
    qlike_loss,
)
from doppler_research.spectral import FEATURES as SPECTRAL  # noqa: E402
from doppler_diagnostics import PANEL_PATH, PRICE_PATH, event_returns  # noqa: E402
from doppler_qlike import GATE_PATH, HORIZONS, LAMBDA, MIN_TRAIN, load_frame, run_contrasts  # noqa: E402

OUTPUT = ROOT / "outputs" / "doppler_reversion"
LONG_RUN = 250
SHORT_RUN = 20
ORIGINAL_12 = ["log_prior_event_mean", "rv20", "volume_z", *SPECTRAL]
EVENT_MR = ["log_prior_event_mean", "log_rv250", "mr_gap", "volume_z"]
SPECS = {
    "calibration": ("B", []),
    "calibration_mr": ("B", ["mr_gap"]),
    "ridge12_qlike": ("zero", ORIGINAL_12),
    "event_mr": ("zero", EVENT_MR),
    "event_mr_doppler": ("zero", EVENT_MR + list(SPECTRAL)),
}
PLAN = [(f"F5", model, bench, h) for h in HORIZONS for model, bench in
        (("calibration_mr", "calibration"), ("event_mr", "ridge12_qlike"),
         ("event_mr_doppler", "event_mr"), ("event_mr", "calibration"))]


def long_run_terms(panel: pd.DataFrame, prices: pd.DataFrame, cache: Path | None = None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_csv(cache)
    rows = []
    for rec, r in event_returns(panel, prices):
        short = float(np.mean(r[-SHORT_RUN:] ** 2))
        long = float(np.mean(r[-LONG_RUN:] ** 2)) if len(r) >= LONG_RUN else np.nan
        rows.append({"event_id": rec.event_id, "log_rv20": np.log(max(short, 1e-18)),
                     "log_rv250": np.log(max(long, 1e-18)) if np.isfinite(long) else np.nan})
    terms = pd.DataFrame(rows)
    terms["mr_gap"] = terms["log_rv20"] - terms["log_rv250"]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        terms.to_csv(cache, index=False)
    return terms


def run_horizon(part: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    needed = sorted({c for _, cols in SPECS.values() for c in cols})
    ok = (part["comparable_level"].fillna(-1).to_numpy() >= 0) & (part["B"].to_numpy(dtype=float) > 0)
    for column in ["B", "realized_variance", *needed]:
        ok &= np.isfinite(part[column].to_numpy(dtype=float))
    origins = expanding_origins(part["window_end_date"].to_numpy(), part["asof_date"].to_numpy(), ok, MIN_TRAIN)
    y = part["realized_variance"].to_numpy(dtype=float)
    log_b = np.log(part["B"].to_numpy(dtype=float))
    n = len(part)
    preds = {name: np.full(n, np.nan) for name in ["B", *SPECS]}
    in_sample = {name: np.full(n, np.nan) for name in ["B", *SPECS]}
    slopes = {name: [] for name in SPECS}
    for train, test in origins:
        preds["B"][test] = np.exp(log_b[test])
        in_sample["B"][test] = float(np.mean(qlike_loss(np.exp(log_b[train]), y[train])))
        for name, (offset, columns) in SPECS.items():
            x = part[columns].to_numpy(dtype=float) if columns else None
            off = log_b if offset == "B" else np.zeros(n)
            fit = fit_qlike_offset(off[train], x[train] if columns else None, y[train], LAMBDA)
            preds[name][test] = predict_qlike_offset(fit, off[test], x[test] if columns else None)
            fitted = predict_qlike_offset(fit, off[train], x[train] if columns else None)
            in_sample[name][test] = float(np.mean(qlike_loss(fitted, y[train])))
            slopes[name].append(dict(zip(columns, (fit.coef / fit.scale).tolist())))
    scored = np.isfinite(preds["calibration"])
    pieces = []
    for name in preds:
        if not np.array_equal(np.isfinite(preds[name]), scored):
            raise RuntimeError(f"{name} is not on the common scored set")
        piece = part.loc[scored, ["event_id", "ticker", "asof_date", "horizon_sessions", "realized_variance"]].copy()
        piece["model"] = name
        piece["forecast_variance"] = preds[name][scored]
        piece["in_sample_qlike"] = in_sample[name][scored]
        pieces.append(piece)
    final = {name: (s[-1] if s else {}) for name, s in slopes.items()}
    phi = [s["mr_gap"] for s in slopes["calibration_mr"]]
    info = {"scored_events": int(scored.sum()), "origins": len(origins),
            "final_unstandardized_slopes": final,
            "calibration_mr_phi": {"first": phi[0], "median": float(np.median(phi)), "last": phi[-1]}}
    return pd.concat(pieces, ignore_index=True), info


def finish_long(long: pd.DataFrame) -> pd.DataFrame:
    long["qlike"] = qlike_loss(long["forecast_variance"], long["realized_variance"])
    long["cluster"] = pd.to_datetime(long["asof_date"]).dt.to_period("W").astype(str)
    return long


def score_table(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (h, model), p in long.groupby(["horizon_sessions", "model"], sort=False):
        f = p["forecast_variance"].to_numpy()
        r = p["realized_variance"].to_numpy()
        rows.append({"horizon_sessions": int(h), "model": model, "n": len(p), "qlike": float(p["qlike"].mean()),
                     "in_sample_qlike": float(p["in_sample_qlike"].mean()),
                     "overfit_gap": float(p["qlike"].mean() - p["in_sample_qlike"].mean()),
                     "mean_rv_over_forecast": float(np.mean(r / f))})
    scores = pd.DataFrame(rows)
    b_gap = scores[scores["model"] == "B"].set_index("horizon_sessions")["overfit_gap"]
    scores["overfit_gap_net_of_B"] = scores["overfit_gap"] - scores["horizon_sessions"].map(b_gap)
    return scores


def main() -> None:
    started = time.perf_counter()
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    panel = pd.read_csv(PANEL_PATH, parse_dates=["asof_date", "window_end_date"])
    prices = pd.read_csv(PRICE_PATH, usecols=["ticker", "date", "close"], parse_dates=["date"])
    terms = long_run_terms(panel, prices, OUTPUT / "reversion_terms.csv")
    frame = load_frame(gate).merge(terms, on="event_id", how="left", validate="many_to_one")
    longs, info = [], {}
    for horizon in HORIZONS:
        part = frame[frame["horizon_sessions"] == horizon].reset_index(drop=True)
        long, info[str(horizon)] = run_horizon(part)
        longs.append(long)
        print(f"h={horizon}: {info[str(horizon)]['scored_events']} events ({time.perf_counter() - started:.0f}s)",
              flush=True)
    long = finish_long(pd.concat(longs, ignore_index=True))
    scores = score_table(long)
    contrasts = run_contrasts(long, PLAN)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUTPUT / "forecasts.csv", index=False)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    contrasts.to_csv(OUTPUT / "contrasts.csv", index=False)
    summary = {"long_run_returns": LONG_RUN, "short_run_returns": SHORT_RUN, "lambda": LAMBDA,
               "min_train_events": MIN_TRAIN, "models": {k: {"offset": v[0], "regressors": v[1]}
                                                         for k, v in SPECS.items()},
               "diagnostics": info, "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(contrasts[["model", "benchmark", "horizon_sessions", "n", "mean_delta", "ci_low", "ci_high",
                     "p_value", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
