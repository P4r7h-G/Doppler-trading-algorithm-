"""Direct-QLIKE forecasts on the expanding walk-forward (protocol sections 4 and 5, F2 and F3).

    B             event-adjusted GARCH, garch * event_garch_ratio, from the cached panel
    calibration   B * exp(a)                        (closed form exp(a) = mean_train(RV/B))
    energy        B * exp(a + b z_E)                z_E = clock-speed delta_E, 60/20
    doppler       B * exp(a + b z)                  z = the gate-selected delta (only if the gate passed)
    doppler_energy B * exp(a + b1 z + b2 z_E)
    har_exp       exp(b0 + b1 log RV_d + b2 log RV_w + b3 log RV_m)
    har_ols       linear OLS HAR, diagnostic only

(a, b) minimize sum[log v + RV/v] + (lam/2)|b|^2 on standardized regressors, lam = 1
unless named. A forecast needs comparable_level >= 0 and at least 50 training events
whose target window closed before its as-of; every model is scored on the same rows.
Requires outputs/doppler_diagnostics/event_factors.csv and outputs/doppler_montecarlo/gate.json.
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

from doppler_research.adjustment import (  # noqa: E402
    expanding_origins,
    fit_qlike_offset,
    har_coefficients,
    holm,
    paired_bootstrap,
    predict_qlike_offset,
    qlike_loss,
)
from doppler_research.models import FLOOR  # noqa: E402

PANEL_PATH = ROOT / "outputs" / "earnings" / "event_features.csv"
FACTOR_PATH = ROOT / "outputs" / "doppler_diagnostics" / "event_factors.csv"
GATE_PATH = ROOT / "outputs" / "doppler_montecarlo" / "gate.json"
OUTPUT = ROOT / "outputs" / "doppler_qlike"
HORIZONS = (2, 5)
MIN_TRAIN = 50
LAMBDA = 1.0
HAR_FLOOR = 1e-8
HAR_LOG = ["log_rv_d", "log_rv_w", "log_rv_m"]
REPLICATES = 1000
SEED = 17


def selected_column(gate: dict) -> str | None:
    """Event-factor column of the gate-selected variant, e.g. whittle_vol_60_60_mt_raw -> ..._mt__delta."""
    if not gate.get("passed"):
        return None
    variant = gate["selected"]
    config, output = variant.rsplit("_", 1)
    return f"{config}__{'delta' if output == 'raw' else 'delta_thr'}"


def load_frame(gate: dict) -> pd.DataFrame:
    if not PANEL_PATH.exists() or not FACTOR_PATH.exists():
        raise RuntimeError("run the earnings pipeline and scripts/doppler_diagnostics.py first")
    panel = pd.read_csv(PANEL_PATH, parse_dates=["asof_date", "window_end_date"])
    factors = pd.read_csv(FACTOR_PATH).drop(columns=["ticker", "asof_date"])
    frame = panel.merge(factors, on="event_id", how="left", validate="many_to_one")
    frame["B"] = frame["garch"] * frame["event_garch_ratio"]
    for name in ("rv_d", "rv_w", "rv_m"):
        frame[f"log_{name}"] = np.log(np.maximum(frame[name].to_numpy(dtype=float), HAR_FLOOR))
    z_col = selected_column(gate)
    frame.attrs["z_col"] = z_col
    return frame[frame["horizon_sessions"].isin(HORIZONS)].reset_index(drop=True)


def model_specs(z_col: str | None) -> dict[str, tuple[str, list[str], float]]:
    """name -> (offset, regressors, lambda). Offset ``B`` is log B; ``zero`` has none."""
    specs = {"calibration": ("B", [], LAMBDA), "energy": ("B", ["delta_energy"], LAMBDA),
             "har_exp": ("zero", HAR_LOG, LAMBDA)}
    if z_col is not None:
        specs.update({"doppler": ("B", [z_col], LAMBDA), "doppler_lam0.1": ("B", [z_col], 0.1),
                      "doppler_lam10": ("B", [z_col], 10.0),
                      "doppler_energy": ("B", [z_col, "delta_energy"], LAMBDA)})
    return specs


def eligible_rows(frame: pd.DataFrame, specs: dict) -> np.ndarray:
    ok = (frame["comparable_level"].fillna(-1).to_numpy() >= 0) & np.isfinite(frame["B"].to_numpy(dtype=float))
    ok &= frame["B"].to_numpy(dtype=float) > 0
    ok &= np.isfinite(frame["realized_variance"].to_numpy(dtype=float))
    needed = sorted({c for _, cols, _ in specs.values() for c in cols} | {"rv_d", "rv_w", "rv_m"})
    for column in needed:
        ok &= np.isfinite(frame[column].to_numpy(dtype=float))
    return ok


def fit_and_predict(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray, specs: dict,
                    log_b_train: np.ndarray | None = None, log_b_test: np.ndarray | None = None) -> tuple[dict, dict]:
    """Forecasts for ``test`` from fits on ``train``; optional overrides of log B on either side."""
    y = frame["realized_variance"].to_numpy(dtype=float)
    log_b = np.log(frame["B"].to_numpy(dtype=float))
    lb_train = log_b[train] if log_b_train is None else log_b_train
    lb_test = log_b[test] if log_b_test is None else log_b_test
    preds, fits = {"B": np.exp(lb_test)}, {}
    for name, (offset, columns, lam) in specs.items():
        x_train = frame[columns].to_numpy(dtype=float)[train] if columns else None
        x_test = frame[columns].to_numpy(dtype=float)[test] if columns else None
        off_train = lb_train if offset == "B" else np.zeros(len(train))
        off_test = lb_test if offset == "B" else np.zeros(len(test))
        fit = fit_qlike_offset(off_train, x_train, y[train], lam)
        preds[name] = predict_qlike_offset(fit, off_test, x_test)
        fits[name] = fit
    return preds, fits


def run_expanding(frame: pd.DataFrame, specs: dict) -> tuple[pd.DataFrame, dict]:
    """Per-event forecasts for every model, h = 2 and 5, plus fit diagnostics."""
    pieces = []
    diag = {}
    for horizon in HORIZONS:
        part = frame[frame["horizon_sessions"] == horizon].reset_index(drop=True)
        eligible = eligible_rows(part, specs)
        origins = expanding_origins(part["window_end_date"].to_numpy(), part["asof_date"].to_numpy(),
                                    eligible, MIN_TRAIN)
        n = len(part)
        out = {name: np.full(n, np.nan) for name in ["B", *specs, "har_ols"]}
        har_negative = 0
        nonconverged = {name: 0 for name in specs}
        worst_ratio = {name: 0.0 for name in specs}
        coefs = {name: [] for name in specs}
        for train, test in origins:
            preds, fits = fit_and_predict(part, train, test, specs)
            for name, values in preds.items():
                out[name][test] = values
            for name, fit in fits.items():
                nonconverged[name] += int(not fit.converged)
                worst_ratio[name] = max(worst_ratio[name], abs(fit.train_mean_ratio - 1.0))
                coefs[name].append(fit.coef.tolist())
            coef = har_coefficients(part["rv_d"].to_numpy()[train], part["rv_w"].to_numpy()[train],
                                    part["rv_m"].to_numpy()[train], part["realized_variance"].to_numpy()[train])
            raw = (coef[0] + coef[1] * part["rv_d"].to_numpy()[test] + coef[2] * part["rv_w"].to_numpy()[test]
                   + coef[3] * part["rv_m"].to_numpy()[test])
            har_negative += int((raw <= 0).sum())
            out["har_ols"][test] = np.maximum(raw, FLOOR)
        scored = np.isfinite(out["calibration"])
        for name, values in out.items():
            if not np.array_equal(np.isfinite(values), scored):
                raise RuntimeError(f"h={horizon}: {name} is not on the common scored set")
        base = part.loc[scored, ["event_id", "ticker", "asof_date", "horizon_sessions", "realized_variance"]]
        for name, values in out.items():
            piece = base.copy()
            piece["model"] = name
            piece["forecast_variance"] = values[scored]
            pieces.append(piece)
        last = {name: (c[-1] if c else []) for name, c in coefs.items()}
        diag[str(horizon)] = {"scored_events": int(scored.sum()), "origins": len(origins),
                              "har_ols_negative_predictions": har_negative,
                              "nonconverged_fits": nonconverged,
                              "max_abs_train_mean_ratio_minus_1": worst_ratio,
                              "final_standardized_slopes": last}
    long = pd.concat(pieces, ignore_index=True)
    long["qlike"] = qlike_loss(long["forecast_variance"], long["realized_variance"])
    long["cluster"] = pd.to_datetime(long["asof_date"]).dt.to_period("W").astype(str)
    return long, diag


def summarize(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, deciles = [], []
    for (horizon, model), part in long.groupby(["horizon_sessions", "model"], sort=False):
        f = part["forecast_variance"].to_numpy(dtype=float)
        y = part["realized_variance"].to_numpy(dtype=float)
        rows.append({"horizon_sessions": int(horizon), "model": model, "n": int(len(part)),
                     "qlike": float(part["qlike"].mean()), "mean_rv_over_forecast": float(np.mean(y / f)),
                     "mean_forecast_over_mean_rv": float(f.mean() / y.mean())})
        bins = pd.qcut(pd.Series(f).rank(method="first"), 10, labels=False).to_numpy()
        for d in range(10):
            sel = bins == d
            deciles.append({"horizon_sessions": int(horizon), "model": model, "decile": d + 1,
                            "n": int(sel.sum()), "mean_forecast": float(f[sel].mean()),
                            "mean_realized": float(y[sel].mean()),
                            "mean_rv_over_forecast": float(np.mean(y[sel] / f[sel]))})
    return pd.DataFrame(rows), pd.DataFrame(deciles)


def contrast(long: pd.DataFrame, model: str, benchmark: str, horizon: int) -> dict:
    part = long[long["horizon_sessions"] == horizon]
    wide = part.pivot(index="event_id", columns="model", values="qlike")
    clusters = part.drop_duplicates("event_id").set_index("event_id")["cluster"]
    paired = wide[[model, benchmark]].dropna()
    stats = paired_bootstrap(paired[model].to_numpy() - paired[benchmark].to_numpy(),
                             clusters.loc[paired.index].to_numpy(), REPLICATES, SEED)
    return {"model": model, "benchmark": benchmark, "horizon_sessions": horizon, "n": int(len(paired)), **stats}


def run_contrasts(long: pd.DataFrame, plan: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    rows = [{"family": family, **contrast(long, model, benchmark, horizon)}
            for family, model, benchmark, horizon in plan]
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for family, idx in table.groupby("family").groups.items():
        if family == "primary":
            continue
        table.loc[idx, "p_holm"] = holm(table.loc[idx, "p_value"].to_numpy())
    table["interval_below_zero"] = table["ci_high"] < 0
    table["interval_above_zero"] = table["ci_low"] > 0
    return table


def contrast_plan(gate_passed: bool) -> list[tuple[str, str, str, int]]:
    plan = []
    if gate_passed:
        plan.append(("primary", "doppler", "calibration", 5))
        plan += [("F2", "doppler", "calibration", 2), ("F2", "doppler", "B", 2), ("F2", "doppler", "B", 5)]
    for h in HORIZONS:
        plan += [("F2", "calibration", "B", h), ("F2", "energy", "calibration", h)]
        if gate_passed:
            plan.append(("F2", "doppler_energy", "calibration", h))
    for h in HORIZONS:
        plan += [("F3", "har_exp", "B", h), ("F3", "har_exp", "calibration", h)]
    return plan


def plot_calibration(deciles: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in ("B", "calibration", "energy", "doppler", "har_exp") if m in set(deciles["model"])]
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(12, 5))
    for ax, horizon in zip(axes, HORIZONS):
        part = deciles[deciles["horizon_sessions"] == horizon]
        for model in models:
            d = part[part["model"] == model]
            ax.plot(d["decile"], d["mean_rv_over_forecast"], marker="o", label=model)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_title(f"h = {horizon}: mean(RV / forecast) by forecast decile")
        ax.set_xlabel("forecast decile")
        ax.set_yscale("log")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "calibration_deciles.png", dpi=110)
    plt.close(fig)


def main() -> None:
    started = time.perf_counter()
    if not GATE_PATH.exists():
        raise RuntimeError("run scripts/doppler_montecarlo.py first; the gate decides whether delta is used")
    gate = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    frame = load_frame(gate)
    z_col = frame.attrs["z_col"]
    specs = model_specs(z_col)
    print(f"gate passed: {gate['passed']}; delta column: {z_col}", flush=True)
    long, diag = run_expanding(frame, specs)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUTPUT / "forecasts.csv", index=False)
    scores, deciles = summarize(long)
    scores.to_csv(OUTPUT / "scores.csv", index=False)
    deciles.to_csv(OUTPUT / "calibration_deciles.csv", index=False)
    plot_calibration(deciles)
    contrasts = run_contrasts(long, contrast_plan(bool(gate["passed"])))
    contrasts.to_csv(OUTPUT / "contrasts.csv", index=False)
    summary = {"gate": gate, "delta_column": z_col, "min_train_events": MIN_TRAIN, "lambda": LAMBDA,
               "bootstrap": {"replicates": REPLICATES, "seed": SEED, "cluster": "as-of calendar week"},
               "diagnostics": diag, "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(contrasts[["family", "model", "benchmark", "horizon_sessions", "n", "mean_delta", "ci_low", "ci_high",
                     "p_value", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print(json.dumps({h: {k: d[k] for k in ("scored_events", "har_ols_negative_predictions", "nonconverged_fits")}
                      for h, d in diag.items()}, indent=1), flush=True)
    print(f"wrote {OUTPUT} in {summary['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
