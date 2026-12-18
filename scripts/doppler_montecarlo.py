"""Monte Carlo recovery test and pass gate for the Doppler factor (protocol section 3).

Every estimator runs on the same simulated draws. For each replicate the
random numbers are shared across recent-window lengths 20, 40 and 60; the path
for recent length n_r has 60 baseline days and the change point at day 60, and
a variant with baseline n_b uses its last n_b + n_r days.

Writes outputs/doppler_montecarlo/{cells.csv, gate.csv, gate.json, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doppler_research.spectral import (  # noqa: E402
    JSGRID_WINDOWS,
    LR_CRITICAL,
    PROFILE_DROP,
    SERIES,
    TAPERS,
    WINDOWS,
    doppler_factor,
    doppler_whittle,
    variant_name,
    whittle_setup,
)

PANEL_PATH = ROOT / "outputs" / "earnings" / "event_features.csv"
OUTPUT = ROOT / "outputs" / "doppler_montecarlo"
SEED = 20261218
REPLICATES = 2000
BASE_DAYS = 60
RECENT_LENGTHS = (20, 40, 60)
SHIFTS = (0.75, 1.25, 1.75)
SD = 0.02
OSC_PEAK = 0.10
OSC_DAMPING = 0.05
VOL_DECAYS = (3.0, 20.0)
VOL_COMPONENT_SD = 0.4
GARCH_BURN = 500
NULLS = ("white", "garch", "varstep", "jump", "osc_1.00", "vol_1.00")
GATE = {"boundary_below": 0.05, "abs_bias_below": 0.05, "size_low": 0.025, "size_high": 0.10}
# Settings the protocol leaves open, fixed here before the first run.
IMPLEMENTATION = {
    "jump_sign": "random, +/- with probability 1/2",
    "osc_stationary_sd": SD,
    "vol_log_sigma_components": {"decay_days": list(VOL_DECAYS), "stationary_sd_each": VOL_COMPONENT_SD,
                                 "level": f"log({SD})"},
    "garch_burn_in": GARCH_BURN,
    "random_numbers": "np.random.default_rng([seed, scenario index, replicate]); shared across recent lengths",
}


def scenarios() -> list[tuple[str, float]]:
    cells = [("white", 1.0), ("garch", 1.0), ("varstep", 1.0), ("jump", 1.0), ("osc", 1.0), ("vol", 1.0)]
    cells += [("osc", s) for s in SHIFTS] + [("vol", s) for s in SHIFTS]
    return cells


def cell_name(kind: str, scale: float) -> str:
    return f"{kind}_{scale:.2f}" if kind in ("osc", "vol") else kind


def simulate(kind: str, scale: float, rng: np.random.Generator, garch: dict) -> dict[int, np.ndarray]:
    """One replicate: a path of 60 + n_r returns for each recent length n_r."""
    longest = BASE_DAYS + max(RECENT_LENGTHS)
    if kind == "white":
        z = rng.normal(size=longest) * SD
        return {n: z[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    if kind == "varstep":
        z = rng.normal(size=longest) * SD
        z[BASE_DAYS:] *= 2.0
        return {n: z[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    if kind == "jump":
        z = rng.normal(size=longest) * SD
        where = BASE_DAYS - 20 + int(rng.integers(0, 20))
        z[where] += rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 8.0) * SD
        return {n: z[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    if kind == "garch":
        omega, alpha, beta = garch["omega_pct2"], garch["alpha"], garch["beta"]
        eps = rng.normal(size=GARCH_BURN + longest)
        h = omega / max(1.0 - alpha - beta, 1e-6)
        out = np.empty(GARCH_BURN + longest)
        for t in range(len(out)):
            out[t] = np.sqrt(h) * eps[t]
            h = omega + alpha * out[t] ** 2 + beta * h
        z = out[GARCH_BURN:] / 100.0
        return {n: z[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    steps = np.r_[np.ones(BASE_DAYS), np.full(max(RECENT_LENGTHS), scale)]
    if kind == "osc":
        noise = rng.normal(size=(2, longest + 1))
        rate = complex(-OSC_DAMPING, 2 * np.pi * OSC_PEAK)
        z = complex(*(rng.normal(size=2) * SD))
        path = np.empty(longest)
        for t in range(longest):
            dt = steps[t]
            keep = np.exp(rate * dt)
            sd = SD * np.sqrt(1.0 - np.exp(-2 * OSC_DAMPING * dt))
            z = keep * z + sd * complex(noise[0, t], noise[1, t])
            path[t] = z.real
        return {n: path[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    if kind == "vol":
        eps = rng.normal(size=longest)
        noise = rng.normal(size=(len(VOL_DECAYS), longest))
        state = rng.normal(size=len(VOL_DECAYS)) * VOL_COMPONENT_SD
        path = np.empty(longest)
        for t in range(longest):
            dt = steps[t]
            for j, decay in enumerate(VOL_DECAYS):
                keep = np.exp(-dt / decay)
                state[j] = keep * state[j] + VOL_COMPONENT_SD * np.sqrt(1 - keep ** 2) * noise[j, t]
            path[t] = np.sqrt(dt) * SD * np.exp(state.sum()) * eps[t]
        return {n: path[: BASE_DAYS + n] for n in RECENT_LENGTHS}
    raise ValueError(kind)


def run_cell(args: tuple[int, str, float, dict]) -> list[dict]:
    index, kind, scale, garch = args
    truth = float(np.log(scale))
    configs = [(s, nb, nr, t) for s in SERIES for nb, nr in WINDOWS for t in TAPERS]
    records = {variant_name(*c): {"raw": [], "thr": [], "boundary": [], "reject": [], "cover": [], "weak": []}
               for c in configs}
    js = {f"jsgrid_ret_{nb}_{nr}": [] for nb, nr in JSGRID_WINDOWS}
    for rep in range(REPLICATES):
        rng = np.random.default_rng([SEED, index, rep])
        paths = simulate(kind, scale, rng, garch)
        for series, nb, nr, taper in configs:
            x = paths[nr][-(nb + nr):]
            setup = whittle_setup(x, series, nb, nr, taper)
            fit = doppler_whittle(x, series, nb, nr, taper, setup=setup)
            at_truth = float(setup.profile(np.array([truth]))[0])
            best = float(setup.profile(np.array([fit["delta"]]))[0])
            rec = records[variant_name(series, nb, nr, taper)]
            rec["raw"].append(fit["delta"])
            rec["thr"].append(fit["delta_thr"])
            rec["boundary"].append(fit["boundary"])
            rec["reject"].append(fit["lr"] > LR_CRITICAL)
            rec["cover"].append(at_truth - best <= PROFILE_DROP + 1e-12)
            rec["weak"].append(fit["weak_id"])
        for nb, nr in JSGRID_WINDOWS:
            js[f"jsgrid_ret_{nb}_{nr}"].append(doppler_factor(paths[nr][-(nb + nr):], nb, nr)["delta"])
    cell = cell_name(kind, scale)
    rows = []
    for name, rec in records.items():
        series = name.split("_")[1]
        for output in ("raw", "thr"):
            d = np.asarray(rec[output], dtype=float)
            rows.append({"cell": cell, "process": kind, "scale": scale, "true_delta": truth,
                         "variant": f"{name}_{output}", "config": name, "series": series, "output": output,
                         "mean_delta": float(d.mean()), "bias": float(d.mean() - truth),
                         "mse": float(np.mean((d - truth) ** 2)), "sd": float(d.std()),
                         "boundary_rate": float(np.mean(rec["boundary"])),
                         "lr_reject_rate": float(np.mean(rec["reject"])),
                         "coverage": float(np.mean(rec["cover"])), "weak_id_rate": float(np.mean(rec["weak"])),
                         "replicates": REPLICATES})
    for name, values in js.items():
        d = np.asarray(values, dtype=float)
        rows.append({"cell": cell, "process": kind, "scale": scale, "true_delta": truth, "variant": name,
                     "config": name, "series": "ret", "output": "raw", "mean_delta": float(d.mean()),
                     "bias": float(d.mean() - truth), "mse": float(np.mean((d - truth) ** 2)), "sd": float(d.std()),
                     "boundary_rate": float(np.mean(np.abs(np.abs(d) - np.log(2.0)) < 1e-9)),
                     "lr_reject_rate": np.nan, "coverage": np.nan, "weak_id_rate": np.nan,
                     "replicates": REPLICATES})
    return rows


def apply_gate(cells: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for variant, part in cells.groupby("variant", sort=False):
        if variant.startswith("jsgrid"):
            continue
        series = part["series"].iloc[0]
        output = part["output"].iloc[0]
        nulls = part[part["cell"].isin(NULLS)]
        own = part[(part["process"] == ("osc" if series == "ret" else "vol")) & (part["scale"] != 1.0)]
        failures = []
        for rec in nulls.itertuples(index=False):
            if rec.boundary_rate >= GATE["boundary_below"]:
                failures.append(f"{rec.cell}: boundary {rec.boundary_rate:.3f}")
            if abs(rec.mean_delta) >= GATE["abs_bias_below"]:
                failures.append(f"{rec.cell}: mean delta {rec.mean_delta:+.3f}")
            if output == "raw" and not GATE["size_low"] <= rec.lr_reject_rate <= GATE["size_high"]:
                failures.append(f"{rec.cell}: LR size {rec.lr_reject_rate:.3f}")
        for rec in own.itertuples(index=False):
            if abs(rec.bias) >= GATE["abs_bias_below"]:
                failures.append(f"{rec.cell}: bias {rec.bias:+.3f}")
        rows.append({"variant": variant, "series": series, "output": output, "passes": not failures,
                     "n_failures": len(failures), "null_mse": float(nulls["mse"].mean()),
                     "max_null_boundary": float(nulls["boundary_rate"].max()),
                     "max_null_abs_mean": float(nulls["mean_delta"].abs().max()),
                     "null_lr_size_range": (f"{nulls['lr_reject_rate'].min():.3f}-{nulls['lr_reject_rate'].max():.3f}"
                                            if output == "raw" else ""),
                     "max_own_shift_abs_bias": float(own["bias"].abs().max()),
                     "failures": "; ".join(failures)})
    table = pd.DataFrame(rows).sort_values(["passes", "n_failures", "null_mse"], ascending=[False, True, True])
    passing = table[table["passes"]]
    if passing.empty:
        decision = {"passed": False, "selected": None,
                    "result": "No variant passes. The Doppler factor cannot be measured reliably from these daily "
                              "windows; no delta forecast model is fitted (protocol section 3)."}
    else:
        best = passing.sort_values("null_mse").iloc[0]
        decision = {"passed": True, "selected": best["variant"], "null_mse": float(best["null_mse"]),
                    "n_passing": int(len(passing)), "passing": passing["variant"].tolist()}
    return table, decision


def main() -> None:
    started = time.perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL_PATH, usecols=["event_id", "garch_omega_pct2", "garch_alpha", "garch_beta"])
    params = panel.drop_duplicates("event_id")
    garch = {"omega_pct2": float(params["garch_omega_pct2"].median()),
             "alpha": float(params["garch_alpha"].median()), "beta": float(params["garch_beta"].median())}
    print(f"GARCH null at panel medians: {garch}", flush=True)
    jobs = [(i, kind, scale, garch) for i, (kind, scale) in enumerate(scenarios())]
    rows = []
    with ProcessPoolExecutor(max_workers=min(len(jobs), 12)) as pool:
        for result in pool.map(run_cell, jobs):
            rows.extend(result)
            print(f"  done {result[0]['cell']} ({time.perf_counter() - started:.0f}s)", flush=True)
    cells = pd.DataFrame(rows)
    cells.to_csv(OUTPUT / "cells.csv", index=False)
    table, decision = apply_gate(cells)
    table.to_csv(OUTPUT / "gate.csv", index=False)
    (OUTPUT / "gate.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    manifest = {"seed": SEED, "replicates": REPLICATES, "nulls": list(NULLS), "shifts": list(SHIFTS),
                "gate": GATE, "garch_median_parameters": garch, "implementation": IMPLEMENTATION,
                "elapsed_seconds": time.perf_counter() - started}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    show = table[["variant", "passes", "n_failures", "null_mse", "max_null_boundary", "max_null_abs_mean",
                  "null_lr_size_range", "max_own_shift_abs_bias"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    print(json.dumps(decision, indent=2), flush=True)
    print(f"wrote {OUTPUT} in {manifest['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
