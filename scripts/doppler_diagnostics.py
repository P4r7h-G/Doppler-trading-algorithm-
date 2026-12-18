"""Doppler estimator diagnostics on the real earnings panel (protocol section 2).

For every panel event, every protocol estimator is computed from the returns
through the as-of close: 16 Whittle configurations (raw and thresholded), the
old Jensen-Shannon grid at three window layouts, the clock-speed measure
delta_E, and the HAR variance components. Writes

    outputs/doppler_diagnostics/event_factors.csv   one row per event
    outputs/doppler_diagnostics/variant_summary.csv boundary rates, LR rejection, interval widths
    outputs/doppler_diagnostics/delta_histograms.png
    outputs/doppler_diagnostics/objective_profiles.png  J_t(s) for 12 events
    outputs/doppler_diagnostics/summary.json        clock-speed correlations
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

from doppler_research.adjustment import variance_components  # noqa: E402
from doppler_research.spectral import (  # noqa: E402
    JSGRID_WINDOWS,
    LR_CRITICAL,
    PROFILE_DROP,
    SERIES,
    TAPERS,
    WHITTLE_GRID,
    WHITTLE_LOG_BOUNDS,
    WINDOWS,
    all_variants,
    variant_name,
    whittle_setup,
)

PANEL_PATH = ROOT / "outputs" / "earnings" / "event_features.csv"
PRICE_PATH = ROOT / "data" / "earnings" / "prices.csv"
OUTPUT = ROOT / "outputs" / "doppler_diagnostics"
CACHE_VERSION = "whittle-v1"


def event_returns(panel: pd.DataFrame, prices: pd.DataFrame):
    """Yield (event row, returns through the as-of close) for each unique panel event."""
    events = panel.drop_duplicates("event_id").sort_values(["ticker", "asof_date"])
    groups = {t: g.sort_values("date").reset_index(drop=True) for t, g in prices.groupby("ticker", sort=False)}
    for ticker, part in events.groupby("ticker", sort=False):
        g = groups[ticker]
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        log_close = np.log(g["close"].to_numpy(dtype=float))
        for rec in part.itertuples(index=False):
            i = int(np.searchsorted(dates, np.datetime64(rec.asof_date, "ns")))
            if i >= len(dates) or dates[i] != np.datetime64(rec.asof_date, "ns"):
                raise RuntimeError(f"{rec.event_id}: as-of {rec.asof_date} is not a price date")
            yield rec, np.diff(log_close[: i + 1])


def compute_event_factors(panel: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    started = time.perf_counter()
    for n, (rec, returns) in enumerate(event_returns(panel, prices), start=1):
        if len(returns) < 80 or not np.isfinite(returns[-80:]).all():
            raise RuntimeError(f"{rec.event_id} has fewer than 80 finite returns through its as-of")
        rows.append({"event_id": rec.event_id, "ticker": rec.ticker, "asof_date": rec.asof_date,
                     "n_returns": len(returns), **all_variants(returns), **variance_components(returns)})
        if n % 500 == 0:
            print(f"  {n} events, {time.perf_counter() - started:.0f}s", flush=True)
    return pd.DataFrame(rows)


def load_event_factors(panel: pd.DataFrame) -> pd.DataFrame:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = OUTPUT / "event_factors.csv"
    meta_path = OUTPUT / "event_factors_meta.json"
    needed = set(panel["event_id"])
    if cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == CACHE_VERSION:
            cached = pd.read_csv(cache, parse_dates=["asof_date"])
            if needed <= set(cached["event_id"]):
                print(f"reusing {cache}", flush=True)
                return cached
    print("computing every Doppler variant for every panel event", flush=True)
    prices = pd.read_csv(PRICE_PATH, usecols=["ticker", "date", "close"], parse_dates=["date"])
    factors = compute_event_factors(panel, prices)
    factors.to_csv(cache, index=False)
    meta_path.write_text(json.dumps({"version": CACHE_VERSION, "n_events": int(len(factors))}, indent=2),
                         encoding="utf-8")
    return factors


def whittle_configs() -> list[tuple[str, int, int, str]]:
    return [(s, nb, nr, t) for s in SERIES for nb, nr in WINDOWS for t in TAPERS]


def variant_summary(factors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for series, nb, nr, taper in whittle_configs():
        name = variant_name(series, nb, nr, taper)
        ok = factors[f"{name}__delta"].notna()
        f = factors[ok]
        raw = f[f"{name}__delta"].to_numpy(dtype=float)
        thr = f[f"{name}__delta_thr"].to_numpy(dtype=float)
        width = (f[f"{name}__ci_high"] - f[f"{name}__ci_low"]).to_numpy(dtype=float)
        common = {"n": int(ok.sum()), "boundary_rate": float(f[f"{name}__boundary"].astype(bool).mean()),
                  "weak_id_rate": float(f[f"{name}__weak_id"].astype(bool).mean()),
                  "lr_reject_rate": float((f[f"{name}__lr"] > LR_CRITICAL).mean()),
                  "median_ci_width": float(np.median(width)),
                  "median_curvature": float(np.nanmedian(f[f"{name}__curvature"]))}
        for output, values in (("raw", raw), ("thr", thr)):
            rows.append({"variant": f"{name}_{output}", "series": series, "n_base": nb, "n_recent": nr,
                         "taper": taper, "output": output, "mean_delta": float(values.mean()),
                         "median_delta": float(np.median(values)), "sd_delta": float(values.std()),
                         "fraction_zero": float(np.mean(values == 0.0)), **common})
    for nb, nr in JSGRID_WINDOWS:
        values = factors[f"jsgrid_ret_{nb}_{nr}__delta"].dropna().to_numpy(dtype=float)
        rows.append({"variant": f"jsgrid_ret_{nb}_{nr}", "series": "ret", "n_base": nb, "n_recent": nr,
                     "taper": "hann", "output": "raw", "mean_delta": float(values.mean()),
                     "median_delta": float(np.median(values)), "sd_delta": float(values.std()),
                     "fraction_zero": float(np.mean(values == 0.0)), "n": int(len(values)),
                     "boundary_rate": float(np.mean(np.abs(np.abs(values) - np.log(2.0)) < 1e-9)),
                     "weak_id_rate": np.nan, "lr_reject_rate": np.nan, "median_ci_width": np.nan,
                     "median_curvature": np.nan})
    return pd.DataFrame(rows)


def clock_speed(factors: pd.DataFrame) -> dict:
    out = {}
    energy = factors["delta_energy"]
    for series, nb, nr, taper in whittle_configs():
        name = variant_name(series, nb, nr, taper)
        both = pd.concat([energy, factors[f"{name}__delta"]], axis=1).dropna()
        out[name] = {"pearson": float(both.corr().iloc[0, 1]),
                     "spearman": float(both.corr(method="spearman").iloc[0, 1]), "n": int(len(both))}
    return out


def plot_histograms(factors: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = whittle_configs()
    fig, axes = plt.subplots(4, 5, figsize=(20, 14))
    bins = np.linspace(WHITTLE_LOG_BOUNDS[0], WHITTLE_LOG_BOUNDS[1], 49)
    for ax, (series, nb, nr, taper) in zip(axes.flat, configs):
        name = variant_name(series, nb, nr, taper)
        values = factors[f"{name}__delta"].dropna()
        rate = factors[f"{name}__boundary"].dropna().astype(bool).mean()
        ax.hist(values, bins=bins, color="tab:blue" if series == "ret" else "tab:orange")
        ax.set_title(f"{series} {nb}/{nr} {taper}\nboundary {rate:.1%}", fontsize=9)
    for ax, (nb, nr) in zip(list(axes.flat)[len(configs):], JSGRID_WINDOWS):
        values = factors[f"jsgrid_ret_{nb}_{nr}__delta"].dropna()
        rate = np.mean(np.abs(np.abs(values) - np.log(2.0)) < 1e-9)
        ax.hist(values, bins=np.linspace(-0.75, 0.75, 42), color="tab:gray")
        ax.set_title(f"old jsgrid ret {nb}/{nr}\nat s=0.5 or 2: {rate:.1%}", fontsize=9)
    ax = list(axes.flat)[len(configs) + len(JSGRID_WINDOWS)]
    ax.hist(factors["delta_energy"].dropna(), bins=60, color="tab:green")
    ax.set_title("clock-speed delta_E (60/20)", fontsize=9)
    for ax in axes.flat:
        ax.tick_params(labelsize=7)
        ax.set_xlabel("delta = log s", fontsize=7)
    fig.suptitle("Doppler factor across 3.4k earnings as-of dates, by estimator", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT / "delta_histograms.png", dpi=110)
    plt.close(fig)


def pick_events(factors: pd.DataFrame, name: str) -> list[tuple[str, str]]:
    """Twelve events for one variant: 3 boundary, 3 high-curvature interior, 3 low-curvature, 3 typical."""
    f = factors.dropna(subset=[f"{name}__delta"]).sort_values("event_id").reset_index(drop=True)
    boundary = f[f[f"{name}__boundary"].astype(bool)]
    interior = f[~f[f"{name}__boundary"].astype(bool) & f[f"{name}__curvature"].notna()]
    by_curv = interior.sort_values(f"{name}__curvature")
    typical = interior.iloc[(interior[f"{name}__curvature"] - interior[f"{name}__curvature"].median()).abs().argsort()]
    chosen: list[tuple[str, str]] = []
    for label, part in (("boundary", boundary.head(3)), ("high curvature", by_curv.tail(3)),
                        ("low curvature", by_curv.head(3)), ("median curvature", typical.head(3))):
        chosen.extend((rec, label) for rec in part["event_id"])
    return chosen


def plot_profiles(factors: pd.DataFrame, panel: pd.DataFrame) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prices = pd.read_csv(PRICE_PATH, usecols=["ticker", "date", "close"], parse_dates=["date"])
    reference = variant_name("ret", 60, 20, "hann")
    picks = pick_events(factors, reference)
    wanted = {event_id for event_id, _ in picks}
    returns = {rec.event_id: r for rec, r in event_returns(panel[panel["event_id"].isin(wanted)], prices)}
    fig, axes = plt.subplots(3, 4, figsize=(18, 11))
    record = []
    for ax, (event_id, label) in zip(axes.flat, picks):
        r = returns[event_id]
        for (series, nb, nr, taper), style in ((("ret", 60, 20, "hann"), "-"), (("ret", 60, 60, "mt"), "--"),
                                                (("vol", 60, 60, "mt"), ":")):
            values = whittle_setup(r, series, nb, nr, taper).profile(WHITTLE_GRID)
            ax.plot(np.exp(WHITTLE_GRID), values - values.min(), style, label=f"{series} {nb}/{nr} {taper}")
        ax.axhline(PROFILE_DROP, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_ylim(0, max(8.0, PROFILE_DROP * 2))
        row = factors.loc[factors["event_id"] == event_id].iloc[0]
        ax.set_title(f"{row['ticker']} {pd.Timestamp(row['asof_date']).date()} ({label})\n"
                     f"ret 60/20 hann: s={np.exp(row[f'{reference}__delta']):.2f}, "
                     f"LR={row[f'{reference}__lr']:.1f}", fontsize=9)
        ax.set_xlabel("s", fontsize=8)
        ax.set_ylabel("J(s) - min", fontsize=8)
        record.append({"event_id": event_id, "ticker": row["ticker"], "asof_date": str(row["asof_date"]),
                       "group": label, "delta": float(row[f"{reference}__delta"]),
                       "curvature": float(row[f"{reference}__curvature"]), "lr": float(row[f"{reference}__lr"])})
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Whittle objective J_t(s) for 12 earnings events; gray line is the 95% profile cut (1.92)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT / "objective_profiles.png", dpi=110)
    plt.close(fig)
    return record


def main() -> None:
    started = time.perf_counter()
    if not PANEL_PATH.exists():
        raise RuntimeError(f"missing cached panel {PANEL_PATH}; build outputs/earnings first")
    panel = pd.read_csv(PANEL_PATH, parse_dates=["asof_date", "window_end_date"])
    factors = load_event_factors(panel)
    summary_table = variant_summary(factors)
    summary_table.to_csv(OUTPUT / "variant_summary.csv", index=False)
    plot_histograms(factors)
    profiles = plot_profiles(factors, panel)
    summary = {
        "n_events": int(len(factors)),
        "n_events_with_120_returns": int(factors[f"{variant_name('ret', 60, 60, 'hann')}__delta"].notna().sum()),
        "clock_speed_correlation_with_delta_energy": clock_speed(factors),
        "profile_events": profiles,
        "note": "Real-data diagnostics only; validity is decided by the Monte Carlo gate, not by these rates.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    show = summary_table[["variant", "n", "mean_delta", "sd_delta", "boundary_rate", "weak_id_rate",
                          "lr_reject_rate", "median_ci_width"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    print(json.dumps({k: v["pearson"] for k, v in summary["clock_speed_correlation_with_delta_energy"].items()},
                     indent=1))
    print(f"wrote {OUTPUT} in {summary['elapsed_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
