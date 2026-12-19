"""Doppler scale, retransformation, and walk-forward leakage tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from doppler_research.adjustment import (
    expanding_origins,
    fit_qlike_offset,
    har_coefficients,
    har_predict,
    holm,
    paired_bootstrap,
    predict_qlike_offset,
    partial_pool_slope,
    partial_pool_weight,
    ridge_slope_standardized,
    variance_components,
)
from doppler_research.models import (
    FLOOR,
    adjust_baseline,
    fit_baseline_residual,
    fit_log_target,
    predict_mu,
    retransform,
    ridge_predict,
)
from doppler_research.spectral import (
    DOPPLER_SCALES,
    ENERGY_FEATURES,
    FEATURES,
    SHAPE_FEATURES,
    WHITTLE_LOG_BOUNDS,
    doppler_factor,
    doppler_whittle,
    energy_ratio,
    taper_periodogram,
    whittle_setup,
)
from doppler_research.earnings_calendar import calendar_events

DATA = Path(__file__).resolve().parents[1] / "data"


def _oracle_ridge(train_x, train_y, test_x, alpha, train_tickers=None, test_ticker=None):
    """The pre-refactor ridge, kept here so the shared implementation cannot drift."""
    x = np.asarray(train_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    z = np.asarray(test_x, dtype=float)
    if train_tickers is not None:
        t = np.asarray(train_tickers, dtype=str)
        categories = sorted(set(t))[1:]
        if categories:
            x = np.column_stack([x, *[(t == category).astype(float) for category in categories]])
            z = np.r_[z, [float(test_ticker == category) for category in categories]]
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    xs = (x - mean) / scale
    zs = (z - mean) / scale
    target = np.log(np.maximum(y, FLOOR))
    intercept = float(target.mean())
    coef = np.linalg.solve(xs.T @ xs + alpha * np.eye(x.shape[1]), xs.T @ (target - intercept))
    return float(np.exp(np.clip(intercept + zs @ coef, -23, 2)))


def test_spectral_groups_and_scale_grid():
    assert set(ENERGY_FEATURES).isdisjoint(SHAPE_FEATURES)
    assert set(ENERGY_FEATURES) | set(SHAPE_FEATURES) == set(FEATURES)
    assert len(DOPPLER_SCALES) >= 41
    assert DOPPLER_SCALES[0] == pytest.approx(0.5)
    assert DOPPLER_SCALES[-1] == pytest.approx(2.0)
    assert DOPPLER_SCALES[len(DOPPLER_SCALES) // 2] == pytest.approx(1.0)


def test_doppler_factor_recovers_a_doubled_frequency():
    frequency = 0.10
    baseline = np.sin(2 * np.pi * frequency * np.arange(60))
    twice = np.concatenate([baseline, np.sin(2 * np.pi * (2 * frequency) * np.arange(20))])
    same = np.sin(2 * np.pi * frequency * np.arange(80))
    half = np.concatenate([baseline, np.sin(2 * np.pi * (0.5 * frequency) * np.arange(20))])
    fast = doppler_factor(twice)
    unchanged = doppler_factor(same)
    slower = doppler_factor(half)
    flat = doppler_factor(np.zeros(80))
    assert fast["delta"] == pytest.approx(np.log(2), abs=0.05)
    assert fast["scale"] == pytest.approx(2.0, abs=0.05)
    assert fast["delta"] > 0
    assert abs(unchanged["delta"]) < 0.12
    assert slower["delta"] < 0
    assert flat["delta"] == pytest.approx(0.0)
    assert flat["distance"] == pytest.approx(0.0)
    assert 0 <= fast["distance"] <= np.log(2) + 1e-8
    assert "delta" not in __import__("doppler_research.spectral", fromlist=["features"]).features(
        np.concatenate([twice, np.zeros(2)])
    )


def test_prices_after_asof_do_not_change_doppler_factor():
    rng = np.random.default_rng(11)
    shocks = rng.normal(0, 0.01, 180)
    shocks[90:110] = 0.02 * np.sin(2 * np.pi * 0.2 * np.arange(20))
    close = 50 * np.exp(np.cumsum(shocks))
    asof = 120
    known = np.diff(np.log(close[: asof + 1]))
    base = doppler_factor(known)
    later = close.copy()
    later[asof + 1 :] = later[asof] * np.exp(np.linspace(0.05, 1.5, len(close) - asof - 1))
    again = doppler_factor(np.diff(np.log(later[: asof + 1])))
    assert again == base
    edited = known.copy()
    edited[-5] += 0.25
    moved = doppler_factor(edited)
    assert moved["delta"] != pytest.approx(base["delta"]) or moved["distance"] != pytest.approx(base["distance"])


def test_jsgrid_piles_up_at_two_on_white_noise_and_whittle_does_not():
    rng = np.random.default_rng(5)
    paths = rng.normal(0, 0.02, size=(200, 80))
    old = np.array([doppler_factor(p)["delta"] for p in paths])
    new = [doppler_whittle(p, "ret", 60, 20, "mt") for p in paths]
    upper = np.array([d["delta"] > WHITTLE_LOG_BOUNDS[1] - 1e-3 for d in new])
    assert old.mean() > 0.2
    assert np.mean(np.isclose(old, np.log(2.0))) > 0.15
    assert upper.mean() < 0.5 * np.mean(np.isclose(old, np.log(2.0)))
    assert np.mean([d["boundary"] for d in new]) < np.mean(np.isclose(old, np.log(2.0)))


def test_whittle_recovers_a_known_peak_shift_with_positive_curvature():
    rng = np.random.default_rng(6)
    frequency, scale = 0.10, 1.5
    base = np.sin(2 * np.pi * frequency * np.arange(60)) + 0.3 * rng.normal(size=60)
    recent = np.sin(2 * np.pi * scale * frequency * np.arange(60) + 1.0) + 0.3 * rng.normal(size=60)
    out = doppler_whittle(np.concatenate([base, recent]), "ret", 60, 60, "mt")
    assert out["delta"] == pytest.approx(np.log(scale), abs=0.1)
    assert out["curvature"] > 0
    assert out["ci_low"] <= out["delta"] <= out["ci_high"]
    assert out["lr"] > 3.841 and out["delta_thr"] == out["delta"]
    assert not out["boundary"] and not out["weak_id"]
    flat = doppler_whittle(np.zeros(80), "ret", 60, 20, "hann")
    assert flat["degenerate"] and flat["delta"] == 0.0 and flat["weak_id"]


def test_whittle_never_assigns_zero_power_and_uses_fixed_ordinates():
    rng = np.random.default_rng(7)
    x = rng.normal(size=80)
    freq, power = taper_periodogram(x[-20:], "hann")
    assert freq == pytest.approx(np.arange(1, 10) / 20)
    assert (power > 0).all()
    setup = whittle_setup(x, "vol", 60, 20, "mt")
    assert setup.weight == 3.0
    assert setup.recent_freq.size == 9
    values = setup.profile(np.linspace(*WHITTLE_LOG_BOUNDS, 41))
    assert np.isfinite(values).all()
    # Stretching past the baseline grid folds and holds the end values instead of zeroing.
    assert np.isfinite(setup.profile(np.array([np.log(4.0), np.log(0.25)]))).all()


def test_energy_ratio_is_the_log_variance_ratio():
    base = np.full(60, 0.01)
    recent = np.full(20, 0.02)
    assert energy_ratio(np.concatenate([base, recent])) == pytest.approx(np.log(4.0))
    assert energy_ratio(np.concatenate([np.ones(5), base, recent])) == pytest.approx(np.log(4.0))


def test_retransformation_uses_training_residuals_only():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 2))
    log_y = -6 + x @ np.array([0.2, -0.1]) + rng.normal(0, 0.5, 40)
    y = np.exp(log_y)
    fit = fit_log_target(x[:-1], np.log(y[:-1]), 10.0)
    assert len(fit.residuals) == len(x) - 1
    assert fit.smear == pytest.approx(np.mean(np.exp(fit.residuals)))
    assert fit.residual_variance == pytest.approx(np.mean(fit.residuals ** 2))
    y_leaked = y.copy()
    y_leaked[-1] = y[-1] * 1000
    leaked = fit_log_target(x, np.log(y_leaked), 10.0)
    assert leaked.smear != pytest.approx(fit.smear)
    mu = predict_mu(fit, x[-1])
    raw = retransform(mu, fit.residual_variance, fit.smear, "exp")
    smeared = retransform(mu, fit.residual_variance, fit.smear, "smearing")
    lognormal = retransform(mu, fit.residual_variance, fit.smear, "lognormal")
    assert smeared == pytest.approx(fit.smear * raw)
    clipped = np.clip(mu, -23, 2)
    assert lognormal == pytest.approx(np.exp(clipped + 0.5 * fit.residual_variance))
    assert ridge_predict(x[:-1], y[:-1], x[-1], 10.0) == pytest.approx(raw[0])
    # Changing the held-out outcome does not change a fit that never saw it.
    refit = fit_log_target(x[:-1], np.log(y_leaked[:-1]), 10.0)
    assert refit.smear == pytest.approx(fit.smear)


def test_ridge_matches_original_formula_and_unseen_ticker_is_the_reference():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(24, 2))
    tickers = np.array(["AAA"] * 8 + ["MMM"] * 8 + ["ZZZ"] * 8)
    y = np.exp(-5 + 0.1 * x[:, 0] + np.where(tickers == "ZZZ", 0.8, np.where(tickers == "MMM", -0.3, 0.0)))
    row = np.array([0.2, -0.4])
    for ticker in ("AAA", "MMM", "ZZZ", "000", "NEW"):
        assert ridge_predict(x, y, row, 10.0, tickers, ticker) == pytest.approx(
            _oracle_ridge(x, y, row, 10.0, tickers, ticker))
    reference = ridge_predict(x, y, row, 10.0, tickers, "AAA")
    other = ridge_predict(x, y, row, 10.0, tickers, "ZZZ")
    unseen = ridge_predict(x, y, row, 10.0, tickers, "000")
    assert unseen == pytest.approx(reference)
    assert unseen != pytest.approx(other)
    no_dummy = fit_baseline_residual(x, y, np.full(len(y), 0.01), 10.0)
    assert no_dummy.categories == ()


def test_baseline_adjustment_multiplies_the_baseline_and_ignores_tickers():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 1))
    baseline = np.full(30, 0.02)
    y = baseline * np.exp(0.4 * x[:, 0] + rng.normal(0, 0.1, 30))
    fit = fit_baseline_residual(x, y, baseline, 10.0)
    test_x = np.array([[0.5], [-0.2]])
    test_base = np.array([0.03, 0.01])
    got = adjust_baseline(fit, test_x, test_base, "exp")
    factor = retransform(predict_mu(fit, test_x), fit.residual_variance, fit.smear, "exp")
    assert got == pytest.approx(test_base * factor)


def test_open_window_cannot_train_a_later_forecast():
    asof = np.array(["2020-01-01", "2020-01-20", "2020-03-01"], dtype="datetime64[ns]")
    end = np.array(["2020-02-01", "2020-01-25", "2020-03-10"], dtype="datetime64[ns]")
    origins = expanding_origins(end, asof, np.array([True, True, True]), min_train=1)
    assert len(origins) == 1
    train, test = origins[0]
    assert list(test) == [2]
    assert set(train.tolist()) == {0, 1}
    early = expanding_origins(
        np.array(["2020-01-10", "2020-01-25"], dtype="datetime64[ns]"),
        np.array(["2020-01-01", "2020-01-20"], dtype="datetime64[ns]"),
        np.array([True, True]),
        min_train=1,
    )
    assert list(early[0][0]) == [0]
    assert list(early[0][1]) == [1]
    shared = expanding_origins(
        np.array(["2020-03-10", "2020-03-12", "2020-01-10"], dtype="datetime64[ns]"),
        np.array(["2020-03-01", "2020-03-01", "2020-01-01"], dtype="datetime64[ns]"),
        np.array([True, False, True]),
        min_train=1,
    )
    assert list(shared[0][0]) == [2]
    assert list(shared[0][1]) == [0]


def test_partial_pool_weight_and_company_slope_keep_pooled_units():
    assert partial_pool_weight(7) == 0.0
    assert partial_pool_weight(8) == pytest.approx(0.5)
    assert partial_pool_weight(24) == pytest.approx(24 / 32)
    assert partial_pool_slope(8, 1.0, 0.2) == pytest.approx(0.6)
    assert partial_pool_slope(7, 5.0, 0.2) == pytest.approx(0.2)
    z = np.array([0.0, 0.5, 1.0, 1.5])
    target = 1.0 + 0.2 * z
    intercept, slope = ridge_slope_standardized(z, target, alpha=0.0)
    assert slope == pytest.approx(0.2)
    assert intercept == pytest.approx(target.mean())
    assert intercept + slope * (2.0 - z.mean()) == pytest.approx(1.0 + 0.4)
    _, shrunk = ridge_slope_standardized(z, target, alpha=10.0)
    assert abs(shrunk) < abs(slope)


def test_har_is_linear_floored_and_ignores_later_returns():
    rng = np.random.default_rng(4)
    rv_d = rng.uniform(0.01, 0.03, 40)
    rv_w = rng.uniform(0.01, 0.03, 40)
    rv_m = rng.uniform(0.01, 0.03, 40)
    coef = np.array([0.001, 1.5, -0.2, 0.4])
    y = coef[0] + coef[1] * rv_d + coef[2] * rv_w + coef[3] * rv_m
    assert har_coefficients(rv_d, rv_w, rv_m, y) == pytest.approx(coef)
    assert har_predict(np.array([0.0, -1.0, 0.0, 0.0]), np.array([1.0]), np.array([0.0]), np.array([0.0]))[0] == FLOOR
    returns = np.sqrt(np.arange(1, 23, dtype=float))
    components = variance_components(returns)
    assert components["rv_d"] == pytest.approx(22)
    assert components["rv_w"] == pytest.approx(np.mean(np.arange(18, 23)))
    assert components["rv_m"] == pytest.approx(np.mean(np.arange(1, 23)))
    longer = np.concatenate([returns, np.array([8.0])])
    assert variance_components(longer[: len(returns)]) == pytest.approx(components)


def test_paired_bootstrap_is_reproducible():
    delta = np.array([1.0, 1.0, 3.0])
    clusters = np.array(["a", "a", "b"])
    first = paired_bootstrap(delta, clusters, replicates=200, seed=17)
    second = paired_bootstrap(delta, clusters, replicates=200, seed=17)
    assert first["mean_delta"] == pytest.approx(5 / 3)
    assert first["ci_low"] == second["ci_low"]
    assert first["ci_high"] == second["ci_high"]
    assert first["n_clusters"] == 2
    assert first["ci_low"] < first["mean_delta"] < first["ci_high"]
    assert first["p_value"] == pytest.approx(0.0)
    mixed = paired_bootstrap(np.array([-1.0, 1.0, -0.5, 0.5]), np.array(["a", "b", "c", "d"]), 500, 17)
    assert 0.2 < mixed["p_value"] <= 1.0


def test_holm_matches_hand_computation():
    assert holm(np.array([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    assert holm(np.array([0.5, 0.9])) == pytest.approx([1.0, 1.0])


def _qlike_data(seed=8, n=400):
    rng = np.random.default_rng(seed)
    base = np.exp(rng.normal(-7, 0.5, n))
    x = rng.normal(size=(n, 2))
    truth = base * np.exp(0.3 + 0.4 * x[:, 0])
    realized = truth * rng.gamma(2.0, 0.5, n)
    return base, x, realized


def test_calibration_only_matches_the_closed_form():
    base, _, realized = _qlike_data()
    fit = fit_qlike_offset(np.log(base), None, realized, lam=1.0)
    assert fit.converged
    assert np.exp(fit.intercept) == pytest.approx(np.mean(realized / base), rel=1e-9)
    assert fit.train_mean_ratio == pytest.approx(1.0, abs=1e-9)
    forecast = predict_qlike_offset(fit, np.log(base[:3]), None)
    assert forecast == pytest.approx(base[:3] * np.mean(realized / base))


def test_qlike_fit_meets_its_first_order_condition_and_beats_nearby_points():
    from scipy.optimize import minimize

    base, x, realized = _qlike_data()
    lam = 1.0
    fit = fit_qlike_offset(np.log(base), x, realized, lam)
    assert fit.converged and fit.iterations < 30
    v = predict_qlike_offset(fit, np.log(base), x)
    assert np.mean(realized / v) == pytest.approx(1.0, abs=1e-8)
    assert fit.coef[0] > 0.2 and abs(fit.coef[1]) < 0.1
    z = (x - x.mean(axis=0)) / x.std(axis=0)

    def objective(t):
        eta = np.log(base) + t[0] + z @ t[1:]
        return np.sum(eta + realized * np.exp(-eta)) + 0.5 * lam * np.sum(t[1:] ** 2)

    best = minimize(objective, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    assert np.r_[fit.intercept, fit.coef] == pytest.approx(best.x, abs=1e-4)
    stronger = fit_qlike_offset(np.log(base), x, realized, 1000.0)
    assert abs(stronger.coef[0]) < abs(fit.coef[0])
    assert stronger.train_mean_ratio == pytest.approx(1.0, abs=1e-8)


def test_calendar_conversion_reproduces_earnings_events():
    calendar = pd.read_csv(DATA / "sources" / "yahoo-earnings-2005-2025-with-calendar-details.csv")
    old = pd.read_csv(DATA / "earnings" / "events.csv")
    rebuilt = calendar_events(calendar, old["ticker"].unique())
    key = ["ticker", "announcement_date", "session"]
    assert len(rebuilt) == len(old)
    pd.testing.assert_frame_equal(rebuilt[key].sort_values(key).reset_index(drop=True),
                                  old[key].sort_values(key).reset_index(drop=True))
    reported = calendar_events(calendar, old["ticker"].unique(), require_reported=True)
    assert len(reported) == len(old) - 1
