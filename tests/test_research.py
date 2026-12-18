from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from doppler_research.chain import company_chains, format_chain
from doppler_research.cli import convert_kaggle_files
from doppler_research.garch import conditional_variances, fit_garch
from doppler_research.io import package_three
from doppler_research.models import ALL_MODELS, ridge_predict
from doppler_research.pipeline import (Config, attach_comparables, build_event_panel, forecast_latest,
                                       walk_forward)
from doppler_research.schema import SchemaError, validate_events, validate_prices
from doppler_research.scenarios import calibrated_price_intervals
from doppler_research.scoring import score_forecasts
from doppler_research.spectral import doppler_log_shift, features, snapshot


def synthetic_inputs(days: int = 500):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=days)
    returns = rng.normal(0, 0.012, days)
    close = 100 * np.exp(np.cumsum(returns))
    open_ = close * np.exp(rng.normal(0, 0.003, days))
    high = np.maximum(open_, close) * 1.006
    low = np.minimum(open_, close) * 0.994
    prices = pd.DataFrame({"ticker": "TEST", "date": dates.strftime("%Y-%m-%d"),
                           "open": open_, "high": high, "low": low, "close": close,
                           "volume": rng.integers(100000, 200000, days),
                           "adjustment": "split_adjusted", "source": "synthetic_test"})
    event_dates = dates[130:days-6:18]
    events = pd.DataFrame({"event_id": [f"E{i}" for i in range(len(event_dates))],
                           "ticker": "TEST", "announcement_date": event_dates.strftime("%Y-%m-%d"),
                           "session": "after_close", "event_type": "earnings",
                           "source_url": "https://example.org/synthetic-test-only",
                           "verified_at": (event_dates - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), "confidence": "verified"})
    return prices, events


SMALL = dict(min_train_events=4, min_comparable_events=1, bootstrap_replicates=100, min_interval_events=5)


def test_spectrum_is_causal_and_signed():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 120)
    f = features(r[:100])
    assert 0 <= f["js"] <= np.log(2) + 1e-10
    assert set(f) == {"js", "js_velocity", "js_acceleration", "centroid_log_ratio",
                      "centroid_velocity", "centroid_acceleration", "log_energy_recent",
                      "log_energy_ratio", "high_energy_share"}
    r[100:] = 100
    assert f == features(r[:100])
    # Constant spectra have no directional shift or JS deformation.
    constant = snapshot(np.zeros(80))
    assert constant["js"] == pytest.approx(0)
    assert constant["centroid_log_ratio"] == pytest.approx(0)
    assert doppler_log_shift(np.zeros(80)) == pytest.approx(0)


def test_doppler_log_shift_tracks_a_frequency_scale():
    slow = np.sin(2 * np.pi * 0.08 * np.arange(60))
    fast = np.sin(2 * np.pi * 0.22 * np.arange(60))
    recent_fast = np.sin(2 * np.pi * 0.20 * np.arange(20))
    recent_slow = np.sin(2 * np.pi * 0.08 * np.arange(20))
    assert doppler_log_shift(np.r_[slow, recent_fast]) > 0
    assert doppler_log_shift(np.r_[fast, recent_slow]) < 0


def test_garch_recursion_and_constraints():
    e = np.array([1.0, -2.0, 0.5])
    h = conditional_variances(e, 0.2, 0.1, 0.7)
    assert h[1] == pytest.approx(0.2 + 0.1 * e[0] ** 2 + 0.7 * h[0])
    rng = np.random.default_rng(4)
    fit = fit_garch(rng.normal(0, 0.01, 130), 120)
    assert fit.converged and fit.forecast_variance > 0
    assert fit.alpha >= 0 and fit.beta >= 0 and fit.alpha + fit.beta < 0.9991


def test_garch_horizon_variance_sums_the_recursion():
    fit = fit_garch(np.random.default_rng(5).normal(0, 0.01, 300), 120)
    h1 = fit.forecast_variance
    h2 = (fit.omega + (fit.alpha + fit.beta) * h1 * 10000) / 10000
    h3 = (fit.omega + (fit.alpha + fit.beta) * h2 * 10000) / 10000
    assert fit.horizon_variance(1) == pytest.approx(h1)
    assert fit.horizon_variance(3) == pytest.approx(h1 + h2 + h3)
    with pytest.raises(ValueError):
        fit.horizon_variance(0)


def test_ticker_effects_are_fitted_from_training_rows():
    x = np.zeros((6, 1))
    y = np.array([0.01] * 3 + [0.04] * 3)
    tickers = np.array(["A"] * 3 + ["B"] * 3)
    a = ridge_predict(x, y, np.zeros(1), 0.1, tickers, "A")
    b = ridge_predict(x, y, np.zeros(1), 0.1, tickers, "B")
    assert b > a > 0


def test_schema_rejects_unverified_adjustment_and_unknown_timing():
    p, e = synthetic_inputs(150)
    p.loc[0, "adjustment"] = "unknown"
    with pytest.raises(SchemaError):
        validate_prices(p)
    e.loc[0, "session"] = "unverified_value"
    with pytest.raises(SchemaError):
        validate_events(e)
    e.loc[0, "session"] = "after_close"
    e.loc[0, "confidence"] = "reported"
    e.loc[0, "verified_at"] = ""
    assert pd.isna(validate_events(e).loc[0, "verified_at"])


def test_config_loading_converts_lists_and_rejects_unknown_keys():
    config = Config.from_dict({"horizons_sessions": [2, 5], "allow_reported_events": True})
    assert config.horizons_sessions == (2, 5)
    assert config.eligible_confidence == {"verified", "reported"}
    with pytest.raises(ValueError):
        Config.from_dict({"target": "squared_return"})
    with pytest.raises(ValueError):
        Config(horizons_sessions=(2, 2))
    with pytest.raises(ValueError):
        Config(bootstrap_cluster="fixture")


def test_end_to_end_common_sample_and_no_window_feature_leak():
    p, e = synthetic_inputs()
    config = Config(**SMALL)
    panel, skipped = build_event_panel(p, e, config)
    assert skipped.empty
    assert set(panel.horizon_sessions) == {2, 5}
    first = panel.iloc[0]
    assert first.asof_date == first.announcement_date
    assert first.window_end_date > first.asof_date
    p2 = p.copy()
    p2.loc[p2.date == first.window_end_date.strftime("%Y-%m-%d"), ["open", "high", "low", "close"]] *= 1.5
    panel2, _ = build_event_panel(p2, e, config)
    for col in ("js", "centroid_log_ratio", "rv20", "garch", "volume_z"):
        assert panel2.loc[0, col] == pytest.approx(panel.loc[0, col])
    assert panel2.loc[0, "realized_variance"] != panel.loc[0, "realized_variance"]
    forecasts = walk_forward(panel, config)
    scored, scores, comparisons = score_forecasts(forecasts, 100, 4, "ticker")
    assert scored.event_id.nunique() > 0
    pooled = scores[scores.panel == "pooled"]
    assert pooled.groupby("horizon_sessions").n.nunique().eq(1).all()
    assert set(ALL_MODELS) == set(scored.model)
    assert ((scored.forecast_variance > 0) & np.isfinite(scored.qlike_loss)).all()
    pairs = comparisons[comparisons.panel == "pooled"]
    assert {("event_state_doppler_calibrated", "event_state_doppler")} <= set(zip(pairs.model_a, pairs.model_b))
    assert set(pairs.horizon_sessions) == {2, 5}


def test_realized_variance_target_matches_daily_returns():
    p, e = synthetic_inputs()
    panel, _ = build_event_panel(p, e, Config(**SMALL))
    row = panel[panel.horizon_sessions == 5].iloc[0]
    close = p.set_index(pd.to_datetime(p.date))["close"]
    window = close[(close.index >= row.asof_date) & (close.index <= row.window_end_date)]
    assert len(window) == 6
    r = np.diff(np.log(window.to_numpy()))
    assert row.realized_variance == pytest.approx(np.sum(r ** 2))
    assert row.realized_return == pytest.approx(np.log(window.iloc[-1] / window.iloc[0]))
    assert row.garch > row.garch_one_step


def test_unknown_timing_uses_prior_close_and_two_session_window():
    p, events = synthetic_inputs(200)
    e = events.iloc[[0]].copy()
    e[["session", "confidence", "verified_at"]] = ["unknown", "reported", ""]
    with_verified = pd.concat([e, events.iloc[[1]]], ignore_index=True)
    _, skipped = build_event_panel(p, with_verified, Config(horizons_sessions=(1, 2)))
    assert skipped.reason.tolist() == ["confidence_reported_not_eligible"]
    panel, skipped = build_event_panel(p, e, Config(horizons_sessions=(1, 2), allow_reported_events=True))
    assert skipped.reason.tolist() == ["horizon_shorter_than_timing_uncertainty"]
    dates = pd.to_datetime(p.date)
    event_day = pd.Timestamp(e.announcement_date.iloc[0])
    i = dates[dates == event_day].index[0]
    assert panel.loc[0, "asof_date"] == dates[i - 1]
    assert panel.loc[0, "window_end_date"] == dates[i + 1]
    # A weekend date: the as-of is Friday's close and the window ends two sessions later.
    saturday = dates[dates.dt.dayofweek == 4].iloc[30] + pd.Timedelta(days=1)
    e.loc[:, "announcement_date"] = saturday.strftime("%Y-%m-%d")
    panel, _ = build_event_panel(p, e, Config(horizons_sessions=(2,), allow_reported_events=True))
    assert panel.loc[0, "asof_date"] == saturday - pd.Timedelta(days=1)
    assert panel.loc[0, "window_end_date"] == saturday + pd.Timedelta(days=3)


def test_before_open_alignment_and_strict_advance_notice():
    p, e = synthetic_inputs(170)
    e = e.iloc[[0]].copy()
    e.loc[:, "session"] = "before_open"
    panel, skipped = build_event_panel(p, e, Config(min_garch_returns=120, horizons_sessions=(1, 2)))
    assert skipped.empty
    one = panel[panel.horizon_sessions == 1].iloc[0]
    assert one.window_end_date == one.announcement_date
    assert one.asof_date < one.announcement_date
    e.loc[:, "verified_at"] = e["announcement_date"]
    with pytest.raises(SchemaError):
        validate_events(e)


def test_comparable_fallback_order_and_cutoff():
    d = pd.Timestamp("2024-01-01")
    def row(ticker, industry, asof_days, end_days, y=0.01):
        return {"ticker": ticker, "industry": industry, "event_type": "earnings", "horizon_sessions": 2,
                "asof_date": d + pd.Timedelta(days=asof_days), "window_end_date": d + pd.Timedelta(days=end_days),
                "realized_variance": y, "garch": 0.005}
    rows = [row("A", "tech", 0, 2), row("B", "tech", 5, 7), row("B", "tech", 10, 12),
            row("C", "energy", 15, 17), row("A", "tech", 40, 42),
            row("Z", "tech", 38, 41, y=9.0),  # window still open at the A as-of date
            row("U", "unknown", 40, 42)]
    out = attach_comparables(pd.DataFrame(rows), Config(min_comparable_events=2))
    a, unknown = out.iloc[4], out.iloc[6]
    assert a.comparable_level == 1 and a.comparable_level_keys == "industry+event_type"
    assert a.comparable_events == 3 and a.historical_event_mean == pytest.approx(0.01)
    assert unknown.comparable_level == 2 and unknown.comparable_events == 4
    assert out.iloc[0].comparable_level == -1
    assert a.log_event_garch_ratio == pytest.approx(np.log(2.0))


def test_chain_forecast_does_not_change_when_later_prices_change():
    p, e = synthetic_inputs()
    config = Config(**SMALL)
    panel, skipped = build_event_panel(p, e, config)
    forecasts = walk_forward(panel, config)
    target = sorted(forecasts.event_id.unique(), key=lambda x: int(x[1:]))[3]
    asof = forecasts.loc[forecasts.event_id == target, "asof_date"].iloc[0]
    p2 = p.copy()
    later = pd.to_datetime(p2.date) > asof
    p2.loc[later, ["open", "high", "low", "close"]] *= np.linspace(1.2, 2.0, later.sum())[:, None]
    panel2, _ = build_event_panel(p2, e, config)
    forecasts2 = walk_forward(panel2, config)
    a = forecasts[forecasts.event_id == target].set_index(["horizon_sessions", "model"]).forecast_variance
    b = forecasts2[forecasts2.event_id == target].set_index(["horizon_sessions", "model"]).forecast_variance
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())
    intervals = calibrated_price_intervals(forecasts, 0.0, 5)
    chains = company_chains(panel, skipped, forecasts, intervals, config.range_model)
    chain = chains[chains.ticker == "TEST"]
    assert chain.chain_position.is_monotonic_increasing
    assert chain.chain_position.max() == e.event_id.nunique()
    assert {"forecast", "insufficient_training_events"} <= set(chain.status)
    done = chain[chain.status == "forecast"]
    assert done.close_inside_range.notna().all()
    assert "#1 E0" in format_chain(chains, "TEST", horizon=2)


def test_price_interval_uses_only_earlier_oos_returns():
    dates = pd.bdate_range("2022-01-01", periods=50)
    f = pd.DataFrame({"event_id": [f"E{i}" for i in range(50)], "ticker": "TEST",
                      "model": "garch", "horizon_sessions": 2, "asof_date": dates,
                      "window_end_date": dates + pd.Timedelta(days=1),
                      "realized_return": np.linspace(-0.02, 0.02, 50),
                      "forecast_variance": 0.0001, "asof_close": 100.0})
    first = calibrated_price_intervals(f, 0.0, min_prior=10).iloc[0]
    f.loc[49, "realized_return"] = 10.0
    after = calibrated_price_intervals(f, 0.0, min_prior=10).iloc[0]
    assert first.lower_95_price == pytest.approx(after.lower_95_price)
    assert first.upper_95_price == pytest.approx(after.upper_95_price)
    drifted = calibrated_price_intervals(f, 0.001, min_prior=10).iloc[0]
    assert drifted.horizon_sessions == 2
    assert drifted.lower_95_price < drifted.upper_95_price


def test_latest_after_close_forecast_has_no_price_point_guess():
    p, e = synthetic_inputs()
    last_date = p.date.iloc[-1]
    candidate = pd.DataFrame({"event_id": ["NEXT"], "ticker": ["TEST"],
                              "announcement_date": [last_date], "session": ["after_close"],
                              "event_type": ["earnings"], "source_url": ["https://example.org/synthetic-test-only"],
                              "verified_at": [(pd.Timestamp(last_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
                              "confidence": ["verified"]})
    result, intervals = forecast_latest(p, pd.concat([e, candidate], ignore_index=True), "NEXT",
                                        Config(**SMALL), drift=0.0)
    assert len(result) == len(ALL_MODELS) * 2
    assert (result.forecast_variance > 0).all()
    assert "predicted_price" not in result.columns
    assert set(intervals.horizon_sessions) <= {2, 5}
    assert (intervals.lower_95_price < intervals.upper_95_price).all()


def test_kaggle_conversion(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=4)
    rows = []
    for t, industry in (("aapl", "technology"), ("XOM", "energy")):
        for i, d in enumerate(dates):
            rows.append({"Date": d.strftime("%Y-%m-%d") + " 00:00:00-05:00", "Open": 10.0 + i, "High": 11.0 + i,
                         "Low": 9.0 + i, "Close": 10.5 + i, "Volume": 1000, "Brand_Name": t, "Ticker": t,
                         "Industry_Tag": industry, "Country": "usa", "Dividends": 0, "Stock Splits": 0,
                         "Capital Gains": ""})
    raw = pd.DataFrame(rows)
    raw.loc[1, "High"] = raw.loc[1, "Close"] * (1 - 1e-8)          # rounding below the close
    raw = pd.concat([raw, raw.iloc[[2]]], ignore_index=True)         # exact duplicate
    conflict = raw.iloc[[5]].copy(); conflict["Volume"] = 2000
    bad = raw.iloc[[6]].copy(); bad["Date"] = "2024-02-01 00:00:00-05:00"; bad["Low"] = -1
    raw = pd.concat([raw, conflict, bad], ignore_index=True)
    prices_path = tmp_path / "World-Stock-Prices-Dataset.csv"
    raw.to_csv(prices_path, index=False)
    events_path = tmp_path / "events.csv"
    pd.DataFrame({"Symbol": ["AAPL", "xom", "MSFT", "AAPL"],
                  "Date": ["2024-01-03", "01/04/2024", "2024-01-03", "not a date"],
                  "Event": ["Earnings Call", "Dividend", "Earnings Call", "Earnings Call"],
                  "Time": ["AMC", "", "bmo", "amc"]}).to_csv(events_path, index=False)
    manifest = convert_kaggle_files(prices_path, events_path, tmp_path / "out", "kaggle test", "split_adjusted")
    assert manifest["prices"]["rejected_by_reason"] == {"conflicting_duplicate_ticker_date": 2,
                                                       "exact_duplicate_ticker_date": 1,
                                                       "nonpositive_price_or_negative_volume": 1}
    assert manifest["prices"]["ohlc_rounding_repaired"] == 1
    prices = validate_prices(pd.read_csv(tmp_path / "out" / "prices.csv"))
    assert set(prices.ticker) == {"AAPL", "XOM"}
    assert prices.date.min() == pd.Timestamp("2024-01-02")
    tickers = pd.read_csv(tmp_path / "out" / "tickers.csv")
    assert dict(zip(tickers.ticker, tickers.industry)) == {"AAPL": "technology", "XOM": "energy"}
    events = validate_events(pd.read_csv(tmp_path / "out" / "events.csv"))
    assert list(events.ticker) == ["AAPL", "XOM"]
    assert list(events.session) == ["after_close", "unknown"]
    assert list(events.event_type) == ["earnings_call", "dividend"]
    assert (events.confidence == "reported").all() and events.verified_at.isna().all()
    assert manifest["events"]["rejected_by_reason"] == {"ticker_not_in_price_file": 1, "unparseable_date": 1}
    # A market-wide file (no ticker column) applies each event to every ticker.
    wide_path = tmp_path / "macro.csv"
    pd.DataFrame({"Date": ["2024-01-03"], "Event": ["FOMC Decision"]}).to_csv(wide_path, index=False)
    manifest = convert_kaggle_files(prices_path, wide_path, tmp_path / "out2", "kaggle test", "split_adjusted")
    wide = pd.read_csv(tmp_path / "out2" / "events.csv")
    assert manifest["events"]["market_wide_expanded_to_all_tickers"]
    assert sorted(wide.event_id) == ["KAGGLE-2|AAPL", "KAGGLE-2|XOM"]
    assert json.loads((tmp_path / "out2" / "conversion_manifest.json").read_text())["events"]["event_rows"] == 2


def test_news_company_names_match_brands_and_collapse_same_day(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=3)
    rows = []
    for ticker, brand in (("AAPL", "apple"), ("MSFT", "microsoft"), ("XOM", "exxon mobil"),
                          ("JPM", "jpmorgan chase & co")):
        for i, d in enumerate(dates):
            rows.append({"Date": d.strftime("%Y-%m-%d") + " 00:00:00-05:00", "Open": 10.0 + i, "High": 11.0 + i,
                         "Low": 9.0 + i, "Close": 10.5 + i, "Volume": 1000, "Brand_Name": brand, "Ticker": ticker,
                         "Industry_Tag": "technology", "Country": "usa"})
    prices_path = tmp_path / "prices.csv"
    pd.DataFrame(rows).to_csv(prices_path, index=False)
    events_path = tmp_path / "financial_news_events.csv"
    pd.DataFrame({
        "Date": ["2024-01-03", "2024-01-03", "2024-01-03", "2024-01-03", "2024-01-06"],
        "Headline": ["Nikkei rises", "Apple again", "bank", "chip", "oil"],
        "Source": ["Times of India", "Times of India", "Bloomberg", "Reuters", "FT"],
        "Market_Event": ["Commodity Price Shock", "IPO Launch", "Interest Rate Change", "Geopolitical Event",
                         "Stock Market Crash"],
        "Market_Index": ["DAX", "DAX", "S&P 500", "KOSPI", "FTSE 100"],
        "Index_Change_Percent": [3.52, 1.0, -0.2, 0.4, 0.1],
        "Trading_Volume": [166.45, 10, 20, 30, 40],
        "Sentiment": ["Positive", "Positive", "Neutral", "Negative", "Neutral"],
        "Sector": ["Retail", "Retail", "Agriculture", "Media", "Technology"],
        "Impact_Level": ["High", "Low", "Low", "Medium", "High"],
        "Related_Company": ["Apple Inc.", "Apple Inc.", "JP Morgan Chase", "Samsung Electronics", "ExxonMobil"],
        "News_Url": ["https://example.org/apple", "https://example.org/apple-2", "https://example.org/jpm", "",
                     "https://example.org/xom"],
    }).to_csv(events_path, index=False)
    manifest = convert_kaggle_files(prices_path, events_path, tmp_path / "out", "kaggle test", "split_adjusted")
    events = validate_events(pd.read_csv(tmp_path / "out" / "events.csv"))
    assert list(events.ticker) == ["AAPL", "JPM", "XOM"]
    assert list(events.event_type) == ["commodity_price_shock", "interest_rate_change", "stock_market_crash"]
    assert list(events.session) == ["unknown", "unknown", "unknown"]
    assert list(events.source_url) == ["https://example.org/apple", "https://example.org/jpm", "https://example.org/xom"]
    assert "Index_Change_Percent" not in events.columns
    assert manifest["events"]["rejected_by_reason"] == {"same_company_date": 1, "company_not_in_price_file": 1}
    assert manifest["events"]["company_ticker_matches"] == {
        "Apple Inc.": "AAPL", "JP Morgan Chase": "JPM", "ExxonMobil": "XOM"}
    assert manifest["events"]["market_wide_expanded_to_all_tickers"] is False
    prices = validate_prices(pd.read_csv(tmp_path / "out" / "prices.csv"))
    assert set(prices.ticker) == {"AAPL", "JPM", "XOM"}
    assert manifest["prices"]["price_tickers_dropped_without_events"] == 1
    tickers = pd.read_csv(tmp_path / "out" / "tickers.csv")
    assert set(tickers.brand) == {"apple", "jpmorgan chase & co", "exxon mobil"}


def test_three_data_exports_keep_apple_separate(tmp_path):
    from zipfile import ZipFile

    p, e = synthetic_inputs(170)
    other_p, other_e = p.copy(), e.copy()
    p["ticker"] = "AAPL"
    e["ticker"] = "AAPL"
    other_p["ticker"] = "TEST"
    other_e["ticker"] = "TEST"
    other_e["event_id"] = "OTHER-" + other_e["event_id"]
    prices_path, events_path = tmp_path / "prices.csv", tmp_path / "events.csv"
    pd.concat([p, other_p]).to_csv(prices_path, index=False)
    pd.concat([e, other_e]).to_csv(events_path, index=False)
    made = package_three(prices_path, events_path, tmp_path / "packages")
    assert len(made) == 3
    with ZipFile(made[0]) as z:
        assert set(pd.read_csv(z.open("events.csv")).ticker) == {"AAPL"}
    with ZipFile(made[1]) as z:
        assert set(pd.read_csv(z.open("prices.csv")).ticker) == {"AAPL"}
    with ZipFile(made[2]) as z:
        assert set(pd.read_csv(z.open("prices.csv")).ticker) == {"TEST"}
        assert set(pd.read_csv(z.open("events.csv")).ticker) == {"TEST"}
