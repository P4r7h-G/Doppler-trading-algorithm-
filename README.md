# Doppler vs GARCH stock event volatility research

Point-in-time research on how much a stock's price moves after a market event. Before each event, the package computes daily spectral ("Doppler") features of recent returns, fits a Gaussian GARCH(1,1), and looks up how earlier comparable events played out. A ridge regression turns those inputs into a forecast of **realized variance over the next few trading sessions**. A calibrated **price range** is built from that forecast. Every model is scored against what actually happened, on the same out-of-sample events.

Events are processed as a **chain per company**. For a company with three events, the first forecast uses only prices before the first event. Once that event's window has closed, its outcome joins the training pool. The second event's spectral features then already include the first event's reaction, and so on.

**What it does not do.** It does not forecast direction or a point price. Spectral power is unchanged if every return is sign-flipped, and no model here is trained on signed returns. A price range uses an explicit drift assumption, zero by default.

**Current evidence status.** The repository contains synthetic data only. Results from your own data are exploratory until they are checked on events or companies that were not used during development. The archived report and tables under [`research/prior_unverified`](research/prior_unverified) are kept for traceability only. This code does not reproduce them; do not cite them as its outcomes. The three ZIPs in [`data/packages`](data/packages) are zero-row schema placeholders.

## Quick start

Requires Python 3.10+. On Windows PowerShell, create and activate an environment with `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On macOS/Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

```bash
python -m pip install -e ".[test,dashboard]"
python -m pytest -q
python scripts/make_synthetic_demo.py
doppler-research run --prices examples/synthetic/prices.csv --events examples/synthetic/events.csv --tickers examples/synthetic/tickers.csv --config examples/synthetic/config.json --output outputs/synthetic
doppler-research chain --run outputs/synthetic --ticker DDD
doppler-research forecast-next --prices examples/synthetic/prices.csv --events examples/synthetic/events_with_next.csv --tickers examples/synthetic/tickers.csv --config examples/synthetic/config.json --event-id AAA-NEXT --output outputs/synthetic_next
streamlit run src/doppler_research/dashboard.py
```

The synthetic data has six companies in two industries, with **planted** event reactions. Its scores show that the pipeline runs end to end and say nothing about real markets. The dashboard runs locally, and uploads stay in that process. Docker: `docker build -t doppler-garch .` then `docker run --rm -p 8501:8501 doppler-garch`, and visit `http://localhost:8501`.

## Using the Kaggle datasets

The adapter targets the Kaggle *World Stock Prices* layout (`Date, Open, High, Low, Close, Volume, Brand_Name, Ticker, Industry_Tag, Country, ...`) and a 2024 market-event file.

```bash
doppler-research convert-kaggle --prices World-Stock-Prices-Dataset.csv --events market_events_2024.csv --source "Kaggle World Stock Prices + 2024 events; downloaded YYYY-MM-DD" --adjustment split_adjusted --output private_data/kaggle
doppler-research run --prices private_data/kaggle/prices.csv --events private_data/kaggle/events.csv --tickers private_data/kaggle/tickers.csv --config my_config.json --output outputs/kaggle
doppler-research chain --run outputs/kaggle --ticker AAPL --horizon 2
```

`my_config.json` is a copy of [`config.example.json`](config.example.json) with `"allow_reported_events": true`.

The converter:

- **Prices**
  - Keeps the exchange-local calendar date: `2024-01-02 00:00:00-05:00` becomes `2024-01-02`.
  - Uppercases tickers.
  - Writes `tickers.csv` with each ticker's `Industry_Tag` and `Country`.
- **Rejected price rows** go to `rejected_price_rows.csv` with a reason and source row number. Rejections cover unparseable values, non-positive prices, impossible OHLC ranges, and duplicate ticker-dates. An exact repeat is dropped; conflicting duplicates are both rejected.
- **OHLC rounding repairs.** A high or low within one part per million of the open/close is a rounding artefact of adjusted prices. It is snapped to that value and counted in `conversion_manifest.json`.
- **Events**
  - Columns are recognized by common names (`Ticker`/`Symbol`, `Date`/`Event_Date`, `Event`/`Event_Type`/`Category`, `Time`/`Session`). Override them with `--event-columns date=MyDate,event_type=MyType`, and `--price-columns` works the same way.
  - Timing words such as `AMC`/`BMO` map to `after_close`/`before_open`. Anything else becomes `unknown`.
  - Event types are normalized to lowercase slugs.
  - Events for tickers missing from the price file are rejected and listed.
  - A file with **no ticker column** is treated as market-wide: each event is attached to every ticker in the price file, with IDs suffixed `|TICKER`.
  - Every converted event is labelled `confidence=reported`. The Kaggle file does not show that its dates and sessions were known in advance, so the pipeline ignores these events unless `allow_reported_events` is true. The run manifest then records that the results are retrospective, not a prospective test.

`--adjustment split_adjusted` is your attestation that all OHLC fields share one adjusted basis. Kaggle files built from Yahoo Finance are usually both split- and dividend-adjusted. Check the dataset description.

## Input contracts

UTF-8 CSVs with ISO `YYYY-MM-DD` dates; blank templates are in [`data/templates`](data/templates).

- **Prices:** `ticker,date,open,high,low,close,volume,adjustment,source`. OHLC must be positive and consistent, and `adjustment` must be `split_adjusted`. Duplicate ticker-dates, missing values and negative volume fail validation.
- **Events:**
  - Columns: `event_id,ticker,announcement_date,session,event_type,source_url,verified_at,confidence`.
  - `session` is `after_close`, `before_open`, `during_session` or `unknown`.
  - `confidence` is `verified`, `reported` or `unverified`. `verified` needs an `http(s)` advance-notice `source_url` and a `verified_at` date before the announcement. `unverified` events are never used.
- **Tickers (optional):** `ticker,industry,country`. Used for the industry level of the comparable-event fallback. A blank industry becomes `unknown` and is never pooled.

Convert a NASDAQ-format download with `convert-nasdaq --input FILE --ticker AAPL --source "..." --adjustment split_adjusted --output FILE`. `package-data` writes the AAPL/other-company ZIPs described in [`data/packages`](data/packages). **Review your market-data and event-source redistribution rights before sharing populated files.** The MIT licence covers the software, not third-party data.

## Method

### Timing and horizons

The **as-of close** is the last close known before the news:

| `session` | As-of close | Shortest horizon |
| --- | --- | --- |
| `after_close` | the announcement day's close (must be a trading day) | 1 |
| `before_open`, `during_session` | the last close before the announcement date | 1 |
| `unknown` | the last close before the announcement date | 2 |

With unknown timing the reaction can land on the event day or the next session, so a 2-session window is the shortest one that contains it either way. Shorter horizons are skipped with a reason. Weekend or holiday dates work for every session except `after_close`.

For each horizon `h` in `horizons_sessions` (default 2 and 5 sessions), the targets are:

```text
realized_variance = sum of squared daily close-to-close log returns over the h sessions after the as-of close   <- forecast target
realized_return   = log(close at as-of + h / as-of close)                                                     <- used for price ranges
```

### Features at the as-of close

All windows end at the as-of close:

- **Doppler features.** The Doppler label is an analogy, not physics. They use the last 80 daily log returns:
  - The baseline spectrum comes from the 60 older returns, indices `[-80:-20]`, and the recent spectrum from the last 20, indices `[-20:]`.
  - Each window is demeaned, Hann-tapered and Fourier-transformed. Its nonzero-frequency power is interpolated onto a fixed 32-point grid from `1/60` to `0.5` cycles per session, then normalized.
  - `js` is the Jensen–Shannon divergence between the two spectra. `centroid_log_ratio` is the log ratio of their power-weighted mean frequencies.
  - `js_velocity`/`js_acceleration` and `centroid_velocity`/`centroid_acceleration` are first and second one-session differences, using 82 returns in total.
  - `log_energy_recent`, `log_energy_ratio` and `high_energy_share` cover power level and the high-frequency band.
- **State:** `rv20`, the mean squared return over 20 sessions, and `volume_z`, the log-volume z-score over 60 sessions.
- **GARCH(1,1):**
  - Fitted by Gaussian quasi maximum likelihood on the last `garch_window_returns` (default 1000) returns.
  - The horizon forecast is the **sum of the next `h` conditional variances**: `h_1 = omega + alpha e_T^2 + beta h_T`, then `h_k = omega + (alpha+beta) h_(k-1)`.
  - Parameters are exported per event.
- **Comparable events** are earlier events whose whole target window closed before this as-of date, at the same horizon.
  - The first level with at least `min_comparable_events` events is used: (1) same ticker and event type; (2) same industry and event type; (3) same event type across all companies. The level used is recorded as `comparable_level`/`comparable_level_keys`.
  - `log_prior_event_mean` is the log mean realized variance of those events.
  - `log_event_garch_ratio` is the log mean of their realized/GARCH ratios.

`sessions_since_prior_event` and `prior_event_in_spectral_window` flag events whose 80-session spectral window already contains the company's previous event.

### Models

| Model | Forecast |
| --- | --- |
| `garch` | horizon-summed GARCH |
| `historical_event_mean` / `_median` | mean / median realized variance of the comparable events |
| `event_adjusted_garch` | `garch` x the comparable events' mean realized/GARCH ratio |
| `state_only` | ridge on `rv20`, `volume_z` |
| `doppler_only` | ridge on the 9 Doppler features |
| `doppler_state` | ridge on state + Doppler |
| `event_state` | ridge on `log_prior_event_mean` + state |
| `event_state_doppler` | ridge on event + state + Doppler |
| `event_state_doppler_calibrated` | `event_state_doppler` plus `log_event_garch_ratio` |

How the ridge models are fitted:

- They fit `log(realized_variance)`, with a fixed penalty `ridge_alpha` (default 10) and ticker fixed effects. One reference ticker is absorbed by the intercept.
- Centring and scaling are computed from the training rows only.
- Each event and horizon is forecast from earlier events at the same horizon whose target windows closed before its as-of date. At least `min_train_events` such events are required.
- There is no random split and no future normalization.

**Learning from forecast errors.** The walk-forward refits on every newly finished event, so later forecasts already learn from earlier ones. There is no separate per-company correction factor. With a handful of events per company it would mostly fit noise in single squared returns. Instead, `event_state_doppler_calibrated` gets one pooled calibration feature, which the ridge penalty shrinks toward zero if it does not help, and it is scored head-to-head against `event_state_doppler`.

### Price ranges

For each model and horizon:

```text
range = as-of close x exp(drift*h + q x sqrt(forecast variance))
```

`q` is the 2.5% and 97.5% empirical quantiles of standardized returns `(R - drift*h)/sqrt(forecast)`. They come from at least `min_interval_events` (default 40) **earlier** out-of-sample events, pooled across companies. Events without that much history get no range. `drift` is `--drift-log-return` per session, default `0.0`. It is an assumption, not a learned direction. Coverage is not guaranteed, so check `close_inside_range` in the chain output.

## Outputs of `run`

| File | Contents |
| --- | --- |
| `company_chains.csv` | One row per company x event x horizon, in chain order. Before the event: as-of close, state, Doppler features, GARCH, comparable level. Forecast: `forecast_<model>` for every model, plus the `range_model` price range. After: realized variance, return, end close, `close_inside_range`, `qlike_<model>`. Each row has a `status`: `forecast`, `forecast_no_range_yet`, `insufficient_training_events`, `no_comparable_history` or `excluded:<reason>`. |
| `event_features.csv` | The full panel: every feature, GARCH parameter, target and comparable statistic per event x horizon. |
| `all_forecasts.csv` | Every walk-forward forecast. |
| `per_event_forecasts.csv` | The common sample: within each horizon, events forecast by every model, with QLIKE, absolute and squared errors. |
| `common_sample_scores.csv` | Pooled and per-ticker QLIKE, MAE, RMSE and bias by horizon. |
| `bootstrap_comparisons.csv` | Paired QLIKE differences with cluster-bootstrap intervals (`calendar_week` by default; `ticker` or `calendar_quarter` are options). |
| `price_scenarios.csv` | Price ranges for every model. |
| `skipped_events.csv` | Every exclusion with its reason, per event or per horizon. |
| `run_manifest.json` | Input SHA-256s, full config, drift, environment, event-confidence counts and timing note. |

`doppler-research chain --run DIR --ticker T [--horizon H] [--model M]` prints one company's chain from `company_chains.csv`. `forecast-next` forecasts an event whose as-of close is the latest close in the price file, so nothing realized can leak. It writes variance forecasts for each horizon, and price ranges when enough calibration history exists.

QLIKE is `log(forecast) + realized/forecast`; lower is better, and negative values are normal. Within a horizon all models are scored on the same events. Do not compare QLIKE levels across horizons.

## Configuration

[`config.example.json`](config.example.json) lists every setting; unknown keys are rejected. Settings: `min_train_events`, `min_garch_returns`, `garch_window_returns`, `min_comparable_events`, `ridge_alpha`, `horizons_sessions`, `allow_reported_events`, `range_model`, `min_interval_events`, `bootstrap_replicates`, `bootstrap_cluster`, `seed`. Freeze them before looking at results.

## Limitations

- **Daily data only.** Information from the hours, minutes or seconds before an event cannot be studied. Daily 20/60-session spectra are coarse, and the stronger form of the hypothesis is intraday.
- **Few events per company.** A single year of events gives roughly four per company and few independent time clusters, so bootstrap intervals are wide and exploratory. The comparable-event fallback pools across companies to start chains earlier. That trades company specificity for sample size, and the level used is always recorded.
- **Unverified timing.** Kaggle event dates and sessions are not shown to be known in advance. Unknown sessions are handled with a 2-session window, but a misdated event still contaminates both features and targets.
- **Market-wide events.** When expanded to every ticker, these produce cross-sectionally dependent rows, which the bootstrap treats as one cluster only when they share a calendar week.
- **Noisy targets.** Squared returns are noisy measures of latent variance, and GARCH does not know an event is coming. A model can improve QLIKE and worsen MAE or RMSE.
