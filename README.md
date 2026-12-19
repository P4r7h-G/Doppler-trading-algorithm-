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

Prices are the Kaggle *World Stock Prices* file (`Date, Open, High, Low, Close, Volume, Brand_Name, Ticker, Industry_Tag, Country`). The news file used here is `financial_news_events.csv`: 3,024 rows for 10 company names, dated **2025-02-01 to 2025-08-14**, with columns `Date, Headline, Source, Market_Event, Market_Index, Index_Change_Percent, Trading_Volume, Sentiment, Sector, Impact_Level, Related_Company, News_Url`. There is no ticker and no session.

```bash
doppler-research convert-kaggle --prices data/sources/World-Stock-Prices-Dataset.csv --events data/news/financial_news_events.csv --source "Kaggle World Stock Prices + financial news events; downloaded YYYY-MM-DD" --adjustment split_adjusted --output private_data/kaggle
doppler-research run --prices data/news/prices.csv --events data/news/events.csv --tickers data/news/tickers.csv --config config.kaggle.json --output outputs/kaggle
doppler-research chain --run outputs/kaggle --ticker AAPL --horizon 2
```

`data/news/` is that news file already converted and limited to the four tickers that match the price file. `data/sources/World-Stock-Prices-Dataset.csv` is the Kaggle world-prices download (version 400).

[`config.kaggle.json`](config.kaggle.json) is the example config with `allow_reported_events` set. The price file's history runs through 2025-07-03, so news after that date is skipped for lack of a target window.

The converter:

- **Prices**
  - Keeps the exchange-local calendar date: `2025-07-03 00:00:00-04:00` becomes `2025-07-03`.
  - Uppercases tickers.
  - Writes `tickers.csv` with `Industry_Tag`, `Country`, and `Brand_Name` (`brand`).
  - Keeps only tickers that received at least one converted event, with their full price history. The dropped count is `price_tickers_dropped_without_events`.
- **Rejected price rows** go to `rejected_price_rows.csv` with a reason and source row number. Rejections cover unparseable values, non-positive prices, impossible OHLC ranges, and duplicate ticker-dates. An exact repeat is dropped; conflicting duplicates are both rejected.
- **OHLC rounding repairs.** A high or low within one part per million of the open/close is a rounding artefact of adjusted prices. It is snapped to that value and counted in `conversion_manifest.json`.
- **Events**
  - A `Ticker` or `Symbol` column is used as written. `Related_Company` is matched to `Brand_Name` (lowercase, punctuation removed, a trailing `Inc`/`Corp`/`Ltd`/`Company` dropped), with a fixed alias list for the spellings in this news file (`JP Morgan Chase` to `jpmorgan chase`, `ExxonMobil` to `exxon mobil`, and the other names). A name that matches no brand is rejected as `company_not_in_price_file`. It is not copied onto every ticker.
  - Only Apple, Microsoft, JPMorgan, and Tesla in this news file are in the world-prices download. Samsung, ExxonMobil, Tata Motors, Boeing, Reliance, and Goldman Sachs are rejected.
  - The first row for a ticker on a calendar date is kept. Later rows that day are `same_company_date`, because they share one as-of close and one target window.
  - `Market_Event` becomes `event_type`. `News_Url` becomes `source_url` when it is an http(s) URL. The `Source` publisher name is used only when it is itself a URL.
  - `Headline`, `Market_Index`, `Index_Change_Percent`, `Trading_Volume`, `Sentiment`, `Sector`, and `Impact_Level` are not model inputs. In this file they do not describe the tagged company: headlines, sectors, indexes, and URLs often refer to different things, and the index change is not the company's return.
  - There is no session column, so `session` is `unknown` and the shortest horizon is 2 sessions.
  - Override columns with `--event-columns company=Related_Company,event_type=Market_Event`, and `--price-columns` the same way.
  - A file with neither a ticker nor a company column is market-wide: each event is attached to every ticker, with IDs suffixed `|TICKER`.
  - Every converted event is labelled `confidence=reported`. Nothing in the file shows that the date was known before the as-of close, so the pipeline ignores these events unless `allow_reported_events` is true. The run manifest then records that the results are retrospective, not a prospective test.

`--adjustment split_adjusted` is your attestation that all OHLC fields share one adjusted basis. Kaggle files built from Yahoo Finance are usually both split- and dividend-adjusted. Check the dataset description.

## Reproduce the earnings tests

`data/earnings/` is the walk-forward input: daily prices for the 54 world-prices tickers that appear in the Yahoo earnings calendar, the 3,561 matching earnings rows, and `tickers.csv`. Every event is `event_type=earnings` and `confidence=reported`. Session is `unknown` on 3,511 rows, `after_close` on 49, and `before_open` on 1. Prices run from 2000-01-03 through 2025-07-03.

`data/sources/yahoo-earnings-2005-2025-with-calendar-details.csv` is the calendar before that ticker filter. The world-prices file above is the OHLC source.

```bash
doppler-research run --prices data/earnings/prices.csv --events data/earnings/events.csv --tickers data/earnings/tickers.csv --config config.kaggle.json --output outputs/earnings
python scripts/holdout_decade.py
```

The first command is the expanding walk-forward. The second fits on earnings whose target window closed before 2015-01-01 and scores earnings with an as-of date from 2015-01-01 through 2024-12-31. It reads `outputs/earnings/event_features.csv` and `outputs/earnings/all_forecasts.csv`, so the walk-forward has to be run first. Its tables land in `outputs/earnings_decade_holdout/`. `outputs/` is gitignored; both runs rebuild it locally.

These CSV copies are third-party market data, included so the two tests can be repeated. The MIT licence covers the software only.

**Version 400 is missing most Friday bars from late 2023 onward** (AAPL has 246 days in 2023, 221 in 2024, and 92 in the first half of 2025, against 250, 252, and about 125). For earnings in that period a "2-session" window can span three real sessions, and spectral windows skip days.

### Doppler estimator validation and direct-QLIKE test

The pre-registered protocol is [`docs/DOPPLER_PROTOCOL.md`](docs/DOPPLER_PROTOCOL.md). After the walk-forward above:

```bash
python scripts/doppler_diagnostics.py   # every Doppler estimator on every event; histograms and J_t(s) plots
python scripts/doppler_montecarlo.py    # recovery of known shifts and the pass gate (about 4 minutes on 12 cores)
python scripts/doppler_qlike.py         # direct-QLIKE models, exponential HAR, Holm-adjusted contrasts
python scripts/doppler_staleness.py     # refit schedules and EWMA recalibration, 2015-2024
python scripts/doppler_sealed.py fetch  # yfinance prices for the post-2025-07-03 earnings; overlap check only
python scripts/doppler_sealed.py run    # the sealed test; it refuses to run twice
python scripts/doppler_reversion.py     # exploratory F5: long-run level and mean-reversion gap, with overfitting gaps
python scripts/doppler_newcos.py select # C1: S&P 500 snapshot, eligibility, seeded draw of never-used companies
python scripts/doppler_newcos.py fetch  # C1: yfinance prices for the first 100 usable draws and their calendar events; no scoring
python scripts/doppler_newcos.py run    # C1: F5 models on the new companies only; it refuses to run twice
```

Results land in `outputs/doppler_*`. `doppler_qlike.py` reads the gate from `outputs/doppler_montecarlo/gate.json` and fits a `δ` model only if a variant passed.

## Input contracts

UTF-8 CSVs with ISO `YYYY-MM-DD` dates; blank templates are in [`data/templates`](data/templates).

- **Prices:** `ticker,date,open,high,low,close,volume,adjustment,source`. OHLC must be positive and consistent, and `adjustment` must be `split_adjusted`. Duplicate ticker-dates, missing values and negative volume fail validation.
- **Events:**
  - Columns: `event_id,ticker,announcement_date,session,event_type,source_url,verified_at,confidence`.
  - `session` is `after_close`, `before_open`, `during_session` or `unknown`.
  - `confidence` is `verified`, `reported` or `unverified`. `verified` needs an `http(s)` advance-notice `source_url` and a `verified_at` date before the announcement. `unverified` events are never used.
- **Tickers (optional):** `ticker,industry,country`, and `brand` when the price file has one. Industry is the comparable-event fallback. A blank industry becomes `unknown` and is never pooled. `brand` is only for matching news-file company names.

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
