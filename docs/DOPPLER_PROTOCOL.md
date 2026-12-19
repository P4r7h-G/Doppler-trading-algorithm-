# Doppler factor protocol

Written before the Monte Carlo study and before any direct-QLIKE score was computed. Later results may not change anything in this file. A deviation is recorded as a dated note at the end, with the reason.

## 1. Physical model

A Doppler shift is a change of clock. The observed signal is the source signal run at a different speed, `x_recent(t) = x_base(s t)`, so every frequency moves by the same factor, `f -> s f`. The Doppler factor is `δ = log s`. `δ > 0` means the recent window runs faster (higher frequencies).

The market analogue is a change in the speed of the trading clock (business time, Clark 1973). Two consequences are used:

- For returns that are close to white noise, a faster clock raises variance per day by about `s` and leaves the normalized spectral shape flat. A shape-based `δ` is then not identified, and a clock change cannot be told apart from a volatility change.
- A shape-based `δ` is identified only when the spectrum has a characteristic frequency (a peak or a knee). The absolute-return series `|r|`, which carries volatility clustering, is the candidate input.

## 2. Estimators

Old estimator, kept as a reference: `jsgrid`. Jensen–Shannon distance on the 32-point grid from 1/60 to 1/2 with zero fill below each window's first Fourier frequency, minimized over `geomspace(0.5, 2, 41)`.

New estimator: `whittle`. Inputs and settings:

- **Series.** `ret`: daily log returns. `vol`: absolute daily log returns, demeaned within each window.
- **Windows (baseline/recent).** 60/20 (the current layout), 20/20, 40/40, 60/60. The recent window is the last `n_r` returns through the as-of close; the baseline is the `n_b` returns before it.
- **Taper.** `hann`: a single Hann taper, with the baseline estimate smoothed by a 3-point moving average across frequency. `mt`: DPSS multitaper with `NW = 2` and `K = 3` tapers, averaged, no extra smoothing.
- **Recent ordinates.** The recent periodogram `I(f_k)` at the recent window's own Fourier frequencies `f_k = k/n_r`, `k = 1, ..., floor((n_r - 1)/2)`. DC and Nyquist are excluded. The ordinate set does not depend on `s`.
- **Stretched baseline.** `S_s(f) = S_base(f/s)`. `S_base` is the baseline estimate at `j/n_b`, `j = 1, ..., floor((n_b - 1)/2)`, interpolated linearly in log power. It is held constant below the first and above the last baseline frequency. Arguments outside `[0, 1/2]` are folded with the symmetry of a discrete-time spectral density, `S(f) = S(-f) = S(1 - f)`. No frequency is ever assigned zero power. This replaces a literal "common support" restriction: restricting to in-support ordinates would make the number of compared ordinates depend on `s`, so objective values at different `s` could not be compared.
- **Objective.** With a free level `c` profiled out, `ĉ(s) = mean_k I(f_k)/S_s(f_k)`, and `ℓ(s) = w [ n log ĉ(s) + Σ_k log S_s(f_k) + n ]`, where `n` is the number of ordinates and `w` is the ordinate degrees of freedom divided by 2: `w = 1` for `hann`, `w = K = 3` for `mt`. The level is profiled out, so `δ` uses spectral shape only.
- **Search.** `log s` on `[log 0.25, log 4]`: a 241-point grid, then bounded Brent refinement between the grid neighbours of the grid minimum.
- **Per-event diagnostics.**
  - `delta`, the estimate.
  - `boundary`, true if `delta` is within 0.001 of either bound.
  - `curvature`, the central second difference of `ℓ` at `delta` with step 0.02; missing within 0.02 of a bound.
  - `ci_low` and `ci_high`, the profile-likelihood 95% interval `{δ : ℓ(δ) - ℓ(δ̂) <= 1.92}`, from the grid.
  - `weak_id`, true if that interval reaches either bound.
  - `lr`, the statistic `2 (ℓ(0) - ℓ(δ̂))` for `s = 1`.
- **Two outputs per configuration.** `raw` is `delta`. `thr` is `delta` if `lr > 3.841`, and 0 otherwise.

Variant names follow `whittle_{series}_{nb}_{nr}_{taper}_{raw|thr}`. That gives 2 × 4 × 2 × 2 = 32 Whittle variants. The `jsgrid_ret_{nb}_{nr}` reference runs at 60/20, 40/40, and 60/60.

**Clock-speed measure**, reported for consistency and not gated: `δ_E = log(mean r² over the recent window / mean r² over the baseline window)`. Under a pure clock change of a Brownian log price, `δ_E ≈ δ`.

## 3. Monte Carlo gate

There are 2,000 replicates per scenario, seed 20261218, and every variant runs on the same simulated paths. The change point sits at the start of each variant's recent window.

**Null scenarios** (true `δ = 0`):

1. `white`: Gaussian returns, sd 0.02.
2. `garch`: GARCH(1,1) at the median of the earnings panel's fitted parameters.
3. `varstep`: white noise whose sd doubles in the recent window. Energy changes and frequency does not.
4. `jump`: white noise plus one jump of 4 to 8 sd, uniform, placed uniformly in the 20 returns before the change point.
5. `osc_1.00`: the oscillator process below at `s = 1`.
6. `vol_1.00`: the volatility process below at `s = 1`.

**Known shifts**, with `s` in {0.75, 1.25, 1.75}:

- `osc_s`: a stochastic damped oscillator (a complex Ornstein–Uhlenbeck process, real part observed) with peak frequency 0.10 cycles per day and damping 0.05 per day, sampled once per day. In the recent window the clock runs at speed `s`: the continuous path is drawn exactly at internal times `C + s·k`. This is the identified case for `ret`.
- `vol_s`: returns `sqrt(s)·σ(τ)·ε`, where `log σ` is the sum of two Ornstein–Uhlenbeck components with decay times 3 and 20 days. Internal time advances by `s` per day in the recent window. This is the identified case for `vol`.

**Gate.** A variant passes only if all of the following hold.

- On each of the six null scenarios:
  - its boundary rate is below 5%;
  - `|mean δ̂| < 0.05`;
  - for `raw` variants only, the rejection rate of the `lr > 3.841` test is between 2.5% and 10%.
- On its own identified process (`osc` for `ret`, `vol` for `vol`) at every `s` in {0.75, 1.25, 1.75}, `|mean δ̂ - log s| < 0.05`.

A `thr` variant uses the same test and is judged on boundary rate and bias only. Bias, MSE, boundary rate, interval coverage, and test size are reported for every variant and cell, whether or not they gate.

**Selection.** Among variants that pass, choose the one with the smallest MSE averaged over the six null scenarios.

**If none passes**, the main result is that the factor cannot be measured reliably from these daily windows. No `δ` forecast model is fitted in Phases 2, 4, or 5, and no Doppler forecasting claim is made. Phase 2 still runs the `δ`-free models. The sealed set then runs only the contrasts listed for that case in section 6.

## 4. Primary hypothesis

The direct-QLIKE Doppler model, `v = B·exp(a + βz)`, has lower pooled QLIKE than the calibration-only model, `v = B·exp(a)`, at **h = 5**, on the expanding walk-forward.

- `B` is event-adjusted GARCH from the cached panel: `garch × event_garch_ratio`.
- `z` is the selected `δ`, standardized with the training mean and standard deviation (ddof 0).
- `(a, β)` minimize `Σ [log v + RV/v] + (λ/2) β²` by Newton's method, with `a` unpenalized and `λ = 1`.
- The paired difference is QLIKE(Doppler) minus QLIKE(calibration-only).
- The inference is a week-clustered bootstrap with 1,000 replicates and seed 17. Support requires the whole 95% interval below zero. Anything else is reported as no evidence of an improvement.

**Sample.** The as-of date determines the training slice: earlier panel rows with the same horizon and `window_end_date < as-of`. A forecast is made only if `B` is defined (`comparable_level >= 0`) and the slice has at least 50 events. Every model in a phase is scored on the same events.

## 5. Secondary analyses

All are labelled exploratory. Holm adjustment applies within each family to two-sided bootstrap p-values, `p = 2·min(P(draw <= 0), P(draw >= 0))`.

- **F2, direct QLIKE.** Doppler vs calibration-only at h = 2; Doppler vs `B` at h = 2 and 5; calibration-only vs `B`, energy vs calibration-only, and Doppler plus energy vs calibration-only, each at h = 2 and 5. "Energy" is the clock-speed measure `δ_E` on the 60/20 windows, training-standardized. Penalties `λ` in {0.1, 1, 10} are reported for the Doppler model and are not tested. Every model is also reported with `mean(RV/forecast)`, the ratio of means, and decile calibration. Doppler rows are dropped if the gate fails.
- **F3, HAR.** HAR-exp vs `B` and HAR-exp vs calibration-only at h = 2 and 5. HAR-exp is `v = exp(b0 + b1 log RV_d + b2 log RV_w + b3 log RV_m)` fit by direct QLIKE, with each component floored at `1e-8` before the log and `λ = 1` on the standardized slopes. Linear OLS HAR is reported as a diagnostic only, with its count of negative predictions.
- **F4, staleness.** The refit schedules are every event (expanding), yearly (refit on 1 January), every three years (refit on 1 January of 2008, 2011, ...), and frozen (refit on 2015-01-01 only). Within a schedule, `k` and the model coefficients use only events whose window closed before the latest refit date. Training rows keep their own as-of baseline. EWMA recalibration is `v = B_R·Σ w_j (RV_j/B_j) / Σ w_j` over rows closed before the as-of date, with `w_j = 0.5^(age in days / 365)`, updated at every event. All schedules are scored on as-of dates in [2015-01-01, 2025-01-01). Contrasts at h = 2 and 5 are Doppler vs calibration-only, Doppler vs EWMA, calibration-only vs `B`, and EWMA vs `B`. Doppler rows are dropped if the gate fails.

## 6. Sealed confirmation set

These are earnings in `data/earnings/events.csv` that are not in the cached panel because their target window ended after 2025-07-03, the last price date of world-prices version 400. Prices come from a newer version of the same Kaggle dataset. Earlier panel rows keep their version-400 features. The new rows are built from the newer prices with the same pipeline, and comparables are recomputed on the combined panel.

The sealed test runs once and is reported whatever the result.

- **If the gate passed:** the primary contrast at h = 5, then the same contrast at h = 2 as descriptive.
- **If the gate failed:** calibration-only vs `B` and energy vs calibration-only at h = 5, labelled secondary.

The set is about 100 events, so its power is low, and a null result there is weak evidence either way.

## 7. What has already been seen

The 2005–2025 earnings panel, its expanding walk-forward, the 2015–2024 frozen test, and the earlier Jensen–Shannon Doppler adjustment have all been run and inspected, including retransformation, energy/shape, partial pooling, and alpha sensitivity. Those results are exploratory. In that earlier run, 27% of events had `s` on the boundary `s = 2`, and the Duan smearing variant's win was not pre-specified. Only the sealed set in section 6 has not been looked at.

## 8. Data limits

- Session is unknown for 3,511 of 3,561 earnings, so the as-of close is the previous close and the shortest horizon is 2 sessions.
- No event is `verified`, so the results are retrospective.
- Daily bars only.
- 54 large companies, one event type.
- No implied volatility.

## Addendum 2026-12-19: mean-reversion terms (family F5, exploratory)

Written after every result above, including the sealed set, and before any F5 model was fitted. All 2005–2025 data have been seen and the sealed set has been used, so F5 is exploratory and cannot confirm anything.

**Question.** Did the earlier models lack mean reversion, so that pre-event features followed recent volatility too far and overfit?

**Terms**, computed from returns through the as-of close:
- `log_rv20 = log(mean r² over the last 20 returns)`.
- `log_rv250 = log(mean r² over the last 250 returns)`, the stock's own long-run daily variance.
- `mr_gap = log_rv20 - log_rv250`, how far recent volatility sits from that stock's norm.

**Models.** All are fitted by direct QLIKE with `λ = 1` on training-standardized regressors.
- `calibration_mr`: `B·exp(a + φ·mr_gap)`. `φ < 0` means `B` reverts too little; `φ > 0` means it reverts too much.
- `ridge12_qlike`: `exp(a + zβ)` on the 12 original `event_state_doppler` regressors (`log_prior_event_mean`, `rv20`, `volume_z`, and the 9 spectral features), with no ticker dummies.
- `event_mr`: `exp(a + zβ)` on `log_prior_event_mean`, `log_rv250`, `mr_gap`, and `volume_z`.
- `event_mr_doppler`: `event_mr` plus the 9 spectral features.

**Sample.** Expanding walk-forward, at least 50 training events, `comparable_level >= 0`, and at least 250 returns through the as-of. Every model is scored on the same rows.

**Contrasts at h = 2 and 5, Holm within F5:**
- `calibration_mr` vs `calibration`;
- `event_mr` vs `ridge12_qlike`;
- `event_mr_doppler` vs `event_mr`;
- `event_mr` vs `calibration`.

**Overfitting diagnostic, reported and not tested.** For each model, mean out-of-sample QLIKE minus the mean in-sample QLIKE of the fit that produced each forecast.

## Addendum 2026-12-19b: new-company confirmation (family C1)

Written after the F5 results and before any price for a new company was downloaded or any new-company event was inspected. F5 was exploratory because every one of the 54 tickers had been seen. C1 reruns the F5 comparisons once on companies the project has never used. It is the only confirmatory test of F5.

**Universe.**
- Source: the current Wikipedia table "List of S&P 500 companies" (`Symbol`, `Security`, `GICS Sector`, `CIK`), saved with its retrieval date and SHA-256 hash. A `.` in a symbol becomes `-`, which is the calendar and yfinance convention.
- Excluded: every company (by `CIK`) that has any symbol among the 54 existing tickers. This also removes other share classes such as GOOG.
- One share class per company: the alphabetically first symbol within a `CIK`.
- Eligible: at least 20 rows in `data/sources/yahoo-earnings-2005-2025-with-calendar-details.csv` with non-missing `reported_eps` and `announcement_date` from 2005-01-01 through 2025-12-31.
- Draw: sort the eligible symbols alphabetically and permute them with `numpy.random.default_rng(20261219).permutation`. Take symbols in that order until 100 have usable prices. Skipped symbols are reported and never revisited.
- Usable prices: at least 500 daily bars left after cleaning.
- Industry: the lower-cased GICS sector. Country: `usa`.
- Caveat: these are current constituents, so the sample is biased toward companies that survived and grew. The bias affects both sides of every contrast.

**Events.** The same conversion that produced `data/earnings/events.csv`:
- keep calendar rows with non-missing `reported_eps` dated 2005-01-01 to 2025-12-31;
- drop duplicate `(ticker, announcement_date)` rows, keeping the first;
- `session` comes from the calendar's `session` column, otherwise `unknown`;
- `event_type = earnings`, `confidence = reported`, `source_url` from the calendar, `verified_at` blank;
- `event_id = NEWCO-{ticker}-{date}`.

Before any new-company row is built, the conversion is applied to the 54 existing tickers and must reproduce `data/earnings/events.csv` on ticker, date, and session.

**Prices.** yfinance auto-adjusted daily OHLCV from 2000-01-01, downloaded on or after 2026-12-19, cleaned with the rules of the 2026-12-18 deviation note. The panel is built by `build_event_panel` with `config.kaggle.json`, using new-company events and prices only. Comparables (ticker, then sector, then all) therefore come from new companies only.

**Models and sample.** Identical to F5:
- the models `B`, `calibration`, `calibration_mr`, `ridge12_qlike`, `event_mr`, `event_mr_doppler`;
- direct QLIKE with `λ = 1` on training-standardized regressors;
- expanding walk-forward within the new companies;
- at least 50 training events, `comparable_level >= 0`, and at least 250 returns through the as-of;
- every model scored on the same rows.

**Family C1.** Eight contrasts, QLIKE(model) minus QLIKE(benchmark). The bootstrap is week-clustered with 1,000 replicates and seed 17. p-values are two-sided, with Holm adjustment across all eight.

| Contrast | Horizon | Sign seen in F5 |
| --- | --- | --- |
| `event_mr` vs `calibration` (**primary**) | 2 | negative |
| `event_mr` vs `calibration` | 5 | negative |
| `calibration` vs `B` | 2, 5 | negative |
| `event_mr` vs `ridge12_qlike` | 2, 5 | negative |
| `event_mr_doppler` vs `event_mr` | 2, 5 | positive (no gain) |

A contrast is **confirmed** if its Holm-adjusted p-value is below 0.05 and the sign of its mean difference matches the F5 sign. For the last row, a confirmed result means the Doppler features make forecasts significantly worse. A non-significant result there is reported as no evidence that they help. Everything is reported, and `run` executes once.

**Reported, not tested:**
- the overfitting gap: mean out-of-sample QLIKE minus mean in-sample QLIKE, also shown net of `B`'s gap;
- `mean(RV/forecast)`;
- the unstandardized slopes on `mr_gap`.

## Deviations

**2026-12-18, sealed-set price source (section 6).** The newest version of the Kaggle world-prices dataset is still version 400 (prices end 2025-07-03); requests for versions 401 and later return 404, and a forced download returns version 400. The section 6 source therefore has no prices for the sealed events. Substitute: daily split- and dividend-adjusted OHLCV from yfinance, which is the upstream source of the Kaggle file, for the same tickers, downloaded on 2026-12-18. Before any sealed row is scored, daily log returns from yfinance are compared with version 400 on the overlap from 2024-07-01 to 2025-07-03 and the agreement is reported. Earlier panel rows keep their version-400 features; new rows use yfinance prices only. Bars whose high or low misses the open/close by rounding (relative gap below 1e-6) are widened to cover them; any larger inconsistency drops the bar and is reported. This note is written after the Phase 1b gate and the Phase 2 to 4 results, and before any sealed row was built or scored.

**2026-12-19, C1 universe (addendum 2026-12-19b).** Block, Inc. now trades as `XYZ`. It was `SQ`, one of the 54 existing tickers. The CIK exclusion only finds companies through a current symbol, so it missed this rename. `XYZ` is therefore excluded as an existing company. This was found after `select` (snapshot SHA-256 `b7e0b298…2e22`, 445 eligible) and before any new-company price was downloaded. `XYZ` sits at draw position 123, so the sample changes only if 23 or more earlier candidates are skipped. A name check found no other renamed existing company.

**2026-12-19, C1 events (addendum 2026-12-19b).** The addendum asks for two things that conflict:
- keep only calendar rows with a reported EPS;
- reproduce `data/earnings/events.csv` exactly.

The existing file was built without the EPS filter. It keeps one scheduled row with no reported EPS (FL, 2025-12-03), so the filtered conversion rebuilds 3,560 of its 3,561 events, and the pre-download check failed. Event rows now follow the existing file and do not require a reported EPS. The check then has to pass. Eligibility (at least 20 rows with reported EPS) is unchanged, so the draw is unchanged. This was found by the check, before any new-company price was downloaded.

**Implementation details the protocol left open, fixed before the Monte Carlo run** (not deviations, recorded for transparency):
- `jump`: the jump sign is random, ±1 with probability 1/2.
- `osc`: stationary sd 0.02 per component of the complex process, started from its stationary law.
- `vol`: each Ornstein–Uhlenbeck component of `log σ` has stationary sd 0.4; the level is `log 0.02`.
- `garch`: 500 burn-in days, simulated in percent units at the panel medians (`omega_pct2` 0.184, `alpha` 0.091, `beta` 0.840).
- Random numbers come from `default_rng([seed, scenario index, replicate])` and are shared across recent-window lengths; the path for recent length `n_r` has 60 baseline days and the change point at day 60.
- F4 scores the events that are eligible under all four schedules, so every schedule is scored on the same rows.
