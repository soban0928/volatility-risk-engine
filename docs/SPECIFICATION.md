# Volatility Forecasting & Risk Targeting Engine — Technical Specification

Status: **approved and frozen on 2026-11-16**, incorporating three clarifications (model pooling, feature-tier naming, strategy timing). Sections 2 to 9 are frozen. Any later change is recorded in `docs/CHANGELOG_SPEC.md` with a reason. Approved amendments are marked in place with their date.

Guiding rule: correctness and reproducibility take priority over attractive results. A null or negative result for XGBoost is a valid outcome and will be reported as such.

---

## 1. Scope

Forecast five-day realised volatility for SPY and the eleven Select Sector SPDR ETFs, compare XGBoost against four benchmarks (random walk, EWMA, HAR, GARCH) under purged walk-forward validation, apply the forecasts to a volatility-targeted SPY strategy and to one-day 95% VaR, and expose stored results through a read-only API.

Out of scope: intraday data, option-implied surfaces beyond VIX, VaR of the strategy portfolio itself, live trading, model retraining inside the API.

---

## 2. Notation and dates

| Symbol | Meaning |
|---|---|
| `t` | A trading session on SPY's calendar; all timestamps refer to the close of that session |
| `P_t` | Adjusted close |
| `r_t = ln(P_t / P_{t-1})` | Log return, used for all volatility quantities |
| `R_t = P_t / P_{t-1} − 1` | Simple return, used for all portfolio and VaR P&L |
| `D_end` | Last completed session in the data snapshot, fixed at milestone 1 |
| `H` | Holdout start: first session after `D_end − 2 years` |
| `S_A` | Start of the 10-year window: first session after `D_end − 10 years` |
| `S_B` | 2005-01-03 |

`D_end`, `H` and `S_A` are computed once when the snapshot is taken and written to the data manifest. They never move afterwards.

---

## 3. Data

### 3.1 Universe and sources

| Series | Source | Use |
|---|---|---|
| SPY, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, XLRE, XLC (daily OHLCV, close and adjusted close) | yfinance | Returns, features, targets |
| VIX daily close (`^VIX`) | yfinance | Feature (full set only) |
| 3-month T-bill rate (DTB3) | FRED CSV | Cash and financing rate |

### 3.2 Rules

- **D1. Calendar.** SPY's session dates are the master calendar. Nothing is reindexed to calendar days.
- **D2. Adjustment.** Returns use adjusted closes. Open, high and low are multiplied by `adj_close / close` before range estimators are computed.
- **D3. No fabricated history.** No ETF price is forward-filled, back-filled or interpolated. An asset has no rows before its first traded session in the source.
- **D4. Gaps.** If an asset lacks a row on a SPY session, the return spanning the gap is NaN (a two-session return is never treated as one session). Any feature or target window touching a NaN is invalid and the row is dropped for that asset.
- **D5. VIX.** Not filled. If VIX is missing on a session, full-set features are invalid for that origin and it leaves the common origin set. The count is reported.
- **D6. T-bill rate.** The one permitted carry-forward: on sessions where FRED publishes no rate (bond-market holidays), the last published rate is used. This is the prevailing rate, not a fabricated price.
- **D7. Outliers.** Absolute log returns above 20% are flagged in the quality report and reviewed by hand. Nothing is removed automatically.
- **D8. Snapshot.** Raw downloads are written once to parquet with a manifest (download time, row counts, SHA-256 per file, `D_end`, `H`, `S_A`). All later stages read the snapshot, never the network.
- **D10. Cutoff.** Sessions on or after the New York date of the download are excluded from the clean data, since a bar fetched on its own session date may still be revised. `D_end` is the last session before that date.
- **D11. Pinned snapshot.** Each experiment config names the snapshot it reads (`data.snapshot_id`). Loading verifies every recorded hash and never uses the network.
- **D9. Coverage report.** For every asset: first session, last session, session count, gap count, flagged-return count, and first out-of-sample origin in each experiment.

### 3.3 Known data limitations

- yfinance is unofficial and revises adjusted history, so a later re-download does not reproduce the snapshot byte for byte. This was observed directly: two downloads nine minutes apart differed in 62,402 adjusted closes by up to 1.5e-6 relative (`docs/DATA_CONVENTIONS.md`). The snapshot hash is the reproducibility anchor; raw data is not committed to the repository.
- XLRE (2015) and XLC (2018) were carved out of XLF and XLK/XLY respectively, so those three older ETFs have composition breaks at those dates.
- The sector set is chosen with hindsight. There is no survivorship problem at ETF level, but it is not a point-in-time universe.

---

## 4. Target, features and models

### 4.1 Target

Annualised five-day realised variance at origin `t`:

```
RVar_t = (252/5) · Σ_{i=1..5} r_{t+i}²          RV_t = sqrt(RVar_t)
```

- **T1.** No mean subtraction.
- **T2.** The label for origin `t` becomes known at the close of `t+5`.
- **T3.** Rows with `RVar_t = 0` are dropped and counted (the log target is undefined).
- **T4.** The canonical forecast object for every model is a five-day annualised **variance** forecast `V_t`. The volatility forecast is `sqrt(V_t)` for every model, with no model-specific adjustment.

T4 means every volatility forecast carries the same Jensen bias (`sqrt` of a variance forecast overstates expected volatility). The bias is common to all models and is disclosed rather than corrected.

### 4.2 Models

All models produce `V_t` at every origin and refit on one shared schedule (section 5). Every model has a **role**, stored with each prediction and shown on every table, figure and API response.

**Primary set.** These five models define the research question and are the only ones used for the strategy and VaR.

| ID | Model | Specification |
|---|---|---|
| `rw` | Random walk | `V_t = (252/5) · Σ_{i=0..4} r_{t-i}²` |
| `ewma` | EWMA | `σ²_{t+1} = 0.94·σ²_t + 0.06·r_t²`, flat over five days. Initialised from the first 22 squared returns, 66-session burn-in |
| `har` | HAR-RV by OLS, per asset | Target `RVar_t`; regressors are annualised mean squared returns over 1, 5 and 22 sessions. Forecasts floored at the smallest in-train realised variance; floor count reported |
| `garch` | GARCH(1,1), per asset, `arch` library | Zero mean, normal QMLE, returns scaled by 100. `V_t = (252/5) · Σ_{k=1..5} h_{t+k|t}`. Between refits the parameters are fixed and the variance filter is updated daily with new returns |
| `xgb_full` | XGBoost, pooled, full market-information features | Target `ln(RV_t)`, squared-error objective. **The primary model**. *(5.4 decision, 2026-12-11: target `ln(RV_t / RV22_t)`; see the note in 5.4)* |

**Secondary set: feature ablation.** Same pooled XGBoost, fewer features (tiers defined in 4.3).

| ID | Model | Purpose |
|---|---|---|
| `xgb_close` | XGBoost, pooled, close-derived features | Information set closest to GARCH and HAR |
| `xgb_ohlc` | XGBoost, pooled, close- plus OHLC-derived features | Value of range information |

**Secondary set: pooling decomposition.** These separate the effect of the learning algorithm from the effect of sharing information across assets.

| ID | Model | Purpose |
|---|---|---|
| `har_pooled` | HAR-RV by OLS on all assets jointly, with one intercept per asset and shared slopes | Pooling effect for a linear model |
| `xgb_close_asset` | XGBoost fitted separately per asset, close-derived features | Algorithm effect without pooling |
| `xgb_full_asset` | XGBoost fitted separately per asset, full features | Robustness check on the primary model |

The decomposition is read from a two-by-two at the close-derived information level:

| | Per asset | Pooled |
|---|---|---|
| Linear (HAR) | `har` | `har_pooled` |
| XGBoost | `xgb_close_asset` | `xgb_close` |

Reading across a row gives the pooling effect; reading down a column gives the algorithm effect. Two caveats are disclosed with the results. The XGBoost cells use more close-derived features than HAR's three, so "algorithm" includes feature richness. Per-asset XGBoost starts with as few as 756 training rows, so it is expected to be noisy.

- **M0. Roles are fixed.** Secondary results are never promoted, merged into primary tables, or used for the strategy or VaR. The primary result in 5.5 is unchanged by them.
- **M0a. Robustness role (amended 2026-12-11).** `har_log` (log-HAR with a training-only Duan smearing correction, `docs/robustness/LOG_HAR.md`) is a permanent robustness model with role `robustness`. It uses the same schedule and origins as `har`, is outside the ten-model set and V6's intersection, appears only in separately identified robustness evaluations, and is never promoted.

- **M1. GARCH failures.** If a fit does not converge or returns non-stationary persistence, the last valid parameters are reused. The count is reported per asset. **Clarified 2026-12-11 (milestone 4 close-out):** stationarity is the strict rule `α + β < 1` evaluated in floating point, with no tolerance. Estimates on the optimiser's `α + β ≤ 1` boundary (exactly 1.0) are failures; estimates one rounding step below 1 are accepted. A numerical sensitivity run `garch_tol` (robustness role) applies `α + β < 1 − 10⁻⁸`. It is reported separately and never replaces `garch` (`docs/robustness/GARCH_BOUNDARY.md`).
- **M2. XGBoost back-transform.** `V_t = exp(2·ŷ_t) · c`, where `c` is Duan's smearing factor: the mean of `RVar / exp(2·ŷ)` on the in-train validation tail of the current refit. In-sample fitted values are never used for this.
- **M3. XGBoost tuning.** Fixed grid: `max_depth ∈ {2,3,4}`, `min_child_weight ∈ {10,50}`, `learning_rate ∈ {0.03,0.1}`; `subsample = colsample_bytree = 0.8`; up to 1,000 rounds with early stopping after 50. The grid point is re-selected every 252 sessions and the round count at every refit, both on the validation tail (section 5). The model is then refitted on all purged training rows.
- **M4. Determinism.** Fixed seeds, `tree_method="hist"`, single thread.
- **M5. Pooled HAR.** Pooling is appropriate because HAR is close to scale-equivariant, and per-asset intercepts absorb differences in volatility level. OLS in variance units gives more weight to high-variance assets and periods; this is disclosed. Cost is one regression per refit.
- **M6. Per-asset XGBoost** uses the same grid, tuning procedure and back-transform as the pooled models, applied to one asset's rows.
- **M7. Matched comparisons.** The primary comparison (`xgb_full` against `garch` and `har`) deliberately gives XGBoost more information and pooled training. The closest like-for-like comparison with GARCH is `xgb_close_asset`: same asset, close prices only.

### 4.3 Features

Every feature at `t` uses data up to and including session `t`. Maximum lookback is 66 sessions. Trees are invariant to monotone transforms, so features are not logged or scaled.

Features come in three nested tiers. Each tier contains the one before it.

| Tier | Features | Used by |
|---|---|---|
| Close-derived | 1 to 7 | `xgb_close`, `xgb_close_asset` |
| OHLC-derived | 1 to 9 | `xgb_ohlc` |
| Full market-information | 1 to 17 | `xgb_full`, `xgb_full_asset` |

**Close-derived (own asset, adjusted closes only):**

1. `|r_t|`, annualised
2. Realised volatility over 5, 22, 66 sessions
3. Cumulative log return over 1, 5, 22 sessions
4. Downside share of 22-session realised variance
5. Drawdown from the 66-session high of the adjusted close
6. Ratio of 5-session to 22-session realised volatility
7. Standard deviation of log 5-session realised volatility over 22 sessions

**OHLC-derived (own asset, adds open, high and low):**

8. Parkinson volatility over 5, 22 sessions
9. Garman-Klass volatility over 5, 22 sessions

**Full market-information (adds volume, VIX and other assets):**

10. Log volume relative to its 22-session mean
11. VIX close
12. VIX divided by own 22-session realised volatility
13. Five-session change in VIX
14. SPY 22-session realised volatility
15. Mean 22-session realised volatility across the nine original sector ETFs
16. Cross-sectional standard deviation of five-session returns across those nine
17. Mean pairwise 66-session return correlation across those nine

- **F1.** Cross-sectional features use only the nine sector ETFs that exist throughout (excluding XLRE and XLC), so their definition does not change when new ETFs list.
- **F2. VIX timestamp.** The VIX close is struck at 16:15 ET, fifteen minutes after the ETF close. The forecast timestamp is therefore defined as "after 16:15 ET on session `t`", and the target window (close `t` to close `t+5`) overlaps the VIX observation by fifteen minutes. This is disclosed. A robustness run with VIX lagged one session is reported.

---

## 5. Validation design

### 5.1 Walk-forward

- **V1. Refit schedule.** Every 21 sessions on one global schedule shared by all models and assets.
- **V2. Purge.** At refit date `R`, a training row `t` is usable only if `t + 5 ≤ R`. The model fitted at `R` forecasts origins `R, R+1, …, R+20`.
- **V3. Validation tail.** The last 252 usable rows (by date) form the validation tail for early stopping, grid selection and the smearing factor. The fitting portion ends five sessions before the tail begins.
- **V4. Window.** Expanding, primary. A rolling 1,260-session window is run in experiment B as a robustness check.
- **V5. Minimum history.** An asset receives forecasts only once it has at least 756 usable label rows at a refit date. This applies to every model, including pooled ones.
- **V6. Identical origins.** For each asset and experiment, the evaluation set is the intersection of origins at which all ten models (primary and secondary) have a valid forecast and a realised target. Until all ten exist, development evaluations use the intersection of the models evaluated, and the evaluation code asserts that every model is scored on exactly that set. Robustness models are intersected only in their own robustness evaluations (amended 2026-12-11). Every metric, test, backtest and VaR series is computed on that set. Origins dropped from the intersection are counted and listed by cause.

### 5.2 Experiments

| | Experiment A ("spec-10y") | Experiment B ("extended") |
|---|---|---|
| Data visible to models | `S_A` onward | 2005-01-03 onward |
| First SPY forecast origin | About 3.3 years after `S_A` | Early 2008 |
| Role | The original specification | Tests whether longer history helps |

**Boundary rule (clarified 2026-12-10).** "Visible" means dated on or after the experiment start. The return dated at the first session is that session's observation under the indexing rule (7.2); it is computed in the data layer from the previous close and is visible. No other value dated before the start enters any feature, target or model. The start dates themselves are unchanged.

Results are reported in three views:

1. **A on A's origins.** The specification result.
2. **B restricted to A's origins.** Same evaluation dates as view 1; only the training history differs. This is the only valid A-versus-B comparison.
3. **B on all its origins (2008 onward).** Not comparable with view 1, because it covers different market regimes, including 2008.

Pre-2016 results exist only in experiment B. XLC and XLRE have later first origins in both.

### 5.3 Holdout

- **H1.** The holdout is every origin `t ≥ H`. Development origins are those with `t + 5 < H`, so no development target reaches into the holdout.
- **H2.** In development mode the data loader truncates all series at the session before `H`. Holdout rows are never loaded.
- **H3.** The holdout run requires an explicit flag and a git tag `spec-frozen`. It is run once. The commit hash, config hash and timestamp are written to `docs/HOLDOUT_LOG.md`.
- **H4.** After the holdout run, only bug fixes are permitted. Each is logged with before and after results.
- **H5. Caveat.** The holdout is untouched by the code, but not by prior knowledge: anyone designing this in late 2026 knows roughly how markets behaved in 2024 to 2026.

### 5.4 Decisions still open during development

Only these may be decided on development-period results. Everything else is frozen by this document.

1. Target form for XGBoost: `ln(RV_t)` (default) or `ln(RV_t / RV22_t)`. Chosen by mean development QLIKE across assets in experiment A.
   - *Decided 2026-12-11, approved with milestone 5: `ln(RV_t / RV22_t)` (`log_ratio`). The back-transform is `V_t = c · RV22_t² · exp(2ŷ_t)`, with `c` from M2. Details are in `docs/XGBOOST.md` sections 12 and 15.*
2. Bug fixes.

### 5.5 Pre-specified primary result

SPY, experiment A, holdout period, QLIKE loss: `xgb_full` against `garch` and against `har`. Everything else is secondary, and is labelled as such wherever it appears.

---

## 6. Forecast evaluation

All metrics are computed from the predictions table only (section 10.2). No fitted in-sample value is ever persisted.

| Metric | Definition |
|---|---|
| RMSE (volatility) | `sqrt(mean((RV − sqrt(V))²))` |
| MAE (volatility) | `mean(|RV − sqrt(V)|)` |
| MSE (variance) | `mean((RVar − V)²)` |
| QLIKE | `mean(RVar/V − ln(RVar/V) − 1)` |
| Mincer-Zarnowitz | `RVar = a + b·V + e`, HAC errors, Wald test of `a=0, b=1`, R². **Amended 2026-12-11:** coefficients and R² are estimates; Wald p-values (Bartlett/E2 with χ²(2), and EWC with the F(2, B−1) reference) are **exploratory**, because both were materially oversized in calibration (`docs/robustness/MZ_CALIBRATION.md`) |
| Diebold-Mariano | On QLIKE and variance-MSE loss differentials. **Amended 2026-12-11:** equal-weighted cosine long-run variance with `B = floor(0.4·n^(2/3))` cosines and Student t(B) critical values, no HLN factor (`docs/robustness/EWC_DM.md`). The original HAC/HLN test is reported alongside as a legacy sensitivity comparison |

- **E1. Ranking.** QLIKE and variance MSE are the ranking metrics, because they are robust to the noise in the realised-variance proxy. RMSE on volatility is reported as the specification requires but is not used to rank.
- **E2. HAC lag.** `max(4, floor(4·(T/100)^(2/9)))`. The floor of 4 covers the MA(4) structure induced by overlapping targets. Since 2026-12-11 this lag is used only by the legacy DM test and the Bartlett MZ variant. Primary DM inference uses EWC with `B = floor(0.4·n^(2/3))` (B ≥ 3 at the minimum of 30 observations). EWC variance estimates are non-negative but can be zero; a zero estimate, a constant differential, non-finite losses or fewer than 30 observations give a status and no p-value.
- **E3. DM families.** Holm-adjusted p-values are reported alongside raw ones, adjusted within each family and loss. Each family has its own table. Primary Holm adjustment uses the EWC p-values; the legacy test's p-values are Holm-adjusted separately within the same families and are never mixed with them. Undefined tests count in the family size.
  - *Primary:* `xgb_full` against `rw`, `ewma`, `har`, `garch`.
  - *Feature ablation (secondary):* `xgb_ohlc` against `xgb_close`; `xgb_full` against `xgb_ohlc`; `xgb_full` against `xgb_close`.
  - *Pooling decomposition (secondary):* `har_pooled` against `har`; `xgb_close` against `xgb_close_asset`; `xgb_full` against `xgb_full_asset`; `xgb_close_asset` against `har`; `xgb_close` against `har_pooled`; `xgb_close_asset` against `garch`.
- **E4. Reporting cuts.** Per asset; per experiment view; development and holdout separately; by calendar year; excluding 2008-09 to 2009-03 and 2020-02-20 to 2020-04-30; and on a non-overlapping subsample (every fifth origin).

---

## 7. Volatility-targeting strategy

### 7.1 Frozen parameters

| Parameter | Value |
|---|---|
| Asset | SPY |
| Target annualised volatility | 10% |
| Maximum leverage | 1.5 |
| Execution lag | One session |
| Transaction cost `c` | 1 basis point per unit of turnover |
| Rebalancing | Daily |
| Borrowing spread over T-bill | 50 basis points per year |

### 7.2 Timing convention

| When | What happens |
|---|---|
| After 16:15 ET on session `t` | Data through `t` is final. Forecast `V_t` is generated. Target weight `w*_t = min(0.10 / sqrt(V_t), 1.5)` is calculated |
| Close of session `t+1` | The portfolio trades to `w*_t` at the closing price. The transaction cost is charged here and reduces the session `t+1` net return |
| Close `t+1` to close `t+2` | `w*_t` is the held weight. It earns `R_{t+2}` |

A signal from session `t` therefore first earns the return of session `t+2`. It never touches `R_{t+1}`.

**Forecast window versus holding period.** These are deliberately offset by one session:

| Session | In the forecast window of `V_t`? | Earned under `w*_t`? |
|---|---|---|
| `t+1` (close `t` to close `t+1`) | Yes, first of five | No. The weight in force is `w*_{t-1}` |
| `t+2` (close `t+1` to close `t+2`) | Yes, second of five | **Yes. The only session held under `w*_t`** |
| `t+3` to `t+5` | Yes | No. Superseded by `w*_{t+1}` onward |

So the five-day forecast begins with the return ending at `t+1`, while the portfolio only starts earning under the resulting weight from close `t+1` to close `t+2`. The forecast is one session old when it takes effect, and the first forecasted session has already passed. This is the cost of a realistic execution lag and is not corrected for.

**Indexing rule for the implementation.** Everything indexed by a session date refers to the period ending at that session's close. `V_t` and `w*_t` are indexed by the origin `t`. The held weight is `h_s = w*_{s-2}`, and this single shift is the only place the lag is applied. Forecast evaluation (section 6) always scores `V_t` against `RVar_t`, the window `t+1 … t+5`, regardless of the trading lag.

### 7.3 Return accounting

```
h_s  = w*_{s-2}                                   weight held during session s
g_s  = h_s·R_s + (1 − h_s)·rf_s − max(h_s − 1, 0)·b_s
d_s  = h_s·(1 + R_s) / (1 + g_s)                  drifted weight at close s, before trading
τ_s  = |h_{s+1} − d_s|                            turnover at close s
N_s  = (1 + g_s)·(1 − c·τ_s) − 1                  net return of session s
```

- **S1. Cash rate.** `rf_s = DTB3_{s-1} / 360 × (calendar days from s−1 to s)`, using the rate published for the previous session. Weekends and holidays accrue.
- **S2. Borrowing.** When `h_s > 1`, the term `(1 − h_s)·rf_s` is negative (interest paid) and the spread `b_s = 0.005 / 360 × calendar days` is charged on the borrowed fraction.
- **S3. Turnover** is measured against the drifted weight, not the previous target.
- **S4. Start.** The portfolio begins in cash; the first trade is charged like any other.
- **S5.** DTB3 is quoted on a bank-discount basis. Treating it as a simple rate slightly understates the true yield. Disclosed, not corrected.

### 7.4 Strategies and benchmarks

- One volatility-targeted strategy per primary-set model (five in total), on SPY's common origins. Secondary models are not traded.
- **Buy-and-hold SPY:** `h_s = 1` throughout. One initial purchase, no further trading.
- **Constant exposure:** `h_s = w̄`, the mean held weight of the corresponding strategy over the evaluation period, rebalanced daily with the same costs and financing. `w̄` is known only after the fact, so this is an attribution benchmark, not an investable rule.

### 7.5 Statistics

CAGR, annualised volatility, Sharpe (on returns in excess of `rf`), Sortino, maximum drawdown, Calmar, skewness, excess kurtosis, worst session, average and maximum held weight, annualised turnover, total cost drag, and realised volatility against target (level and rolling 66-session dispersion).

- **S6. Inference.** Stationary bootstrap, mean block 21 sessions, 10,000 resamples, fixed seed, paired resampling for differences against buy-and-hold. 95% intervals for Sharpe and for Sharpe differences.

### 7.6 Sensitivity analysis

Target volatility {8, 10, 12, 15}%, leverage cap {1.0, 1.5, 2.0}, cost {0, 1, 5, 10} basis points, lag {0, 1}. Run on the development period. It is reported to show fragility; it is never used to change the frozen parameters in 7.1.

---

## 8. Value at Risk

### 8.1 Definition

One-day 95% VaR for each asset (SPY is the headline), forecast at the close of `t` for session `t+1`:

```
VaR_{t+1} = −σ̂_{1d,t+1} · q_t            breach if R_{t+1} < −VaR_{t+1}
```

- **R0. Models.** Primary set only.
- **R1. One-day volatility.** `garch` and `ewma` use their native one-step forecast. `rw`, `har` and `xgb_full` use `sqrt(V_t / 252)`.
- **R2. Mean.** Zero.
- **R3. Quantile.** Filtered historical simulation: `q_t` is the empirical 5% quantile of `z_s = R_s / σ̂_{1d,s}` over all **past out-of-sample** sessions `s ≤ t`, with at least 250 required. VaR evaluation therefore begins 250 sessions after an asset's first origin.
- **R4. Baselines.** Normal quantile (−1.645) with each model's `σ̂_{1d}`, and plain historical simulation over a rolling 250 sessions.

### 8.2 Limitations of scaling five-day forecasts to one day

1. `V_t / 5` is the average daily variance over the next five sessions, not the variance of the next session. When volatility is mean-reverting, next-day variance sits further from its long-run level than the five-day average does. The scaled figure therefore understates next-day risk straight after a shock and overstates it in unusually calm periods.
2. Under a GARCH process with persistence 0.98 the effect is small: the five-day average captures about 96% of the next-day deviation from long-run variance. That figure depends on the GARCH assumption. Real shocks include faster-decaying components, where the understatement is larger.
3. The models are trained to minimise five-day loss. Nothing in training rewards one-day accuracy.
4. Scheduled single-day events inside the window are averaged away.
5. Filtered historical simulation absorbs a constant scale error into `q_t`, but not a time-varying one. Time-varying error appears as clustered breaches, which is what the Christoffersen test is there to detect.
6. Consequently, a VaR rejection for a scaled model is a joint rejection of the forecast, the scaling assumption and the quantile method. It cannot be attributed to the forecast alone.

### 8.3 Coverage tests

With `T` evaluated sessions, `N` breaches, `p = 0.05`, `π = N/T`:

```
LR_pof = −2·[ (T−N)·ln(1−p) + N·ln(p) − (T−N)·ln(1−π) − N·ln(π) ]   ~ χ²(1)
```

- **K1. Numerics.** Computed in log space with the convention `0·ln(0) = 0` (`scipy.special.xlogy` and `xlog1py`). `N = 0` gives `LR = −2T·ln(1−p)`; `N = T` gives `LR = −2T·ln(p)`. Tiny negative values from rounding are clamped to zero. `T = 0` returns NaN with a status string, never an exception or a silent zero.
- **K2. Christoffersen independence.** From transition counts `n00, n01, n10, n11`: likelihood-ratio test of `π01 = π11`, `χ²(1)`, same log-space convention. If there are no breaches, or no session follows a breach, the test is undefined and returns NaN with a reason.
- **K3. Conditional coverage.** `LR_cc = LR_pof + LR_ind`, `χ²(2)`. This is the usual approximation; the two components use `T` and `T−1` observations respectively.
- **K4. Reporting.** Development, holdout and combined, per model and quantile method.

---

## 9. Statistical limitations to be stated in the write-up

1. **Noisy target.** Five squared returns are a poor estimate of latent variance. This caps achievable accuracy for every model.
2. **Effective sample.** Overlapping targets mean roughly one independent observation per five sessions.
3. **Regime concentration.** A few stress episodes dominate squared-error losses. Hence the exclusion cuts in E4.
4. **Holdout power.** Two years is about 100 independent five-day windows and about 25 expected VaR breaches. Holdout tests will often fail to distinguish models. Absence of a significant difference is not evidence of equality.
5. **Sharpe precision.** Standard error is roughly `sqrt((1 + SR²/2) / years)`: about 0.4 over seven years and about 0.75 over two.
6. **DM test assumptions.** With expanding-window estimation and loosely nested models (the three XGBoost feature tiers), the Diebold-Mariano statistic is only approximately normal. Results are read as comparisons of forecasting methods, not of true models. The EWC fixed-smoothing reference assumes homogeneous dependence (covariance stationarity of the loss differential). Volatility regimes violate this, and single extreme observations dominate the statistic under any estimator.
7. **Tree extrapolation.** XGBoost cannot predict beyond the range of training targets.
8. **Multiplicity.** Two experiments, ten models, twelve assets and several metrics create many comparisons. Only the result in 5.5 is confirmatory.
9. **Researcher freedom.** Development results are influenced by design choices made while looking at them, even with nested tuning.
10. **Volatility targeting evidence is contested.** Published out-of-sample gains are fragile. The realistic prior is steadier risk, not a higher Sharpe ratio.
11. **Mincer-Zarnowitz in variance units** is sensitive to outliers. Under realistic GARCH-type data the OLS slope is biased toward zero in finite samples (a predictive-regression bias), and both studied variance estimators over-reject. MZ p-values are therefore exploratory (amended 2026-12-11).

---

## 10. Architecture

### 10.1 Layout

```
vol-engine/
├── pyproject.toml
├── uv.lock
├── README.md
├── PROJECT_STATE.md
├── .gitignore
├── configs/
│   ├── experiment_a.yaml
│   └── experiment_b.yaml
├── docs/
│   ├── SPECIFICATION.md
│   ├── CHANGELOG_SPEC.md
│   ├── DATA_CONVENTIONS.md
│   ├── HOLDOUT_LOG.md
│   └── data_quality/     (report and manifest of the pinned snapshot)
├── src/volengine/
│   ├── config.py
│   ├── logging_setup.py
│   ├── cli.py
│   ├── data/
│   │   ├── sources.py
│   │   ├── validation.py
│   │   ├── cleaning.py
│   │   ├── quality.py
│   │   └── store.py
│   ├── features/
│   │   ├── estimators.py
│   │   ├── target.py
│   │   └── build.py
│   ├── models/
│   │   ├── base.py
│   │   ├── baselines.py
│   │   ├── garch.py
│   │   └── xgb.py
│   ├── validation/
│   │   ├── splits.py
│   │   ├── walkforward.py
│   │   ├── metrics.py
│   │   └── tests_stat.py
│   ├── backtest/
│   │   ├── strategy.py
│   │   ├── engine.py
│   │   └── performance.py
│   ├── risk/
│   │   ├── var.py
│   │   └── coverage.py
│   ├── reporting/
│   │   └── tables.py
│   └── api/
│       ├── app.py
│       ├── schemas.py
│       └── routes.py
├── tests/
├── artifacts/            (gitignored; robustness studies in artifacts/robustness/, write-once, input-hash named)
└── .github/workflows/ci.yml
```

### 10.2 Modules

| Module | Responsibility |
|---|---|
| `config.py` | One typed, immutable config loaded from YAML. A hash of it is stamped on every artifact |
| `logging_setup.py` | One function that configures the package logger (console, optional file) |
| `cli.py` | Pipeline stages as commands: `snapshot`, `features`, `walkforward`, `evaluate`, `backtest`, `var`, `report`. The holdout flag lives here |
| `data/sources.py` | Downloads from yfinance and FRED. The only module that touches the network |
| `data/validation.py` | Pure checks that report findings and change nothing |
| `data/cleaning.py` | Rules D1 to D7: calendar, adjustment, returns, alignment of VIX and the T-bill rate |
| `data/quality.py` | Coverage tables, summary statistics and the Markdown quality report |
| `data/store.py` | Write-once Parquet snapshots, manifest, hashes, verification, and the development-mode truncation at `H` |
| `features/estimators.py` | Pure functions for each volatility estimator and window statistic |
| `features/target.py` | `RVar_t` and the date each label becomes known. The only module that looks forward |
| `features/build.py` | Feature registry and tiers, assembly, write-once feature-set storage |
| `features/quality.py` | Feature quality report |
| `models/base.py` | One protocol: `fit(train)` and `predict(origins) → V`. Justified because ten models share one loop |
| `models/baselines.py` | `rw`, `ewma`, `har`, `har_pooled` |
| `models/garch.py` | `garch`, including fixed-parameter daily filtering between refits |
| `models/xgb.py` | One XGBoost implementation parameterised by feature tier and pooled/per-asset; grid selection, early stopping, smearing |
| `validation/splits.py` | Refit schedule, purge, validation tail, minimum-history rule |
| `validation/walkforward.py` | Runs every model over the splits; writes the predictions table |
| `validation/metrics.py` | Loss functions on the common origin set |
| `validation/tests_stat.py` | Mincer-Zarnowitz, Diebold-Mariano, Holm adjustment |
| `backtest/strategy.py` | Forecast to target weight |
| `backtest/engine.py` | Section 7.3 accounting |
| `backtest/performance.py` | Statistics and bootstrap intervals |
| `risk/var.py` | One-day volatility, quantile methods, VaR series |
| `risk/coverage.py` | Kupiec, Christoffersen, conditional coverage |
| `reporting/tables.py` | Result tables and figures from stored artifacts |
| `api/` | Read-only FastAPI over stored artifacts |

**Predictions table** (one parquet file per experiment): `experiment, model, role, asset, origin_date, target_end_date, var_forecast, var_forecast_1d, realised_var, refit_date, train_label_end, period, config_hash`. The walk-forward writer asserts `train_label_end ≤ refit_date ≤ origin_date` on every row. Everything downstream reads only this table and the return series.

### 10.3 API

Read-only. No training or fitting in any request. Every response includes the snapshot date and config hash. Model results carry their role (`primary` or `secondary`), and endpoints return the primary set unless secondary models are requested explicitly. Holdout results are served only after the holdout run has been logged.

| Endpoint | Returns |
|---|---|
| `GET /health` | Status, snapshot date, config hash |
| `GET /assets` | Coverage report per asset |
| `GET /forecasts/{asset}` | Forecast and realised series, filterable by model, experiment and date range |
| `GET /forecasts/{asset}/latest` | Most recent forecast per model, with its as-of date |
| `GET /models/metrics` | Evaluation metrics and test results |
| `GET /backtest/summary` | Strategy and benchmark statistics |
| `GET /backtest/returns` | Daily strategy returns and held weights |
| `GET /risk/var/{asset}` | VaR series and breaches |
| `GET /risk/var/coverage` | Kupiec and Christoffersen results |

### 10.4 Dependencies

| Package | Purpose |
|---|---|
| pandas, numpy, pyarrow | Time series and parquet |
| yfinance | Price and VIX download |
| xgboost | Main model |
| arch | GARCH(1,1) and stationary bootstrap |
| statsmodels | Development-only verification reference for OLS, HAC covariance, DM and Holm (amended 2026-12-11; the runtime statistics are implemented in `tests_stat.py`) |
| scipy | Distributions and `xlogy` |
| pydantic, pyyaml | Config and API schemas |
| fastapi, uvicorn, httpx | API and test client |
| matplotlib | Figures |
| pytest, pytest-cov, ruff | Tests and linting |

Environment and lockfile managed with `uv`. Python 3.11 and 3.12.

---

## 11. Roadmap and acceptance criteria

Each milestone is complete only when every criterion holds and CI is green. Tests never use the network.

### Milestone 0 — Scaffold and CI
- Package installs from the lockfile on a clean machine.
- `ruff` and `pytest` run in GitHub Actions on Python 3.11 and 3.12.
- Config loads from YAML, rejects unknown keys, and produces a stable hash.
- Logging is configured by one function and is idempotent.
- The CLI installs as `volengine` and can show the validated config and its hash.
- `PROJECT_STATE.md` records what is done, what is verified and what is outstanding.

### Milestone 1 — Data layer
- `snapshot` writes parquet files and a manifest containing hashes, `D_end`, `H` and `S_A`.
- Coverage report lists first and last session, session count, gaps and flagged returns for all twelve assets.
- No asset has rows before its first traded session; a test fails if any price was filled.
- A return spanning a gap is NaN (test on synthetic data with a removed row).
- Adjusted returns across a synthetic dividend and a synthetic split match hand-computed values.
- In development mode, no loaded row is dated on or after `H`.

### Milestone 2 — Features and target
- `RVar_t` matches a hand-computed value on a five-return example.
- Each estimator matches a hand-computed value.
- Perturbation test: changing any input after session `t` leaves every feature at or before `t` unchanged.
- Perturbation test: the target at `t` changes if and only if a return in `t+1 … t+5` changes.
- Cross-sectional features use exactly the nine fixed ETFs.
- An origin with missing VIX is absent from the full feature set and counted.

### Milestone 3 — Walk-forward harness, baselines, metrics
- For every split, the last training label end date is at or before the refit date, and the fit portion ends five sessions before the validation tail.
- No asset receives a forecast with fewer than 756 usable label rows.
- `rw`, `ewma`, `har` and `har_pooled` produce a predictions table that passes the schema assertions.
- All models share an identical origin set per asset after intersection; dropped origins are reported by cause.
- Every metric matches hand-computed values on a toy table.
- Diebold-Mariano: on simulated equal-accuracy forecasts with MA(4) errors, the 5% rejection rate lies between 3% and 8% over 2,000 seeded replications. **Amended 2026-12-11:** at least five seeds × 2,000 replications; `n ∈ {500, 1,200, 2,000, 4,000}`; five designs (independent, MA(4) overlap, squared-error MA(4), AR(1)-then-MA(4), GARCH-t-then-MA(4)); the pooled rate must lie in [3%, 8%] in every cell. Met by the EWC test on seeds not used to select it.
- Mincer-Zarnowitz recovers `a=0, b=1` within tolerance on simulated unbiased forecasts. (Its p-values are exploratory; see section 6.)

### Milestone 4 — GARCH(1,1)
- On simulated GARCH(1,1) data (seeded, 5,000 observations), fitted parameters are within stated tolerances of the true ones.
- The five-day forecast equals the sum of the one- to five-step variances from the analytic recursion.
- Between refits, parameters are unchanged while the forecast responds to each new return.
- A forced non-convergence reuses the previous parameters and increments the reported count.

### Milestone 5 — XGBoost
- Two runs with the same seed give bit-identical predictions.
- Early stopping, grid selection and smearing use only the validation tail (asserted by date).
- Each model receives exactly its tier's features: `xgb_close` and `xgb_close_asset` features 1 to 7, `xgb_ohlc` features 1 to 9 (asserted by column list).
- Per-asset models are trained on rows of one asset only (asserted).
- Every prediction row carries the correct role, and primary and secondary results are written to separate tables.
- Perturbation test: changing data after a refit date leaves that refit's model and its forecasts' training inputs unchanged.
- Full development-period metrics, Mincer-Zarnowitz and Diebold-Mariano tables are produced for all ten models in views 1, 2 and 3.
- The target-form decision (5.4) is made and recorded in the changelog.

### Milestone 6 — Backtest
- A hand-worked six-session example reproduces every line of section 7.3 to 1e-12.
- With `h = 1`, the engine reproduces SPY's simple returns exactly, with zero turnover after the first trade.
- Perturbation test: the weight held in session `s` is unchanged by any change to data after session `s−2`.
- With zero cost and zero spread, held weight below 1 earns exactly `rf` on the cash fraction; above 1, financing is charged on exactly `h − 1`.
- Held weight never exceeds the cap.
- Performance statistics match hand-computed values on a toy series.
- Bootstrap intervals are reproducible from the seed.
- A test asserts the offset in 7.2: the forecast made at `t` is scored against sessions `t+1 … t+5`, and its weight is applied to session `t+2` only.
- Development-period results exist for five strategies, buy-and-hold, constant-exposure benchmarks and the full sensitivity grid.

### Milestone 7 — VaR and coverage tests
- Kupiec: `T=1000, N=50` gives `LR = 0`; `T=250, N=0` gives `LR = 25.65` (to two decimals); `N=T` is finite; `T=0` returns NaN with a status.
- Christoffersen matches a hand-computed value on a short sequence and returns NaN with a reason when undefined.
- On simulated i.i.d. normal returns with known volatility (seeded), the breach rate lies within the 95% binomial band and Kupiec does not reject.
- On simulated returns with deliberately understated volatility, Kupiec rejects.
- Quantile `q_t` uses only sessions at or before `t` (perturbation test) and VaR starts only after 250 out-of-sample sessions.
- Development-period coverage tables exist for every model and quantile method.

### Milestone 8 — API
- Every endpoint returns schema-valid responses from fixture artifacts.
- Unknown asset or model returns 404; invalid dates return 422.
- No code path in the API imports a model-fitting module (asserted by import test).
- Holdout results are not served unless the holdout log exists.

### Milestone 9 — Freeze, holdout, report
- Deferred robustness comparison (amended 2026-12-11): model-native eligibility (each model trains on rows where its own inputs and the target are valid) against the common full-tier convention, on identical evaluation origins.
- Git tag `spec-frozen` exists and CI is green on it.
- The holdout run executes once; `HOLDOUT_LOG.md` records commit, config hash and time.
- The report presents the primary result (5.5), all three views, development and holdout separately, the sensitivity grid, and section 9 in full.
- Every number in the report is regenerated from artifacts by one command.
- An end-to-end run on synthetic data passes in CI.
