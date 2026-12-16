# Final holdout protocol (milestone 9)

**Status:** written and committed on 2026-12-12, **before any holdout observation is loaded, evaluated or inspected** by this project's code. It restates the frozen specification (`docs/SPECIFICATION.md`) and the approved amendments (`docs/CHANGELOG_SPEC.md`) for the holdout run.
- It introduces **no new hypothesis, model, feature, metric or parameter**.
- Where the specification leaves an operational detail open, the reading is marked **[convention]**, and it extends an existing development convention without changing it.
- Anything not stated here is governed by the specification and the method documents:
  - `docs/XGBOOST.md`;
  - `docs/GARCH.md`;
  - `docs/BACKTESTING.md`;
  - `docs/VAR.md`;
  - `docs/DATA_CONVENTIONS.md`;
  - `docs/robustness/*.md`.

**Nature of the holdout.** This is a **reserved historical holdout, not a prospective experiment** (H5).
- **When it was designed.** The project was designed in November–December 2026, after most of the holdout period (2024-11-14 to 2026-11-13) had happened. General knowledge of how markets behaved in 2024–2026 was available to the people who designed it.
- **What the code guarantees.** No holdout row was loaded by any development stage (H2). No holdout outcome informed any choice of model, feature, target form, tuning grid, strategy parameter or risk method.
- **What it does not guarantee.** Prior knowledge of the period is not excluded.

## 1. Data, configuration and code

| Item | Value |
|---|---|
| Snapshot | `20261117T001257Z-a6bcd8bb` (cutoff 2026-11-16, created 2026-11-17 00:12:57 UTC) |
| Clean dataset SHA-256 | `fb185f169ae489547ab94108c3ae35e4b921e9a99834c08fba55e17b9068eb37` |
| Raw dataset SHA-256 | `a6bcd8bba739b20e6503c623b0c74a10d9e7b28a750a3d7502ce369c6b53ee3d` |
| Experiment A config hash | `d937a1d3f9e36dc5b71f28985160a8c3ccd0ec93eafe4f946bb2735e8ffb6616` (`configs/experiment_a.yaml`) |
| Experiment B config hash | `fa4645b65f351d772410c862938a86d6ee476146419b48e169e080eb5ba00544` (`configs/experiment_b.yaml`) |
| `D_end` | 2026-11-13 (last completed session in the snapshot) |
| `H` (holdout start) | 2024-11-14 (first session after `D_end − 2 years`) |
| `S_A` / `S_B` | 2016-11-14 / 2005-01-03 |
| Environment | Python 3.12 (canonical), dependencies from `uv.lock` |

The configs are **not edited**. The holdout run reads the same configs, so it carries the same config hashes. The run mode is recorded in each artifact's identifier (`…-holdout`) and in its manifest (`includes_holdout: true`). A rerun must use the same snapshot, configs and locked environment.

**Code freeze.**
- The holdout run is executed from a clean, committed tree.
- The commit is tagged `spec-frozen`, a **local** tag required by H3. It is not pushed and is not a release tag.
- The commit, config hashes, snapshot id, start and finish times, and artifact ids are written to `docs/HOLDOUT_LOG.md`.
- The only code added for milestone 9 is the plumbing that lets the existing stages read the full snapshot and select the holdout period. No model, feature, target, tuning, strategy or risk function is changed. The diff is listed in the log.

## 2. Periods and origin eligibility

- **Holdout origins (H1):** every origin `t ≥ H`.
- **Development origins:** `t + 5 < H`, as in development.
- **The boundary gap.** Origins with `t < H ≤ t + 5` (the last five development-calendar sessions, 2024-11-07 to 2024-11-13) belong to **neither** period's forecast evaluation, because their targets straddle the boundary. They are forecast and counted.
- **Target maturity (T2).** A holdout origin is evaluated only if its target is complete: `t + 5 ≤ D_end`. The last evaluable origin is the fifth session before `D_end` (2026-11-06). Origins after it are forecast but not scored, and are reported with status `beyond_data_end`.
- **Common origins (V6).** For each asset and experiment, the evaluation set is the intersection of holdout origins at which all ten frozen models have a valid forecast and a `status = ok` target. Exclusions are counted by cause.

## 3. Continuous walk-forward (adaptive refitting under frozen methodology)

As approved on 2026-12-10, the holdout uses **the same predetermined walk-forward procedure**, which continues through the holdout. The following are frozen:
- model families and definitions (4.2, M0–M7);
- features and tiers (4.3, F1–F2);
- target transforms (T4; `xgb_full` target `ln(RV_t / RV22_t)`, decided under 5.4);
- the back-transform with Duan smearing (M2);
- the tuning grid and procedure (M3);
- seeds and determinism (M4);
- the refit schedule (V1);
- purge (V2);
- validation tail (V3);
- window rules (V4);
- minimum history (V5).

What adapts, as in development, is only the estimation at each refit:
- Each model is **refitted at every scheduled refit date `R`** on rows whose labels have matured by `R` (`t + 5 ≤ R`).
- The XGBoost grid point is re-selected every 252 sessions (every 12th refit), counted on the same global refit sequence. The round count and smearing factor are re-estimated at every refit, using only the validation tail available at `R`.
- GARCH parameters are re-estimated at each refit and fixed between refits, while the variance filter updates daily (M1 applies).
- EWMA updates daily; HAR and `har_pooled` are refitted by OLS.

**Rules.**
1. **No future data.** No holdout observation after `R` is used to fit, tune, select or back-transform the model used for origins in `R … R+20`.
2. **No re-selection on holdout results.** No model, variant, grid, target form or parameter is chosen, changed or dropped because of holdout performance.
3. **Continuity across the boundary.** The global schedule is anchored exactly as in development (`build_schedule`: the first session at which any asset has 756 eligible rows) and continues every 21 sessions. Features are built over the continuous full calendar with the same 66-session look-back, so a holdout origin's features include the development sessions before it. Nothing is reset at `H`.
4. **Pre-boundary equality check.** Because every forecast at an origin `t < H` uses only data up to `t` and labels matured by its refit date, a full-calendar run must reproduce the stored development forecasts exactly for every development origin, model and asset. Any difference is a material discrepancy: stop and report it (pre-holdout verification, section 10).

**Models run** (both experiments, unchanged definitions): the ten frozen models, plus every robustness model stored in development:
- `garch_rolling`, `garch_tol`, `har_log`, `har_rolling`;
- `xgb_full_enc`, `xgb_full_vixlag`, `xgb_full_rolling`;
- in experiment A only, the two 5.4 target candidates `xgb_full_log_rv` and `xgb_full_log_ratio`.

Robustness models never enter V6 and are evaluated only in separately identified robustness evaluations (M0a).

## 4. Roles

- **Primary:** `rw`, `ewma`, `har`, `garch`, `xgb_full`. These are the only models used in strategies and VaR (M0, R0, 7.4).
- **Secondary:** `xgb_close`, `xgb_ohlc` (feature ablation); `har_pooled`, `xgb_close_asset`, `xgb_full_asset` (pooling decomposition).
- **Robustness:** as listed in section 3.
- **Diagnostic:** `garch_5d` (VaR only, a robustness diagnostic).

Roles are read from the stored manifests and never changed.

## 5. Forecast evaluation (section 6, E1–E4)

**Metrics** (computed from the predictions table only):
- QLIKE and variance MSE, which are the ranking metrics (E1);
- volatility RMSE and MAE, which are reported but not used for ranking;
- aggregate metrics are the equal-weight mean of per-asset metrics.

**Diebold–Mariano.**
- Primary inference is EWC with `B = floor(0.4·n^(2/3))` and Student t(B) critical values, two-sided.
- The legacy Bartlett/E2/HLN test is a sensitivity comparison, Holm-adjusted separately.
- Families (E3): primary (`xgb_full` against `rw`, `ewma`, `har`, `garch`), feature ablation, and pooling decomposition. Each is Holm-adjusted within its (method, family, scope, loss), on QLIKE and variance-MSE losses, per asset and pooled.

**Mincer–Zarnowitz.** Coefficients and R² are reported. Every p-value is **exploratory**.

**Views.**
1. A on A's holdout origins.
2. B restricted to A's holdout origins: the only valid A-against-B comparison.
3. B on its holdout origins.

**Cuts** (E4, as produced by the existing evaluation report): per asset, per view and by calendar year. Holdout and development are reported separately.
- **Crisis-window exclusions:** the fixed windows (2008-09 to 2009-03, 2020-02-20 to 2020-04-30) contain no holdout origin. This is stated, not replaced.
- **Non-overlapping subsample:** every fifth origin.

**Robustness evaluations.** Run on their own common origins, as in development, and identified separately.

## 6. Primary research hypothesis (5.5): the only confirmatory result

- **Comparison:** SPY, experiment A, holdout origins (view 1), QLIKE loss: `xgb_full` against `garch`, and `xgb_full` against `har`.
- **Test:** EWC Diebold–Mariano, two-sided, `H0: E[QLIKE(xgb_full) − QLIKE(other)] = 0`. The test uses the Holm-adjusted p-value within the primary family on SPY for QLIKE (four comparisons: against `rw`, `ewma`, `har`, `garch`), at the 5% level.
- **Reading the result.**
  - A rejection with a negative mean differential means `xgb_full` had lower holdout QLIKE than that benchmark.
  - A rejection with a positive differential means it had higher QLIKE.
  - Non-rejection means the holdout does not distinguish the two. It is **not** evidence of equal accuracy (9.4).
- **Size.** With about 495 overlapping five-day targets (about 100 independent windows), power is limited. This is stated with the result.

Every other number is **secondary or exploratory**, including other assets, experiment B, other losses, MZ, strategies and VaR.

## 7. Economic backtest (section 7, `docs/BACKTESTING.md`)

**Frozen parameters (7.1):**

| Parameter | Value |
|---|---|
| Asset | SPY |
| Target volatility | 10% |
| Leverage cap | 1.5 |
| Execution lag | 1 |
| Cost | 1 bp per unit turnover |
| Borrowing spread | 50 bp |
| Day count | ACT/360 on DTB3 of `s − 1` (S1) |

The accounting is unchanged: `h_s = w*_{s−2}`, drifted weights, turnover against the drifted weight, and the net return formula of 7.3.

**Strategies and benchmarks.**
- One strategy per primary model.
- Buy-and-hold.
- Constant exposure at each strategy's ex-post mean holdout weight: an attribution benchmark.

**Views.** As in milestone 6: A; B on A's holdout origins as a fresh simulation; B.

**[convention] Portfolio initialisation at the holdout boundary.** The primary holdout simulation is a **fresh portfolio**, following S4 and `docs/BACKTESTING.md` section 4 exactly, applied to the holdout common origins `t_0 … t_L`:
- At the close of `t_0` (the first holdout common origin) it holds all cash with NAV 1. Session `t_0 + 1` earns `rf`.
- The first trade is at the close of `t_0 + 1`, to `w*_{t_0}`, and is charged.
- Accounting sessions run from `t_0 + 1` to `t_L + 2`. The final NAV is marked to market with no liquidation cost.

As a secondary, pre-declared comparison, the **continuous slice** is also reported: a strategy run from each view's first development origin through the end of the holdout, restricted to the holdout accounting sessions and rebased to 1. It is already invested on the first holdout session, with no initial purchase, as in the milestone 6 continuous-slice convention.

**Statistics (7.5).** CAGR, volatility, Sharpe on excess returns, Sortino, maximum drawdown, Calmar, skewness, kurtosis, worst session, held weights, turnover, costs, financing, and target tracking, including the rolling 66-session volatility.

**Inference (S6).** Stationary bootstrap with mean block 21, 10,000 resamples and seed 20261116, paired against buy-and-hold, with 95% percentile intervals for Sharpe and for Sharpe differences. Chunking is the same as in development.

**Not re-run on the holdout.**
- The sensitivity grid (7.6), which is defined on the development period and is never used to change parameters.
- The publication-lagged financing run and the `garch_tol` strategy robustness run are re-run on the holdout as robustness rows, exactly as defined in milestone 6.

**Power.** About two years is roughly 500 sessions, and the Sharpe standard error is about 0.75 (9.5). No Sharpe difference is expected to be distinguishable from zero. This is stated with the results.

## 8. VaR (section 8, `docs/VAR.md`)

**Method.** One-day 95% VaR for each asset (headline SPY), formed after 16:15 ET on `t` for session `t + 1`.
- **One-day variance:** `garch` and `ewma` use their native one-step variances; `rw`, `har` and `xgb_full` use `V_t / 252` (R1).
- **Mean:** zero.
- **Quantile:** filtered historical simulation (R3). The baselines are the normal quantile and rolling-250 HS.
- **Diagnostic:** `garch_5d`.

**[convention] Residual history across the boundary.** The residual history is **not reset at `H`**.
- `q_t` uses every past out-of-sample residual `z_s` observed by the close of `t`, development and holdout alike, from the asset's first V6 origin in the continuous full-calendar run.
- The development residuals in this run are recomputed from the reproduced development forecasts. Under the equality check of section 3, they equal the stored ones.
- The full-calendar V6 set additionally contains the five boundary origins whose targets have now matured. Their residuals are eligible from the close at which they are observed, as for any origin (VAR.md 12.2).

**Holdout VaR evaluation set.** Origins `t ≥ H` in the evaluation set (warm-up satisfied, next return valid, HS defined).
- **Views:** A; B on A's dates (the slice of B's continuous series); B.
- **Combined:** K4 also asks for development, holdout and combined. "Combined" is every evaluated session of the continuous full-calendar run. It is reported as a secondary table.

**Tests and loss.**
- Kupiec, Christoffersen independence (calendar-adjacent transitions) and conditional coverage, with undefined cases returning NaN plus a status.
- Pinball loss is descriptive.
- **Power:** about 500 sessions and about 25 expected breaches per asset (9.4). **Failure to reject is not evidence of correct calibration.**

## 9. Missing or invalid forecasts

The development rules apply unchanged:
- **Walk-forward:** a model with no forecast at an origin records a `no_forecast` reason; nothing is filled.
- **Evaluation:** the common-origin intersection removes the origin, and the exclusions are counted by cause.
- **Assertions:** a non-finite or non-positive variance forecast raises an error and stops the run.
- **Strategy:** a missing signal means no trade at that close (`no_signal`, counted).
- **VaR:** an invalid variance excludes the origin for all models (`invalid_variance`, counted).

If the holdout run raises on any of these, it stops and is reported. Nothing is patched.

## 10. Pre-holdout verification (before any holdout result is computed)

1. **Hashes.** Snapshot hashes and config hashes are verified.
2. **Environment.** The canonical Python 3.12 environment is in sync with `uv.lock`.
3. **Artifacts.** Every earlier artifact is unchanged (SHA-256 lists and manifests).
4. **Code.** The holdout code paths match this protocol (code review and tests).
5. **Features.** The full-calendar feature set equals the development feature set on every development row (`date < H`) and every column, and its holdout rows use the same functions.
6. **Targets.** Target maturity, purge and training eligibility are re-asserted at every refit.
7. **Schedule.** The full-calendar refit schedule equals the development schedule on every development refit and continues at 21-session spacing.
8. **Forecasts.** The full-calendar forecasts at every development origin equal the stored development forecasts, for every model and both experiments. They are compared by value; a difference is a discrepancy.
9. **Residuals.** VaR residual continuity is checked: the development-origin VaR rows of the full run equal the stored development VaR on its evaluated sessions.
10. **Execution history.** The execution history is audited for unintended holdout access, with its limits disclosed.
11. **Tests.** All tests pass.

Item 5 loads the holdout feature rows, and item 8 computes holdout forecasts. Neither scores a forecast against a holdout outcome. **No holdout metric, strategy return or VaR breach is computed or viewed until items 1–11 pass.** If a material discrepancy is found, the run stops and it is reported.

## 11. Execution and reproducibility

- **The run.** The holdout run is executed once from the tagged clean commit, in the canonical environment. It writes new write-once artifacts:
  - `features/<E>-<hash>-holdout`;
  - `predictions/<E>-<hash>-holdout/<model>`;
  - `evaluation/holdout-…`;
  - `backtest/holdout-…`;
  - `var/holdout-…`;
  - `robustness/evaluation-holdout-…`.

  Development artifacts are never modified.
- **Determinism check.** A second, deterministic rerun with identical inputs and code checks the content hashes. It is permitted for reproducibility only.
- **After the run (H4).** Only bug fixes are permitted. A genuine implementation bug is disclosed, the original artifacts are preserved, and work stops for review before any corrected result is produced.

## 12. Reporting structure

1. Provenance and the holdout log.
2. **The primary result (section 6)**, stated first with its limitations.
3. Forecast accuracy: three views, per asset and aggregate, DM with Holm, the legacy sensitivity test, exploratory MZ, coverage and exclusions, and robustness models in separate tables.
4. Economic results: fresh holdout portfolio, the continuous slice, benchmarks, bootstrap intervals, and financing and `garch_tol` robustness.
5. VaR: coverage tests per view, model and method, pinball loss, combined coverage, and eligibility.
6. Development against holdout, side by side and labelled. No result is re-labelled after the fact.
7. Statistical limitations (section 9 of the specification, in full), including power and prior knowledge of the period.

All negative and null results are reported.
