# GARCH(1,1): mathematical specification and conventions (milestone 4)

Written before implementation. This document applies the frozen specification:
- 4.2: `garch`, M1;
- 5.1: V1, V4, V5;
- 10.2: `models/garch.py`, the predictions table.

Where the frozen text is silent, the choice made here is marked **[choice]**, with the reason.

## 1. Model

| Item | Convention |
|---|---|
| Returns | `r_t = ln(P_t / P_{t−1})` from adjusted closes (D2). Read from the feature table's `cumret_1` column, which equals the data layer's `log_return` (asserted in tests) |
| Numerical rescaling | `y_t = 100 · r_t` (percent log returns), as frozen in 4.2 (`models.garch_return_scale = 100`). All variances inside the model are in percent², and are divided by `100² = 10⁴` on output |
| Conditional mean | Zero: `y_t = ε_t` (4.2). No mean is estimated |
| Innovations | `ε_t = sqrt(h_t) z_t`, `z_t` iid N(0, 1). Gaussian quasi-maximum likelihood (QMLE); the estimates remain consistent under non-normal `z` if the variance equation is correct |
| Variance recursion | `h_t = ω + α ε²_{t−1} + β h_{t−1}`. `h_t` is the variance of `y_t` given information through `t − 1` |
| Parameter constraints | `ω > 0`, `α ≥ 0`, `β ≥ 0` (positivity of `h_t`) |
| Stationarity | `α + β < 1` (covariance stationarity). The unconditional variance is `σ̄² = ω / (1 − α − β)` |
| Estimation | `arch.arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")`. Estimation uses `arch` 9.0.0's SLSQP optimiser with its default starting values (a grid search) and default tolerance **[choice: library defaults, recorded per fit]** |
| Initialisation (backcast) | `arch`'s default backcast: `b = Σ_{i<75} w_i y_i² / Σ w_i` with `w_i = 0.94^i` over the first `min(75, n)` observations of the estimation sample. `arch` sets `h_1 = ω + (α + β)·b`, which treats `ε²_0` and `h_0` both as `b`. The same convention is used when the filter is reconstructed |

## 2. Indexing at an origin

At the close of session `t` (origin `t`):

- **Final observed return:** `y_t`, dated `t`.
- **Filtered variance:** `h_t`, the variance of `y_t`, built from returns through `t − 1`.
- **First forecast:** `h_{t+1|t} = ω + α y_t² + β h_t`, the variance of `r_{t+1}`, the first return of the target window.
- **Multi-step:** `h_{t+k|t} = ω + (α + β) h_{t+k−1|t}` for `k = 2..5`. Equivalently `h_{t+k|t} = σ̄² + (α + β)^{k−1} (h_{t+1|t} − σ̄²)`.
- **Five-session forecast (target units):**

  ```
  V_t = (252 / 5) · Σ_{k=1..5} h_{t+k|t} / 10⁴
  ```

  This matches `RVar_t = (252/5) · Σ_{i=1..5} r²_{t+i}` term by term: `E_t[r²_{t+k}] = h_{t+k|t} / 10⁴`. The fifth-day variance and the one-step variance are **not** substituted for the five-day sum.
- **One-step variance (stored for VaR, R1):** `var_1d_t = h_{t+1|t} / 10⁴`, in **daily decimal log-return variance**, not annualised. `sqrt(var_1d)` is the one-day volatility of `r_{t+1}`.

## 3. Estimation sample and eligibility

Four notions are kept apart:

| Notion | Meaning for GARCH |
|---|---|
| Supervised training eligibility (5.1, V2) | Feature-and-label rows with full-tier features valid, target `ok`, `target_end_date ≤ R`. **Not used by GARCH's likelihood**: GARCH is not fitted to labels |
| GARCH return-history availability | Every daily return of the asset dated on or before the refit date `R` and on or after the experiment start (boundary rule 5.2). Each is observed by the close of `R`. No forward-label purge applies, because the likelihood contains no `RVar` label |
| Common forecast eligibility | The asset is active at `R` under V5 (at least 756 training-eligible label rows, the same rule as every model). The model's own inputs at `t` exist: a parameter set and a filtered state with no missing return between the fit and `t` |
| Evaluation eligibility | The origin is in the common set (V6) and its target was observed |

- **Contiguity.** The estimation sample is the longest run of consecutive non-missing returns that ends at `R` (D4: a return spanning a gap is NaN, and no gap is closed). Rows are **not** dropped because their full-tier features are invalid: missing VIX or burn-in rows still contribute their returns. In the pinned snapshot the only missing returns are the listing sessions of XLC (both experiments) and XLRE (B). So in practice the sample is the asset's full visible history.
- **Minimum length [choice].** At least 756 returns, the same number as V5. A shorter contiguous sample is a fit failure (`insufficient contiguous returns`). V5 already guarantees this unless a gap occurs.
- **Return at `R` missing.** This is a fit failure (`no return at refit date`): the filter would have no state at `R`.
- **Windows (V4):**
  - `garch` (primary): expanding, the whole contiguous run ending at `R`.
  - `garch_rolling` (role `robustness`): the last 1,260 returns of that run, or the whole run if it is shorter. V4 specifies the rolling run for experiment B. It is also run in A as additional information; in A, rolling differs from expanding only once an asset has more than 1,260 returns. The supervised models' rolling run (V4 for HAR and XGBoost) is not part of this milestone.

## 4. Refits and daily filtering

- **Schedule.** The global 21-session schedule (V1), shared with all models. The model fitted at `R` forecasts origins `R, …, R+20` of the active assets.
- **At `R`:**
  1. Estimate `θ = (ω, α, β)` on the sample.
  2. Reconstruct the filter path with `arch`'s backcast convention (section 1).
  3. Keep `h_R` and `y_R`.
- **Between refits:** `θ` is fixed. For each origin `t` in the block, the state is advanced with the newly observed returns:

  ```
  h_{s+1} = ω + α y_s² + β h_s,   s = R, …, t
  ```

  This gives `h_{t+1|t}` and the forecast. The state is never frozen at `R`. A missing return inside the block makes the state undefined from then until the next refit (reason `inputs_missing`). This does not occur in the pinned snapshot.
- **Causality.** The forecast at `t` uses only returns dated `≤ t` and parameters estimated from returns dated `≤ R ≤ t`.

## 5. Failed fits (M1)

**Checks after each fit:**
1. Optimiser convergence: `convergence_flag == 0`.
2. Finite parameters.
3. `ω > 0`, `α ≥ 0`, `β ≥ 0`.
4. `α + β < 1` (stationarity).
5. Strictly positive, finite filtered variances over the sample.

Any violation, or an exception raised by `arch`, is a failed fit with its reason. Parameters are never clipped, and no other model's forecast is substituted.

| Situation | Action |
|---|---|
| First fit of an asset fails (no valid parameters yet) | No GARCH forecast for that asset's block (reason `fit_failed`) until a fit succeeds |
| A later fit fails | Reuse the last valid `θ` (from refit `R₀`). The filter is rebuilt on the current sample with the reused `θ` and keeps updating daily |
| Recorded per prediction | Parameter estimation date `R₀`; reuse flag; parameter age in sessions (`t − R₀`) |
| Recorded per fit | Status and reason, plus the counts per asset in the report |

## 6. Prediction storage

`garch` and `garch_rolling` write the standard columns (`V` as above, `floored = False`, since no floor applies) plus these extra columns:

| Column | Meaning | Units |
|---|---|---|
| `var_1d` | `h_{t+1|t} / 10⁴` | daily decimal log-return variance, not annualised |
| `param_date` | refit date at which the parameters in use were estimated | date |
| `params_reused` | the refit governing `t` failed and older parameters are in use | bool |
| `param_age` | master-calendar sessions from `param_date` to `t` | sessions |
| `est_rows` | returns in the estimation sample of the parameters in use | count |

The manifest records `schema_version = 2` and the list of extra columns. Baseline artifacts (`schema_version = 1`) are not rewritten. Parameters, log-likelihood, backcast, sample dates, optimiser iterations and messages are stored per fit in `fits.parquet` (`coefficients` JSON).

## 7. Tests (offline)

- Hand-calculated recursion and five-step forecasts, plus annualisation and the ×100 scaling.
- Agreement with `arch`:
  - filtered path (`conditional_volatility`);
  - `forecast(horizon=5)`;
  - `fix(params)` on an extended sample for daily filtering.
- Daily state updates between refits.
- Validity checks.
- Forced first-fit failure, and later failure with reuse.
- Contiguous samples, late listing, and expanding versus rolling windows.
- No use of targets.
- Perturbation and truncation, and reproducibility.
- Parameter recovery on seeded simulated GARCH data (5,000 observations), with tolerances based on the asymptotic standard errors rather than exact recovery.

## 8. Computational pilot (run before the full experiments, 2026-12-11)

**Setup.**
- Machine: Apple M3 (8 cores), macOS, Python 3.12.16, `arch` 9.0.0, numpy 2.5.5, scipy 1.18.1.
- Three refits per experiment (first, middle, last), all active assets, both windows.
- Fit and forecast times were measured and projected to the full schedule. No artifact was written.

| Run | Refits | Fits in total | Seconds per fit | Projected total |
|---|---|---|---|---|
| A `garch` | 57 | 664 | 0.047 (includes the one-off `arch` import) | about 32 s |
| A `garch_rolling` | 57 | 664 | 0.007 | about 6 s |
| B `garch` | 199 | 2,096 | 0.008 | about 18 s |
| B `garch_rolling` | 199 | 2,096 | 0.005 | about 13 s |

**Findings.**
- Forecasting costs about 25 µs per origin.
- Peak resident memory was about 360 MB, almost all of it the loaded data.
- None of the 134 pilot fits failed.
- Each refit fits every active asset exactly once, and forecasts reuse the stored filter state. There is no repeated fitting.
- The full runs are therefore made serially in a single process, with no parallelism and no thread oversubscription.

**Reproducibility limitation.** The estimates come from an iterative optimiser (SLSQP in scipy, called by `arch`). Repeated runs in one environment are bit-identical (tested). Across numpy, scipy or `arch` versions, or across platforms, the estimates can differ at the level of the optimiser tolerance. The stored manifests therefore record the environment, and cross-version comparisons should use tolerances, not exact hashes.

## 9. Milestone 4 close-out confirmations (2026-12-11)

*This section reported research results and is omitted from this public edition.*

