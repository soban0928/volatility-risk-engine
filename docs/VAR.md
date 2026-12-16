# One-day 95% VaR and risk backtesting: specification (milestone 7)

Written on 2026-12-12, **before implementation and before any VaR result exists**. It interprets frozen specification section 8 (8.1–8.3, R0–R4, K1–K4), section 2's return definitions, rules D1–D4, the V6 common-origin rule and the milestone 7 acceptance criteria. Choices the frozen text leaves open are marked **[convention]**. They are fixed here and listed in `docs/CHANGELOG_SPEC.md`. None changes a frozen parameter or a stored forecast.

The frozen parameters are in `configs/experiment_*.yaml`, `var` block:
- confidence level 0.95, so the tail probability is `α = 0.05`;
- minimum residual history 250;
- plain historical-simulation window 250.

## 1. Scope and forecast target

- **Target: asset returns.** VaR is forecast for the **simple total return of each asset**: SPY (the headline) and the eleven sector ETFs (8.1 "for each asset").
- **Not strategy returns.** Section 1 places "VaR of the strategy portfolio itself" out of scope. Milestone 6's strategy returns are therefore **not** a VaR target. Nothing here substitutes one for the other.
- **Models (R0).** The primary set only: `rw`, `ewma`, `har`, `garch`, `xgb_full`. Roles are read from each stored prediction manifest, and any other role is rejected.
- **Forecasts.** Read only from the verified prediction store. Nothing is refitted, capped, recalibrated or re-smeared.
- **Development data only.** No holdout row is loaded.

## 2. Notation and timing

| Symbol | Meaning |
|---|---|
| `t` | Forecast origin: a session on SPY's master calendar (D1); data through the close of `t` |
| `t+1` | The next session on the calendar. The VaR forecast is for the return over close `t` → close `t+1` |
| `R_{t+1}` | Simple total return of the asset over session `t+1`: `P_{t+1}/P_t − 1`, adjusted close (section 2). NaN if the asset lacks either close (D4) |
| `V_t` | Stored annualised five-session variance forecast from origin `t` (log-return units, window `t+1 … t+5`) |
| `σ̂²_{t+1}` | One-day conditional variance for session `t+1`, formed at the close of `t` (section 3) |

**Timing.**
- **Availability.** `V_t` is available after 16:15 ET on `t`, as in milestone 6.
- **Formation.** The VaR for session `t+1` is formed at the close of `t`.
- **Horizon.** One session, close `t` → close `t+1`.

**Contrast with milestone 6.** The milestone 6 trading convention holds `w*_t` only in session `t+2`, a one-session **execution** delay for trading at the close. VaR is a risk **forecast** of the asset's next-session return, not a trade, so **no execution delay is applied**. `VaR_{t+1}` is scored against `R_{t+1}`, the first session in `V_t`'s window. This is exactly frozen 8.1 ("forecast at the close of `t` for session `t+1`").

## 3. One-day conditional variance (R1)

| Model | `σ̂²_{t+1}` | Source and units | Status |
|---|---|---|---|
| `garch` | `var_1d_t` | Stored column: `h_{t+1|t} / 100²`. The arch library works with returns ×100 (variance in %²), and division by `100²` gives a **daily variance of the decimal log return**. Native one-step forecast | Exact one-step model forecast |
| `ewma` | `V_t / 252` | The stored `V_t = 252·S_t`, where `S_t = 0.94·S_{t−1} + 0.06·r_t²` is the EWMA variance of `r_{t+1}` (`models/baselines.py`, `Ewma.predict`). Under the frozen flat-horizon definition `E_t[S_{t+k}] = S_t`, so `V_t/252 = S_t` **exactly**: the native one-step forecast, not an approximation | Exact one-step model forecast |
| `rw`, `har`, `xgb_full` | `V_t / 252` | `V_t / 252` is the **average** daily variance over `t+1 … t+5` | **Approximation** (section 3.1) |

`σ̂_{t+1} = sqrt(σ̂²_{t+1})`. All quantities are daily and decimal.

**Verification.** In the run, before any VaR is computed:
- For `ewma`, `V_t/252` is checked against the project's own `ewma_state` recursion on the stored returns. This uses the same function and is a check, not a second pipeline. A pre-implementation check on SPY found a maximum absolute difference of 4.3e-19 in both experiments.
- For `garch`, `var_1d` is checked to be finite and positive at every origin used.
- The ratio `252·var_1d / V` is reported. It is not 1, because the five-day sum includes mean reversion; the pre-implementation median for SPY was 0.97–0.98.

### 3.1 The flat-horizon approximation for `rw`, `har` and `xgb_full` (8.2)

These models forecast the five-session average. Using `V_t/252` as next-day variance **assumes conditional variance is flat over `t+1 … t+5`**. It is not an exact one-day conditional variance forecast. Its limitations:
1. **Mean reversion.** After a shock, next-day variance exceeds the five-day average, so the approximation understates next-day risk. In calm periods it overstates it.
2. **Rapid changes.** When volatility changes quickly (the onset of a crisis, or the first days of a recovery), the error is largest and **time-varying**.
3. **Training objective.** The models are trained on five-day loss, not one-day loss.
4. **Scheduled events.** Single-day events inside the window are averaged away.
5. **FHS absorbs only constant error.** It absorbs a constant scale error but not a time-varying one; that appears as clustered breaches.
6. **Joint rejection.** A rejection for these models is a joint rejection of the forecast, the scaling and the quantile method (8.2 point 6).

**[convention] Diagnostic `garch_5d`.** To measure the effect of the approximation on one model, the run adds a diagnostic series `garch_5d`: GARCH's own stored `V_t / 252`, with the identical quantile methods. It is compared with `garch` (native `var_1d`). It is labelled a diagnostic, is not in R0's primary comparison, and is never promoted. `ewma` needs no such check: its native and scaled forecasts coincide.

### 3.2 Log versus simple returns

All variance forecasts are for **log** returns. Frozen section 2 makes **simple** returns `R` the VaR P&L, and R3 defines `z_s = R_s / σ̂_s`. Both are applied as frozen:
- residuals and breaches use `R`;
- no conversion is made between log and simple returns.

For daily returns `R − r ≈ r²/2`, at most about 5e-3 on a 10% day. Any resulting scale difference enters `z`, so FHS absorbs its constant part. The normal baseline does not. Disclosed, not corrected.

### 3.3 Missing and invalid variance

**[convention]** At a V6 origin, a primary model's `σ̂²` is invalid if it is non-finite or ≤ 0. Every primary model has a stored `V` at every V6 origin by construction, so in practice this concerns `garch`'s `var_1d`. If any model is invalid at an origin, **the origin is removed for all models** of that asset and experiment, both as a residual source and as an evaluation origin. This keeps residual histories and evaluation sets identical across models. Each removal is reported with its reason. Nothing is filled.

## 4. Filtered historical simulation (R3)

### 4.1 Residuals

For model `m`, asset `a` and experiment `e`, let `U` be the asset's VaR origins in that experiment: its V6 common origins, minus any removed under 3.3. Each origin `u ∈ U` whose next session `u+1` has a valid return produces **one** standardised residual:

```
z_u = R_{u+1} / σ̂_{u+1}          σ̂_{u+1} from the forecast stored at origin u
```

- **Pairing.** Each residual pairs a realised return with the forecast genuinely made **before** that return, at the close of `u`.
- **Stored forecasts only.** Residuals are built only from stored out-of-sample forecasts. No in-sample or refitted value is used, and no residual is rebuilt with a later model.
- **Missing returns.** If `R_{u+1}` is NaN (an asset gap, D4), origin `u` gives no residual. It is **not** replaced by a two-session return.

### 4.2 Eligibility at origin `t`

```
Z_t = { z_u : u ∈ U, u+1 ≤ t }      (the return R_{u+1} has been observed by the close of t)
n_t = |Z_t|
```

- **[convention] Window.** The window is **expanding**: all past out-of-sample residuals of that experiment, model and asset ("all past out-of-sample sessions `s ≤ t`", R3). There is no rolling truncation.
- **Minimum history.** VaR is formed at `t` only if `n_t ≥ 250`.
- **Common start.** `U` is common to all primary models, so `n_t` is identical across models. All models start at the same origin.
- **No reset at a view boundary.** The history is continuous within an experiment and asset. It never resets because a reporting view begins (section 6).
- **Where histories begin.** Each experiment's forecasts begin at its first V6 origin, so that is where its residual history begins. Experiment A has no earlier out-of-sample forecasts. Experiment B's history is longer and starts at B's own first V6 origin.

### 4.3 Empirical quantile

**[convention, fixed before results; approved 2026-12-12]**

```
q_t = numpy.quantile(Z_t, 0.05, method="linear")
```

This is Hyndman–Fan type 7. Sort `Z_t` ascending as `z_(0) ≤ … ≤ z_(n−1)`, and let `h = (n − 1)·0.05`, `j = ⌊h⌋`. Then:

```
q_t = z_(j) + (h − j)·(z_(j+1) − z_(j))         (q_t = z_(n−1) if j = n − 1)
```

- **Small samples and endpoints.**
  - `n = 1` gives `q = z_(0)`.
  - `n = 21` gives `h = 1` exactly, so `q = z_(1)`.
  - `n = 250` gives `h = 12.45`, so `q = z_(12) + 0.45·(z_(13) − z_(12))`.
  - `q` always lies in `[z_(0), z_(n−1)]`.
- **Fixed in advance.** The method was fixed in advance and will not be changed after breach rates are seen.
- **No distributional assumption.** No normal or other parametric residual distribution is assumed for FHS.

### 4.4 VaR, breach and sign convention

```
VaR_{t+1} = −σ̂_{t+1} · q_t                 (a positive number when q_t < 0: the loss threshold)
breach_{t+1} = 1  if  R_{t+1} < −VaR_{t+1}
```

- **Sign.** VaR is reported as a positive fraction of the asset's value. The quantile forecast of the return is `Q_{t+1} = −VaR_{t+1} = σ̂_{t+1}·q_t`.
- **Equality.** **[convention, from 8.1's strict inequality]** `R_{t+1} = −VaR_{t+1}` is **not** a breach.
- **Non-negative quantile.** If `q_t ≥ 0`, which is not expected with 250 residuals, the formula is applied unchanged and the count of such origins is reported.
- **Mean.** Zero (R2): no drift term.

### 4.5 Baselines (R4)

**Normal.**
```
VaR = −σ̂_{t+1} · Φ⁻¹(0.05),   Φ⁻¹(0.05) = −1.6448536…
```
- It uses each model's own `σ̂_{t+1}` and the same evaluation origins as FHS.
- **[convention]** The exact quantile is used. The frozen text's "−1.645" is its rounding; the difference is 0.009% of VaR.
- It does not use residuals, but it is evaluated only on the common FHS origins.

**Historical simulation (HS).** The plain, model-free baseline.
```
VaR_{t+1} = −numpy.quantile({R_{t−249}, …, R_t}, 0.05, method="linear")
```
- It uses the 250 most recent sessions on the calendar ending at `t`.
- **[convention]** All 250 returns must be valid. Otherwise HS is undefined at `t`; it is reported and never filled.
- It is one series per asset and experiment, and is independent of the models.
- Its window reads the asset's price history (data, not forecasts), so it is not limited to V6 origins. It is **evaluated** on the same origins as FHS.

## 5. Evaluation origins

For each experiment and asset, the **evaluation set** is every VaR origin `t ∈ U` with `n_t ≥ 250` and a valid `R_{t+1}`. It is identical for:
- every primary model;
- both model-based methods (FHS and normal);
- HS;
- the `garch_5d` diagnostic.

HS is checked to be defined on the whole set, and any exclusion is reported.

**Reported per experiment and asset:**
- the first V6 origin and the first eligible VaR origin (the 251st residual-producing origin);
- the residual count at the first eligible origin and at the last;
- the evaluation count;
- exclusions by reason:
  - `warm_up`: fewer than 250 residuals;
  - `missing_next_return`;
  - `invalid_variance` (3.3);
  - `hs_undefined`.

**Within-sample cut.** The pre-implementation inspection of V6 found consecutive origins with no gaps for every asset in both experiments. Experiment A's SPY origins start on 2020-02-27, so A's evaluation starts about 250 sessions later, in early 2021. **The 2020 crisis therefore lies in A's residual warm-up and not in its evaluation.** This follows from the frozen rules and is reported, not altered.

## 6. Views

| View | Forecasts and residual history | Evaluation target sessions |
|---|---|---|
| A | Experiment A | A's evaluation set |
| B on A's dates | **Experiment B**, with B's continuous residual history (everything B had observed by each origin) | A's evaluation origins that are also in B's evaluation set; exclusions reported |
| B | Experiment B | B's evaluation set |

- **Pointwise forecasts.** VaR is a pointwise forecast, so B on A's dates is the **slice** of B's VaR series on A's dates. Unlike milestone 6's fresh simulation, there is no state to restart, and resetting B's residual history at A's start would discard information B legitimately had.
- **Same targets in A and B on A's dates.** Both views evaluate the identical target sessions per asset, so they differ only in the forecasts and residual histories.

## 7. Coverage tests (8.3)

Let `I_1 … I_T` be the breach indicators of one series on its evaluation sessions, `N = Σ I`, `p = 0.05` and `π̂ = N/T`. All log-likelihoods use `xlogy(a, b) = a·ln(b)`, with `0·ln 0 = 0` (`scipy.special.xlogy` / `xlog1py`). That convention is the limit `a·ln a → 0`, not an epsilon. Statistics within 1e-12 below zero from rounding are clamped to 0 (K1); larger negative values raise an error.

**Kupiec unconditional coverage (POF).**
```
ln L0 = (T−N)·ln(1−p) + N·ln p
ln L1 = (T−N)·ln(1−π̂) + N·ln π̂
LR_pof = −2·(ln L0 − ln L1)           reference χ²(1), p-value = P(χ²₁ > LR)
```

| Case | Result |
|---|---|
| `T = 0` | NaN, status `no_observations` |
| `N = 0` | `LR = −2T·ln(1−p)`, finite, status `ok` |
| `N = T` | `LR = −2T·ln p`, finite, status `ok` |

**Christoffersen independence.**

*Transitions.* A transition `(I_s, I_{s'})` is counted only when `s'` is the **calendar's next session** after `s` and both are evaluated. Sessions separated by a missing or unevaluated session are not adjacent: the chain restarts. This gives `n00, n01, n10, n11` (from-state, to-state) with `n = n00+n01+n10+n11`.

```
π01 = n01/(n00+n01),  π11 = n11/(n10+n11),  π = (n01+n11)/n
ln L_r = xlogy(n00+n10, 1−π) + xlogy(n01+n11, π)
ln L_u = xlogy(n00, 1−π01) + xlogy(n01, π01) + xlogy(n10, 1−π11) + xlogy(n11, π11)
LR_ind = −2·(ln L_r − ln L_u)        reference χ²(1)
```

| Case | Status | Value |
|---|---|---|
| `n = 0` (fewer than two adjacent evaluated sessions) | `insufficient_transitions` | NaN |
| `n01 + n11 = 0` (no breach is the second element of any transition) | `no_breaches` | NaN |
| `n10 + n11 = 0` (no session follows a breach: `π11` unidentified) | `no_session_after_breach` | NaN |
| `n00 + n01 = 0` (no session follows a non-breach: `π01` unidentified) | `no_session_after_non_breach` | NaN |
| Otherwise | `ok` | Finite, including the degenerate likelihoods `π01 ∈ {0,1}` or `π11 ∈ {0,1}`, through `xlogy` |

**Conditional coverage (K3).**
```
LR_cc = LR_pof + LR_ind               reference χ²(2)
```
- This is the usual approximation: the components use `T` and the `n` transitions respectively.
- If either component is undefined, `LR_cc` is NaN with the component's status.

**Small samples.** All three references are asymptotic.
- With `T ≈ 950` (A) the expected breach count is about 47; with `T ≈ 3,900` (B) about 196; for XLC in A it is about 25.
- With few breaches, and few sessions after a breach, the χ² approximation is poor and LR statistics are discrete. `LR_ind` is the most affected.
- Expected and observed counts are always shown beside the p-values.
- **Failure to reject is not evidence of correct calibration.** It may reflect low power.
- No exact or Monte Carlo p-values are added (no new calibration project).

## 8. Quantile (pinball) loss: descriptive, approved 2026-12-12

```
L_{t+1} = (α − 1{R_{t+1} < Q_{t+1}}) · (R_{t+1} − Q_{t+1}),    Q_{t+1} = −VaR_{t+1},  α = 0.05
```

- **Behaviour.** It is non-negative. It is zero when `R = Q`, which is consistent with the equality convention: no breach, and zero loss either way. It equals `(1−α)·(Q − R)` on a breach and `α·(R − Q)` otherwise.
- **Comparison set.** Mean loss is compared only on **identical** evaluation sessions per view and asset.
- **Descriptive only.** It is a descriptive secondary metric, with no test and no model selection.

## 9. Diagnostics (defined before results)

1. **Coverage table.** For each view, asset, model and method:
   - `T`, expected breaches `0.05·T`, observed `N`, breach rate;
   - Kupiec, independence and conditional coverage statistics, p-values and statuses;
   - mean pinball loss;
   - mean and median VaR, and VaR quantiles (1, 5, 25, 75, 95, 99%);
   - transition counts, the longest run of consecutive breaches, and the counts of `q_t ≥ 0`.
2. **Cuts** (E4), for each view, model and method:
   - inside the crisis windows 2008-09-01 to 2009-03-31 and 2020-02-20 to 2020-04-30, by target session;
   - outside them (the non-crisis comparison);
   - by calendar year.

   Each cut reports breach count, rate, Kupiec (within the cut), mean VaR and pinball loss. The independence test is computed in the cut with adjacency restarted at cut boundaries.
3. **XGBoost spikes.**
   - Spike origins are defined as in milestone 6: `sqrt(V_t) ≥ 1.5 × rv_22_t` for `xgb_full`.
   - On spike origins and on all other origins, compare `xgb_full` with `garch`: mean VaR, the VaR ratio, breach count and rate, and pinball loss.
   - Report the path of `q_t` for `xgb_full` against other models. Large forecasts shrink later `|z|`, which may shrink `|q|`.
   - **Conservative versus calibrated.** Conservative means a breach rate well below 5% together with a larger VaR. Calibrated means a breach rate near 5% without clustering. A low breach rate alone is not calibration, so conservatism is judged on both the breach rate and the pinball loss.
4. **Scaling diagnostic.** `garch` (native one-step) against `garch_5d` (`V/252`): coverage, clustering and pinball, overall and in the crisis and non-crisis cuts. Also the distribution of `252·var_1d / V_garch`.
5. **Ranking consistency** (SPY, per view):
   - forecasting accuracy: QLIKE of the stored `V` on the VaR evaluation origins (the frozen QLIKE formula, `RVar` from the stored targets);
   - economic risk targeting: milestone 6 rolling tracking RMSE and Sharpe, read from the stored backtest artifact, whose hash is recorded;
   - VaR: absolute breach-rate error `|N/T − 0.05|`, `LR_cc` and mean pinball (FHS).

   Spearman rank correlations across the five models are descriptive only. The milestone 6 statistics cover the full backtest views, not only the VaR evaluation sessions; this is disclosed.
6. **Charts** (SVG, SPY, per view and primary model, FHS): the realised return, the threshold `−VaR`, and breach markers.

## 10. Worked numerical examples

These are illustrative values, not data. The tests reproduce each to 1e-12 against independent hand calculations.

**(a) One-day variance.**

| Model | Stored | `σ̂²` | `σ̂` |
|---|---|---|---|
| `garch` | `var_1d = 1.44 / 100² = 0.000144` | 0.000144 | 0.012 |
| `ewma` | `V = 0.036288 = 252 · 0.000144` | `0.036288 / 252 = 0.000144` | 0.012 |
| `rw`, `har`, `xgb_full` | `V = 0.036288` | `0.000144` (approximation, 3.1) | 0.012 |

**(b) Residual construction.**
- At origin `u`, `σ̂_{u+1} = 0.01` (for example `V_u = 0.0252`).
- At the next close `R_{u+1} = −0.023`.
- Then `z_u = −0.023 / 0.01 = −2.3`. It enters `Z_t` for every `t ≥ u+1`.

**(c) Quantile.** This uses a toy history of `n = 10` to show the arithmetic; the frozen minimum of 250 applies to real runs.
- `Z_t` sorted: `−2.5, −1.9, −1.2, −0.6, −0.1, 0.2, 0.5, 0.9, 1.3, 2.0`.
- `h = 9 · 0.05 = 0.45`, `j = 0`.
- `q_t = −2.5 + 0.45 · (−1.9 + 2.5) = −2.23`.

**(d) VaR and breach.** With `σ̂_{t+1} = 0.012`, `VaR_{t+1} = −0.012 · (−2.23) = 0.02676`, and the threshold is `−0.02676`.

| `R_{t+1}` | Breach | Pinball loss |
|---|---|---|
| −0.0300 | yes | `(0.05 − 1)(−0.0300 + 0.02676) = 0.003078` |
| −0.02676 (equal) | **no** | 0 |
| −0.0200 | no | `0.05 · (−0.0200 + 0.02676) = 0.000338` |

The normal baseline at the same `σ̂` gives `VaR = 1.6448536 · 0.012 = 0.0197382`.

**(e) Kupiec.**

| `T` | `N` | `LR_pof` | p-value |
|---|---|---|---|
| 1000 | 50 | 0 | 1 |
| 250 | 0 | 25.6466 | 4.1e-7 |
| 250 | 250 | 1497.866 | |
| 10 | 4 | 11.1211 | 0.00085 |
| 20 | 3 | 2.8100 | 0.0937 |

`T = 0` gives NaN with `no_observations`.

**(f) Christoffersen.**
- `I = 0,0,1,1,1,0,0,0,0,1` on ten consecutive sessions gives transitions `n00 = 4, n01 = 2, n10 = 1, n11 = 2`.
- `π01 = 1/3`, `π11 = 2/3`, `π = 4/9`.
- `LR_ind = 0.90805` (p = 0.3406), `LR_pof(T=10, N=4) = 11.1211`, and `LR_cc = 12.0292` (χ²(2) p = 0.00244).
- **Gap.** If the session between the 5th and 6th observations were missing from the calendar sequence, the transition `(I_5, I_6) = (1, 0)` would not be counted. That gives `n10 = 0`, `n11 = 2`, `π11 = 1`, and a finite `LR_ind` with `xlogy(0, 0) = 0`.

## 11. Storage and reproducibility

**Location.** Write-once directory `artifacts/var/dev-A<cfg hash 8>-B<cfg hash 8>-<prediction content hash 10>/`. Contents:
- `forecasts.parquet`: per experiment, asset, model and method, and per origin. Columns `σ̂²`, `q_t`, `n_t`, VaR, `R_{t+1}`, breach and pinball loss.
- `coverage.parquet`, `cuts.parquet`, `origins.parquet` (eligibility and exclusions), `spikes.parquet`, `scaling.parquet`, `ranking.parquet`, `verification.parquet`.
- `report.md`, SVG charts and `manifest.json`.

**Manifest contents.**
- Source prediction manifests: role, commit and content hash for each experiment and primary model.
- The milestone 6 backtest artifact's content hash.
- Config hashes and snapshot ids.
- The code commit and its dirty flag.
- Python and package versions.
- The `var` config block, the quantile method string, the variance-scaling table (section 3), the test definitions (section 7) and the diagnostic constants.
- `includes_holdout = false`.

**Determinism.** The run involves no randomness. A rerun is compared by content hash and refuses to overwrite.

**Canonical environment.** Python 3.12 with the locked dependencies.

## 12. Milestone 7 close-out (2026-12-12, after approval)

*This section reported research results and is omitted from this public edition.*

