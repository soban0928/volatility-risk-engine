# XGBoost: mathematical and modelling specification (milestone 5)

Written before implementation, on 2026-12-11. It interprets the frozen specification: 4.2 (models, M2, M3, M4, M6, M7), 4.3 (features, F2), 5.1 (V1–V6) and 5.4 (the target decision). Choices that the frozen text leaves open are marked **[convention]**. They are fixed here, before any XGBoost result exists, and are listed in `docs/CHANGELOG_SPEC.md`.

## 1. Dependent variable and units

**Target.** For origin `t` and asset `i`:
- `RVar_t = (252/5) · Σ_{k=1..5} r²_{t+k}`, annualised five-session realised variance (decimal², per year).
- `RV_t = sqrt(RVar_t)`.

Rows with `RVar_t = 0` are dropped (T3).

| Target form (5.4) | Fitted variable `y_t` | Offset `o_t` | Units |
|---|---|---|---|
| `log_rv` (default) | `ln RV_t = ½ ln RVar_t` | `0` | log of annualised volatility |
| `log_ratio` | `ln(RV_t / RV22_t)` | `ln RV22_t` | log of a volatility ratio |

**Ratio denominator.** `RV22_t` is feature `rv_22` at the origin: `sqrt((252/22) · Σ_{i=0..21} r²_{t−i})`, the asset's own annualised 22-session realised volatility over sessions `t−21 .. t`.
- It uses only returns up to and including `t`, so it is known at the forecast origin.
- On every training-eligible row it is strictly positive (checked on both development feature sets), so the ratio is always defined.
- It is a feature of every tier, so it is also available to `xgb_close`.

## 2. Inverse transformation and retransformation bias (M2)

The model predicts `ŷ_t`. The log-volatility forecast is `ŷ_t + o_t`, and the variance forecast is

```
V_t = c · exp(2 (ŷ_t + o_t))
```

**What the fit estimates.**
- Squared-error fitting estimates the conditional mean `m_t = E[ln RV_t | F_t]` (or the same plus the known offset).
- `exp(2 m_t)` is the conditional **geometric** mean of `RVar_t`.
- By Jensen's inequality this is at most the conditional mean `E[RVar_t | F_t]`. The gap is large for realised variance, because its log has a standard deviation of roughly 0.5.

**Duan smearing factor.**

```
c = (1/|T|) Σ_{s∈T} RVar_s / exp(2 (ŷ⁽ⁱⁿⁿᵉʳ⁾_s + o_s))
```

- `T` is the current refit's validation tail.
- `ŷ⁽ⁱⁿⁿᵉʳ⁾` are the predictions of the inner model: the model fitted on the fitting portion only, at the selected grid point and early-stopped round count.
- `c` therefore uses only labels known at the refit, and never in-sample fitted values.
- It is computed once per fitted unit: one `c` over all assets' tail rows for a pooled model, and one per asset for a per-asset model.
- The resulting `V_t` estimates `E[RVar_t | F_t]` if the multiplicative error `RVar / exp(2 m)` has a constant mean. That assumption is disclosed, not tested.

**Relation to QLIKE.**
- QLIKE `L(RVar, V) = RVar/V − ln(RVar/V) − 1` is a consistent loss for the conditional mean: its expected value is minimised at `V = E[RVar | F]`, and rankings are robust to noise in the realised-variance proxy (Patton 2011).
- Among forecasts of the form `c · X_s`, the tail mean of QLIKE is minimised exactly at `c = mean(RVar_s / X_s)`, i.e. the smearing factor. Smearing is therefore also the tail-QLIKE-optimal scale.
- **Mismatch.** `c` is estimated with the inner model, but applied to the final model refitted on all training rows. This is the M2 rule as frozen; the final model's in-sample predictions on the tail cannot be used.

## 3. Fitting objective, early stopping and selection metric

| Purpose | Rule |
|---|---|
| Fitting loss | `reg:squarederror` on `y_t` (frozen 4.2) |
| Early-stopping metric **[convention]** | RMSE of `y` on the validation tail (xgboost `eval_metric="rmse"`): the fitting loss evaluated out of sample. Patience 50, at most 1,000 rounds (M3) |
| Grid-selection metric **[convention]** | Mean QLIKE on the validation tail of `V = c · exp(2(ŷ⁽ⁱⁿⁿᵉʳ⁾ + o))`, the evaluation loss in variance units, with that grid point's own `c` |
| Tie-breaking **[convention]** | Exact ties only (no tolerance). Take the grid point first in the order `max_depth` ascending, then `min_child_weight` descending, then `learning_rate` ascending (simplest model first) |

## 4. Features, eligibility and missing values

**Feature tiers** (frozen 4.3; `features.build.TIERS`, asserted by column list):

| Tier | Features | Columns |
|---|---|---|
| `close` | 1–7 | 11: `abs_ret`, `rv_5`, `rv_22`, `rv_66`, `cumret_1`, `cumret_5`, `cumret_22`, `downside_share_22`, `drawdown_66`, `rv_ratio_5_22`, `volvol_22` |
| `ohlc` | 1–9 | 15: adds `pk_5`, `pk_22`, `gk_5`, `gk_22` |
| `full` | 1–17 | 23: adds `log_volume_rel_22`, `vix`, `vix_rv22_ratio`, `vix_change_5`, `spy_rv_22`, `xs_mean_rv_22`, `xs_dispersion_5`, `xs_mean_corr_66` |
| `full_vixlag` (F2 robustness) | 1–17, VIX lagged | the three VIX features replaced by `vix_lag1`, `vix_rv22_ratio_lag1`, `vix_change_5_lag1` |

No feature is added, transformed or scaled.

**Training eligibility** (unchanged, approved 2026-12-10). A row is used to train at refit `R` only if all of the following hold:
- every full-tier feature is valid;
- the target status is `ok`;
- `target_end_date ≤ R`;
- the asset is active (V5: at least 756 such rows).

Every tier trains on the same rows, so the ablation compares information sets on one sample. The `full_vixlag` variant additionally requires `valid_full_vixlag`; on both development feature sets this removes no row.

**Forecast eligibility.**
- The asset is active at the refit governing `t`.
- The model's own tier is valid at `t` (`valid_<tier>`).
- The unit's fit succeeded.

**Evaluation eligibility.** V6 common origins with an observed target. These three notions remain separate (`validation/splits.py`).

**Missing values.**
- No missing value is ever passed to XGBoost: training rows are full-tier valid, and forecast rows are tier-valid. Both are asserted.
- XGBoost's built-in missing-value routing is therefore never exercised.
- An origin whose tier is invalid gets no forecast, with reason `inputs_missing`.

## 5. Model variants

| ID | Role | Tier | Estimation | Purpose |
|---|---|---|---|---|
| `xgb_full` | **primary** | full | pooled | The primary model (frozen) |
| `xgb_close` | secondary (ablation) | close | pooled | Information closest to GARCH and HAR |
| `xgb_ohlc` | secondary (ablation) | ohlc | pooled | Value of range information |
| `xgb_close_asset` | secondary (pooling) | close | per asset | Algorithm effect without pooling (M7 matched comparison with `garch`) |
| `xgb_full_asset` | secondary (pooling) | full | per asset | Robustness of the primary model to pooling |
| `xgb_full_enc` | robustness | full + asset one-hot | pooled | Asset-encoding robustness. Not in the frozen specification; approved as a separately identified robustness variant |
| `xgb_full_vixlag` | robustness | full_vixlag | pooled | F2: VIX lagged one session |
| `xgb_full_rolling` | robustness | full | pooled, rolling 1,260 | V4 for XGBoost |
| `har_rolling` | robustness | HAR regressors | per asset, rolling 1,260 | V4 for the linear supervised model, for reference |
| `xgb_full_log_rv`, `xgb_full_log_ratio` | robustness (target decision only) | full | pooled | The two 5.4 candidates, experiment A only |

**Pooled estimation.**
- One model per refit on all active assets' training rows, each row weighted equally.
- Assets with longer history and more rows therefore weigh more. This is disclosed; no per-asset reweighting is applied.

**Asset encoding.**
- The frozen pooled models have no asset identifier; assets differ only through their features, including own-asset volatility levels.
- `xgb_full_enc` appends 12 indicator columns `asset_<TICKER>`, in the configuration's ticker order and fixed for every refit. An asset not yet active has an all-zero indicator column in training.

**Per-asset estimation (M6).** The same grid, tuning and back-transform, applied to one asset's rows. Each fitted unit is checked to contain one ticker.

**Rolling window (V4, approved subject to the pilot).**
- At refit `R`, at calendar position `r`, the training rows are restricted to origins dated within the last 1,260 label-matured sessions: from `calendar[r − 5 − 1259]` to `calendar[r − 5]`.
- The validation tail and the fitting portion are taken inside that window.
- The active set (V5) is unchanged, because it is computed on the expanding history.
- Like `garch_rolling`, it is run in both experiments.

## 6. Nested chronological tuning (V2, V3, M3)

**Outer loop.** The existing global schedule: refits every 21 sessions; the model fitted at `R` forecasts origins `R .. R+20` of active assets. Nothing from the outer block (origins `≥ R`) or any later date is used.

**Inner split at refit `R`** (the tested `splits.validation_split` rule, rebuilt inside the model from the training rows it is given and the master calendar):

```
r = position of R in the master calendar
tail sessions          T = calendar[r−5−251] .. calendar[r−5]     (252 sessions)
validation tail        = training rows dated in T                  (every active asset's rows on those dates)
fitting portion        = training rows with target_end_date ≤ calendar[r−5−251]
final training sample  = all training rows (target_end_date ≤ R)
```

- **Split by dates.** The split is by dates, never by rows. For pooled models, every asset's rows on a tail date are in the tail, so no date has assets on both sides of the split.
- **Purge.** No fitting-portion label overlaps a tail label: fitting labels end by the first tail origin. This drops the four origins just before the tail.
- **No random splits.** There is no shuffling and no cross-validation.

**Grid (M3).**
- `max_depth ∈ {2, 3, 4}`, `min_child_weight ∈ {10, 50}`, `learning_rate ∈ {0.03, 0.1}`: 12 points.
- Fixed: `subsample = colsample_bytree = 0.8`.

**Cadence.**
- *Reselection refits:* global refit index `k` with `k mod 12 = 0` (every 252 sessions), plus a unit's first refit with a fit if that is not a reselection refit (a per-asset model for an asset that becomes active later). On a reselection refit, each of the 12 points is fitted once on the fitting portion, with early stopping on the tail. Its round count `n*` (best iteration + 1), tail RMSE, smearing factor `c` and tail QLIKE are recorded, and the point with the lowest tail QLIKE is selected (section 3).
- *Other refits:* the selected point is kept. One inner fit with early stopping on the tail re-estimates `n*` and `c` (the round count is re-chosen at every refit, M3).

**Final model.**
- The selected point is refitted on all training rows with exactly `n*` rounds and no early stopping.
- **[Convention]** `n*` is not rescaled for the roughly 252 + 4 extra rows. The final sample is at least 1.3 times the fitting portion at the minimum history, and much larger later; the effect on boosting is second order, and no rescaling rule is specified.

**What the tail is used for** (all asserted by date in tests):
- early stopping;
- grid selection;
- smearing.

The outer evaluation block, later dates and the holdout are never used. The 5.4 target choice uses development evaluation results, as 5.4 allows, and only experiment A.

## 7. Determinism (M4)

- **Settings:** `tree_method="hist"`, `nthread=1`, `seed = cfg.seed` (20261116) for every fit, `max_bin = 256` (default). Single process, with no nested parallelism.
- **Repeats:** two runs in one environment are bit-identical (tested).
- **Versions:** the lockfile pins `xgboost` 3.4.1 for Python ≥ 3.12, and 3.2.0 for Python 3.11 (3.4 requires Python 3.12). The real-data artifacts are produced with Python 3.12. Cross-version results may differ; tests do not compare numbers across versions.

## 8. Target-form decision (5.4)

**Candidates.** `xgb_full` with `log_rv` and with `log_ratio`, run in **experiment A only**, development origins, with the full tuning procedure.

**Criterion.**
- The equal-weight mean, across the 12 assets, of per-asset mean QLIKE on the candidates' common origins.
- The lower value wins. An exact tie keeps the default `log_rv`.
- The criterion is computed once and recorded in `docs/CHANGELOG_SPEC.md` before any other XGBoost model is run on real data.
- The chosen form applies to every XGBoost model, all tiers and both experiments.
- Holdout outcomes are never loaded (H2).

**Reproducibility check.** `xgb_full` in A must then be bit-identical to the winning candidate.

## 9. Stored outputs

**Predictions** (schema 2, extra columns):

| Column | Content |
|---|---|
| `tier` | Feature tier |
| `target` | `log_rv` or `log_ratio` |
| `grid_date` | Refit at which the grid point in use was selected |
| `max_depth`, `min_child_weight`, `learning_rate` | Selected grid point |
| `n_rounds` | Final model's boosting rounds |
| `smear` | `c` |
| `train_rows_used` | Rows in the final training sample |

The standard columns already carry:
- model, role, origin (`date`), `refit_date`;
- `train_last_target_end` (latest training label maturity) and `train_rows`;
- `V` (annualised variance);
- `feature_set_id`, `config_hash`.

**Fit records** (one per refit and unit). The `coefficients` JSON holds:
- the inner fitting-portion and tail dates, with their row counts;
- for every grid point evaluated: `n*`, tail RMSE, `c`, tail QLIKE, and whether it hit the round cap;
- the selected point and the reason for selecting it;
- normalised total-gain feature importance of the final model;
- timings.

This is the tuning record. It is stored separately from predictions, in `fits.parquet`.

## 10. Feature importance

- Total-gain importance (xgboost `importance_type="total_gain"`) of each final model, normalised to sum to one, is averaged over refits and reported by model.
- It measures how much each feature reduced the training loss in the fitted trees: **predictive** importance in this sample. It is not a causal effect.
- Correlated features (`rv_5`, `rv_22`, Parkinson, Garman-Klass) share importance arbitrarily.

## 11. Evaluation

- **Primary set (V6).** The ten frozen models on their common origins, in views 1, 2 and 3.
- **DM (EWC primary, legacy Bartlett-HLN sensitivity).** Holm is applied within the frozen E3 families (primary 4 tests, ablation 3, pooling 6), per loss and scope. The all-pairs table is stored as well.
- **MZ** is exploratory.
- **Robustness models** appear only in separate robustness evaluations.
- **Primary model.** `xgb_full` remains the primary model whatever the development results.

## 12. Target decision result (5.4, recorded 2026-12-11, before any other XGBoost model was run on real data)

*This section reported research results and is omitted from this public edition.*

## 13. Computational pilot (2026-12-11, before the full runs)

**Setup.**
- Machine: Apple M3, Python 3.12.16, xgboost 3.4.1, single thread, single process.
- Representative units: first, middle and last refit of each experiment, with and without grid reselection. Pooled `xgb_full` and `xgb_close`, and per-asset `xgb_full_asset` (SPY).
- No artifact was written (script kept outside the repository).

| Unit | Rows (largest) | Reselection refit (12 inner fits + final) | Other refit (1 inner fit + final) |
|---|---|---|---|
| A pooled `xgb_full` | 22,783 | 1.2–2.1 s | 0.1–0.7 s |
| B pooled `xgb_full` | 52,867 | 0.6–4.7 s | 0.1–0.6 s |
| B pooled `xgb_close` | 52,867 | 0.8–1.4 s | 0.1–0.2 s |
| B per-asset `xgb_full_asset` (SPY) | 4,914 | 0.3–0.8 s | 0.04–0.2 s |

**Fit counts.**

| | A | B |
|---|---|---|
| Outer refits | 57 | 199 |
| Of which reselection refits | 5 | 17 |
| Fits per pooled model (12 × reselections + non-reselection inner fits + finals) | 60 + 52 + 57 = 169 | 204 + 182 + 199 = 585 |
| Fits per per-asset model (12 units at most; XLRE and XLC join later) | about 2,000 | about 7,000 |

**Other measurements.**
- Early-stopped round counts ranged over 9–528. None reached the 1,000 cap.
- Peak resident memory was 460 MB.
- The two A target candidates took 16.7 s and 20.5 s for the full walk-forward.

**Projection.** At most about 2–3 minutes per pooled model and 5–10 minutes per per-asset model in B. All five frozen models and four robustness variants, in both experiments, take well under an hour serially.
- **Storage:** about 1–3 MB per model and experiment (predictions plus fit records with grid and importance JSON).
- **Tuning procedure:** unchanged, as frozen. No departure from the tuning procedure is needed.

## 14. Full-run findings that bear on later milestones (2026-12-11)

*This section reported research results and is omitted from this public edition.*

## 15. Milestone 5 close-out confirmations (2026-12-11, after approval)

*This section reported research results and is omitted from this public edition.*

