# Holdout log (specification H3)

Each holdout execution is recorded here when it happens. Protocol: `docs/HOLDOUT_PROTOCOL.md` (committed in `ca6dd4f` before any holdout row was loaded).

- Authorisation: every `--holdout` command refuses unless the working tree is clean (this file excepted) and `HEAD` is the commit carrying the local tag `spec-frozen`.
- The tag is local only: not pushed, and not a release tag.
- Entries below are appended automatically by the CLI, one per stage, in UTC.
- Configuration hashes:
  - A: `d937a1d3f9e36dc5b71f28985160a8c3ccd0ec93eafe4f946bb2735e8ffb6616`
  - B: `fa4645b65f351d772410c862938a86d6ee476146419b48e169e080eb5ba00544`
- Snapshot: `20261117T001257Z-a6bcd8bb`.
- Deviation disclosed: the specification's M9 acceptance asks for the tag "with CI green". The repository has no remote, so GitHub Actions has never run. The local equivalent applies instead: full suite, lint and format on Python 3.11 and 3.12 at the tagged commit. This is recorded for owner review.

## 2026-12-12T16:59:23+00:00

- stage: `features build A`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T16:59:24+00:00

- stage: `features build B`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward A xgb_full xgb_close xgb_ohlc`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward A xgb_full_vixlag xgb_full_rolling xgb_full_log_rv xgb_full_log_ratio`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward A rw ewma har garch har_pooled har_log har_rolling garch_rolling garch_tol`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward B xgb_close_asset xgb_full_asset xgb_full_enc`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward A xgb_close_asset xgb_full_asset xgb_full_enc`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward B rw ewma har garch har_pooled har_log har_rolling garch_rolling garch_tol`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward B xgb_full_vixlag xgb_full_rolling`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:00:04+00:00

- stage: `walkforward B xgb_full xgb_close xgb_ohlc`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12 — pre-holdout verification (protocol section 10), before any holdout result

- **1. Hashes.**
  - Snapshot `20261117T001257Z-a6bcd8bb`: every recorded hash matches.
  - Config hashes A `d937a1d3…6616` and B `fa4645b6…0544` as frozen.
- **2. Environment.** Python 3.12.16; `uv sync --locked --extra dev --dry-run` reports no changes.
- **3. Artifacts.**
  - SHA-256 lists of 44, 169 and 279 files: 0 mismatches.
  - Manifests: 289 files checked, 0 mismatches. Re-checked after the walk-forward.
- **4. Code.** Plumbing commit `38fa067` (tag `spec-frozen`); 9 synthetic holdout tests.
- **5–9. Data checks.** `scripts/verify_holdout.py`: 145 checks, 0 failures.
  - **Features and targets.** Development rows identical: A 23,756 features and 23,696 matured targets; B 53,914 and 53,854.
  - **Schedule.** 57 (A) and 199 (B) development refits identical, then 24 further refits each, every 21 sessions.
  - **Purge.** Every training label matured by its refit, for every model.
  - **Forecasts.** All 19 (A) and 17 (B) models: every development forecast and no-forecast row identical by value.
  - **VaR.** Development-origin VaR rows of the continuous run equal the stored development VaR for all 24 asset series. Holdout origins were excluded, so no holdout breach was computed.
- **10. Execution history.** Audited from git history, artifact manifests and this session's transcript (the only local transcript that mentions the project).
  - No artifact with `includes_holdout: true` existed before today.
  - The only earlier real-data full-snapshot load was on 2026-11-17 (milestone 1): a structural check printing the session count and the last date.
  - The milestone 1 data-quality report covers the full snapshot. It shows descriptive facts for holdout dates (corporate actions, extreme returns and value ranges); these were recorded in the private log and are omitted here.
  - General knowledge of 2024–2026 market history cannot be excluded (H5).
- **11. Tests.** 649 tests passed on 3.11.18 and 3.12.16 at `38fa067`; lint and format clean.

Result: no discrepancy. The evaluation, backtest and VaR stages may run.

## 2026-12-12T17:14:41+00:00

- stage: `evaluate A B`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:14:44+00:00

- stage: `robustness evaluate xgb_full_enc xgb_full_vixlag xgb_full_rolling har_rolling garch_rolling`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:14:48+00:00

- stage: `robustness evaluate garch_tol`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:14:52+00:00

- stage: `robustness evaluate har_log`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:14:55+00:00

- stage: `robustness evaluate xgb_full_log_rv xgb_full_log_ratio`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:14:57+00:00

- stage: `backtest`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12T17:15:01+00:00

- stage: `var`
- commit: `38fa067e10d724577965aa522216981b7a3bad6b` (tag `spec-frozen`)

## 2026-12-12 — incident: evaluation report crash in the holdout plumbing (disclosed for owner review)

- **What failed.** At `38fa067`, the five holdout evaluation stages (`evaluate`, four `robustness evaluate`) exited with `ValueError: operands could not be broadcast together`. The backtest and VaR stages completed.
- **Cause.** A bug in the milestone 9 plumbing, not in any model or evaluation rule.
  - `evaluate_experiment(period="holdout")` stored holdout-only targets next to full-calendar features.
  - The report's schedule section (`split_examples`) rebuilds the refit schedule from row-aligned features and targets, and crashed.
  - The synthetic test had stubbed that section out, so the bug was not caught.
- **State at the crash.** `write_evaluation` had already written each directory's metric, DM, MZ, coverage and exclusion parquet files, but no `report.md` or `manifest.json`.
  - These 57 files were **not opened**.
  - They are preserved unchanged under `artifacts/holdout_attempt1_incomplete/`; their SHA-256 values were recorded before any rerun.
- **Fix.** The evaluation keeps the full, aligned feature and target tables. It scores holdout origins from a separate holdout-only target table, which is exactly what fed the metrics before.
  - No metric, loss, test, family or common-origin rule changed.
  - A regression test now runs the real schedule sections on a holdout evaluation; it fails without the fix.
- **Procedure.**
  - The fix is committed, and the local tag `spec-frozen` is moved to the fix commit. The original tag target `38fa067` is recorded here.
  - The evaluation stages are rerun once.
  - Every rerun parquet file is then compared by SHA-256 with its preserved counterpart, to show the fix changed no number.
- **Status (stopped for owner review).** The fix is committed, but the tag `spec-frozen` was **not** moved: it still points at `38fa067`, so every `--holdout` command remains refused. Moving the tag and rerunning the evaluation stages awaits the owner's decision. The completed holdout backtest (`backtest/holdout-Ad937a1d3-Bfa4645b6-424cd81850`) and VaR (`var/holdout-Ad937a1d3-Bfa4645b6-c38a6786d1`) artifacts were produced at `38fa067` and have not been opened.

## 2026-12-12 — owner approval and corrective tag

- **Owner approval (verbatim excerpt).** "I approve a controlled continuation of Milestone 9". Conditions:
  - preserve `38fa067` as the permanent audit reference, using a separate corrective tag;
  - verify that the fix is limited to the alignment bug;
  - rerun only the five failed evaluation stages, exactly once;
  - compare all 57 preserved tables by hash, and stop if any number differs;
  - do not rerun the backtest or VaR.
- **Fix scope verified** (`git diff 38fa067 c331238 -- src tests`):
  - only `evaluate_experiment` changed, plus one regression test;
  - the target table passed to `common_origins` and `coverage_table` is the same object the old code passed;
  - the metric, DM, MZ, exclusion and view-2 tables are derived only from those;
  - no model, feature, training, scoring, trading or evaluation rule changed.
- **Corrective tag.**
  - `spec-frozen` stays on `38fa067`, the permanent audit reference.
  - The gate (`volengine.holdout.authorise`) now lets the newest owner-approved corrective tag govern, so only one commit is authorised at a time. A test shows the original commit is then refused.
  - The new local tag `spec-frozen-fix1` marks the commit that adds this gate change. It is not pushed.
- **Also in this commit.** The CI timeout rises from 10 to 20 minutes (owner instruction). CI has still never run remotely: every "passed" in this log is a local run.

## 2026-12-12T17:58:13+00:00

- stage: `evaluate A B`
- commit: `ea95c56596787c338587bbccd52fe14832dfe49a` (tag `spec-frozen-fix1`)

## 2026-12-12T17:58:17+00:00

- stage: `robustness evaluate xgb_full_enc xgb_full_vixlag xgb_full_rolling har_rolling garch_rolling`
- commit: `ea95c56596787c338587bbccd52fe14832dfe49a` (tag `spec-frozen-fix1`)

## 2026-12-12T17:58:24+00:00

- stage: `robustness evaluate garch_tol`
- commit: `ea95c56596787c338587bbccd52fe14832dfe49a` (tag `spec-frozen-fix1`)

## 2026-12-12T17:58:28+00:00

- stage: `robustness evaluate har_log`
- commit: `ea95c56596787c338587bbccd52fe14832dfe49a` (tag `spec-frozen-fix1`)

## 2026-12-12T17:58:33+00:00

- stage: `robustness evaluate xgb_full_log_rv xgb_full_log_ratio`
- commit: `ea95c56596787c338587bbccd52fe14832dfe49a` (tag `spec-frozen-fix1`)

## 2026-12-12 — evaluation rerun result (at `ea95c56`, tag `spec-frozen-fix1`)

- **What ran.** The five evaluation stages ran exactly once each, and all exited 0. Each wrote its tables, `report.md` and `manifest.json` (commit `ea95c56`).
- **Hash check.**
  - All 57 regenerated parquet files are byte-identical (SHA-256) to the preserved first-attempt files.
  - No table is missing, and the rerun wrote no extra table.
  - The preserved files are unchanged.
  - The fix therefore changed no number.
- **Not rerun.** The backtest (`424cd81850`) and VaR (`c38a6786d1`) holdout stages, which had completed at `38fa067`.
- **Inspection order.**
  - The first-attempt holdout metric tables were generated at `38fa067` and were not opened before the fix.
  - No holdout result of any stage was viewed until this hash check had passed.

- **Correction to the entry above (`a8241d9`).** It first said the manifests were "not dirty". In fact every holdout artifact records `dirty: true`, at `38fa067` and at `ea95c56` alike. The reason is by design:
  - each `--holdout` stage appends its own entry to this log before it runs;
  - the gate refuses any other uncommitted change.

  So the working-tree difference from the recorded commit was this log file only.

## 2026-12-12 — Deterministic rerun for reproducibility (milestone 9, part K)

Not a new holdout evaluation. Identical inputs and methodology, run to verify reproducibility, as permitted by the owner's instructions.

- **Where.**
  - A separate git worktree, detached at `spec-frozen-fix1` (`ea95c56`), in a scratch directory outside the repository.
  - Its own locked Python 3.12.16 environment (xgboost 3.4.1, numpy 2.5.5), importing the worktree's own source.
  - Its own `artifacts/` directory, holding a copy of the snapshot only.
  - The configs were unchanged, so the config hashes and artifact ids are the same.
- **What ran.** Every holdout stage, once, through the normal gate: snapshot verify, both feature builds, all 36 walk-forward model runs, evaluate, the four robustness evaluations, backtest and VaR. All exited 0.
- **Logging.** The gate appended 11 entries to the worktree's copy of this log, not to this file. This entry records the run instead.
- **The logged holdout artifacts in this repository were not touched.**
- **Comparison** (`scripts/compare_holdout_rerun.py`; output in `docs/review/m9/deterministic_rerun_comparison.txt`):
  - 45 artifact directories compared; 0 files missing, 0 extra.
  - All 225 data files (parquet) are **byte-identical**: features, all predictions, evaluation, robustness, backtest and VaR.
  - Five `report.md` files differ, only in wall-clock `seconds` columns.
  - Manifests differ only in commit, creation time and runtime.
  - The backtest and VaR stages, originally run at `38fa067`, reproduce byte for byte at `ea95c56`.
