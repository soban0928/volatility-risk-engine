# Data conventions

What the data layer (milestone 1) produces and what later milestones may assume. Rules D1 to D9 are in `docs/SPECIFICATION.md`, section 3; this document describes how they are implemented.

## Sources

| Series | Source | Request | Notes |
|---|---|---|---|
| SPY and eleven sector ETFs | Yahoo Finance via `yfinance` | `Ticker.history(period="max", interval="1d", auto_adjust=False, actions=True)` | Unadjusted OHLC, separate adjusted close, dividends, splits, capital gains |
| VIX (`^VIX`) | Yahoo Finance via `yfinance` | Same | Close used; volume is always zero |
| 3-month T-bill rate (`DTB3`) | FRED | `https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3` | Percent per year, bank-discount basis. Original CSV bytes are kept |

`auto_adjust=False` is deliberate. With `True`, yfinance overwrites OHLC with adjusted values and drops the adjusted close, hiding the adjustment factor.

## Snapshots

A snapshot is a directory under `artifacts/snapshots/<snapshot_id>/` that is written once and never modified.

```
raw/<name>.parquet      each series exactly as downloaded
raw/DTB3.csv            FRED's own bytes
clean/prices.parquet    cleaned ETF panel
clean/vix.parquet
clean/tbill.parquet
clean/calendar.parquet
clean/issues.parquet    every validation finding
quality_report.md
manifest.json
```

- **Identifier:** `<UTC creation time>-<first 8 hex digits of the raw dataset hash>`. Snapshots built from the same raw data share the suffix.
- **Manifest:** creation time, environment versions, data settings and their hash, and for every series its source, symbol, request, download time, row count, date coverage, content hash and file hashes. Clean files get the same treatment.
- **Two kinds of hash.** The *file hash* is SHA-256 of the bytes on disk and detects any tampering. The *content hash* is SHA-256 of the data itself (column names, dtypes, index, values) and is independent of Parquet encoding and of timestamp resolution.
- **Never overwritten.** Every file is opened in exclusive-create mode. Creating a snapshot whose directory exists fails.
- **Not committed.** `artifacts/` is ignored by git. The quality report and manifest of the pinned snapshot are copied to `docs/data_quality/` so reviewers can read them.

### Download versus load

| Operation | Command or function | Network |
|---|---|---|
| Download new data into a new snapshot | `volengine snapshot create --config A --config B` | Yes |
| Re-clean stored raw data into a new snapshot | `volengine snapshot create ... --from-raw <id>` | No |
| Check a snapshot against its manifest | `volengine snapshot verify --config A` | No |
| Load data for an experiment | `volengine.data.store.load_dataset(cfg)` | No |

Experiments read the snapshot pinned as `data.snapshot_id` in their config. Because the pin is part of the config, it is part of the config hash stamped on every later artifact.

`load_dataset` verifies every hash first and refuses a snapshot that is incomplete, altered, or built with different data settings.

### Development mode and the holdout

`load_dataset(cfg)` returns rows from the experiment's start up to the session before the holdout start `H`. No holdout row is loaded. `include_holdout=True` exists only for the single logged holdout run of milestone 9.

## Dates

- **Session date.** Yahoo stamps daily bars at midnight in the exchange's own zone: New York for the ETFs, Chicago for VIX. The session date is that local calendar date; the zone is dropped without conversion.
- **Master calendar (D1).** The sessions on which SPY has a valid row. Nothing is reindexed to calendar days.
- **Cutoff.** Sessions on or after the New York date of the download are excluded from the clean data, because a bar fetched on its own session date may still be revised. This costs at most one session. Excluded rows remain in the raw files.
- **`D_end`:** the last session of the master calendar.
- **`H`:** the first session after `D_end` minus `holdout_years`.
- **Experiment start:** the first session on or after `start_date` (experiment B), or the first session after `D_end` minus `window_years` (experiment A).

## `clean/prices.parquet`

Long format: one row per ticker per master-calendar session, from the ticker's first valid session to `D_end`.

| Column | Meaning |
|---|---|
| `date` | Session date |
| `ticker` | ETF symbol |
| `present` | `True` if the ticker has a valid row on this session |
| `open`, `high`, `low`, `close` | As downloaded. Yahoo's values are split-adjusted but not dividend-adjusted |
| `adj_close` | Yahoo's adjusted close: split- and dividend-adjusted |
| `volume` | As downloaded (split-adjusted). NaN if missing or negative |
| `dividends`, `splits`, `capital_gains` | Corporate actions recorded on the session |
| `adj_factor` | `adj_close / close` |
| `adj_open`, `adj_high`, `adj_low` | `open`, `high`, `low` multiplied by `adj_factor`. NaN when `ohlc_valid` is `False` |
| `ohlc_valid` | `False` if open, high or low is missing, non-positive, or violates `low <= open, close <= high` |
| `log_return` | `ln(adj_close[t] / adj_close[t-1])` |
| `simple_return` | `adj_close[t] / adj_close[t-1] - 1` |

Guarantees:

- **No fabricated prices (D3).** A session a ticker lacks is a row with `present = False` and NaN in every numeric column. Nothing is forward-filled, back-filled or interpolated.
- **No return across a gap (D4).** Returns are computed between consecutive master sessions. The row after a missing session has NaN returns; a multi-session return is never substituted.
- **No rows before inception.** A ticker's first row is its first valid session.
- **Unusable rows are excluded, not repaired.** A missing or non-positive close or adjusted close makes the row `present = False` and is logged as an error.
- **Extreme and stale values are kept (D7).** They are flagged for review only.

### Which return to use

- `log_return` for every volatility quantity (targets, features, GARCH).
- `simple_return` for portfolio accounting and VaR breaches.

Both are total returns from adjusted closes. Using the unadjusted close would show a spurious loss on every ex-dividend date.

### Range-based estimators

Use `adj_open`, `adj_high`, `adj_low` and `adj_close`. All four are scaled by the same factor within a session, so within-bar ratios such as `high/low` are unchanged, while overnight ratios such as `open[t] / close[t-1]` are correctly adjusted across ex-dividend dates. Rows with `ohlc_valid = False` must be treated as missing for these estimators.

## `clean/vix.parquet`

| Column | Meaning |
|---|---|
| `date` | Master-calendar session |
| `vix_close` | VIX close. NaN if Yahoo has no row for the session (D5); never filled |
| `present` | `True` if `vix_close` is available |

The VIX close is struck at 16:15 New York time, fifteen minutes after the ETF close. Alignment is by session date only (specification F2). VIX rows on days the equity market was closed are dropped and logged.

## `clean/tbill.parquet`

| Column | Meaning |
|---|---|
| `date` | Master-calendar session |
| `dtb3` | Rate FRED published for the session, percent per year. NaN if none |
| `dtb3_carried` | Last rate published on or before the session (D6) |
| `is_carried` | `True` if `dtb3` is NaN and the rate was carried |
| `carry_age_days` | Calendar days since the observation used |
| `rf_simple` | Simple return on cash over the period ending at this session |

`rf_simple[s] = dtb3_carried[s-1] / 100 / 360 * calendar_days(s-1, s)` (specification S1). It uses only observations dated on or before the previous session, and weekends and holidays accrue.

**Information timing.** FRED publishes the DTB3 value for a day on the following business day, so the rate dated `s-1` is not yet public at the close of `s-1`. This is harmless here because `rf_simple` is realised cash accrual used only in return accounting (specification 7.3) and excess returns. It is never an input to a forecast, a feature or a portfolio weight. The carry-forward uses only observations dated on or before the session, never a later one. If a future milestone wanted the rate as a decision input, it would need an extra one-session publication lag. The day count comes from `strategy.day_count`.

The rate is quoted on a bank-discount basis and is used as a simple rate, which slightly understates the true yield (specification S5).

## Validation findings

`clean/issues.parquet` has columns `check`, `severity`, `series`, `date`, `detail`.

| Check | Severity | Meaning | Action taken |
|---|---|---|---|
| `missing_close`, `missing_adj_close`, `nonpositive_price` | error | Unusable price | Row excluded |
| `missing_session` | warning | No valid row on a master session inside the ticker's span | Left as an empty row |
| `invalid_ohlc` | warning | Open/high/low unusable | Adjusted OHL set to NaN; close kept |
| `invalid_volume`, `zero_volume` | warning | Volume missing, negative or zero | Negative or missing set to NaN |
| `duplicate_date` | warning | Identical duplicate rows | One kept |
| `date_order` | warning | Rows out of order | Sorted |
| `off_calendar` | warning (ETF), info (VIX) | Row on a non-master session | Dropped |
| `stale_price` | warning | Close unchanged for three or more sessions | Kept |
| `extreme_return` | warning | Absolute log return above `outlier_abs_log_return` | Kept |
| `adjustment_mismatch` | warning | Adjusted close disagrees with recorded distributions | Kept |
| `missing_master_session` | warning | Most other tickers traded on a date SPY lacks | None; reported |
| `weekend_session` | warning | Master session on a weekend | None; reported |
| `coverage_ends_early`, `coverage_starts_late` | warning | A series does not cover what it should | None; reported |
| `unexpected_series` | warning | Raw data contains a series not in the config | Ignored |
| `vix_missing` | warning | No VIX close on a session | Left NaN |
| `tbill_carried` | info, or warning beyond 7 days | No published rate | Carried |
| `tbill_negative` | info | Published rate below zero | Kept |
| `after_cutoff` | info | Rows on or after the cutoff date | Not used |

Duplicate dates with *conflicting* values are fatal: the snapshot is marked `failed_cleaning`, the raw files are kept for inspection, and nothing is guessed.

## Cutoff rule (D10) in detail

- **Time zones.** The cutoff is the New York calendar date of the earliest download, converted with daylight-saving rules (tested on both sides of midnight in EST and EDT and on the clock-change day).
- **Exchange holidays and weekends.** A download on a day without a session excludes nothing that was complete: the previous session is kept.
- **Early closes.** A bar dated on the download date is always excluded, even when the market closed early and the bar is complete. The rule cannot distinguish a finished early-close bar from one in progress. Cost: at most one session.
- **Incomplete bars.** The excluded bar stays in the raw files and is reported as `after_cutoff`.
- **What D10 cannot catch.** Bars dated before the download date are assumed final. A late correction to such a bar (for example a revised volume) published after the download is not detected.

## Limitations caused by data revisions

- **Yahoo's adjusted history is not point-in-time.** Every new distribution rescales the entire adjusted-close history, and old bars are occasionally corrected.
- **It is not even stable from one request to the next.** During development, two downloads nine minutes apart (2026-11-17, 00:03 and 00:12 UTC) returned different adjusted closes in 62,402 cells. Other columns were identical. The largest relative difference was 1.5e-6, and the largest resulting change in a daily log return was 1.9e-6. The differences look like floating-point noise in the adjustment, but they mean a fresh download never reproduces a snapshot byte for byte.
- **Consequence.** Results are reproducible only from the pinned snapshot. Someone without it can create a new one, will get a different identifier, and should expect numerically close but not identical results.
- **The data cannot be redistributed** under Yahoo's terms, so the snapshot itself is not in the repository. Its manifest and quality report are.
- **FRED revisions** to DTB3 are rare but possible; the original CSV is stored.

## Features: undefined values (milestone 2, confirmed 2026-12-10)

No feature is ever infinite: `build_features` asserts this. Undefined values are stored as missing (NaN) and remove the row from every tier that contains the feature. Nothing is clipped, floored or imputed.

| Feature | Case | Result |
|---|---|---|
| 1, 2, 14 (`abs_ret`, `rv_n`, `spy_rv_22`) | All returns in the window are zero | `0`, a valid value |
| 3 (`cumret_n`) | Always defined when the returns are | — |
| 4 (`downside_share_22`) | `Σ r² = 0` (zero denominator) | Missing |
| 5 (`drawdown_66`) | Prices are positive by construction (non-positive closes are excluded in cleaning) | Always defined |
| 6 (`rv_ratio_5_22`) | `rv_22 = 0` (zero denominator) | Missing |
| 7 (`volvol_22`) | `rv_5 = 0` anywhere in the 22 sessions (log of zero) | Missing; a constant `ln rv_5` gives a valid `0` |
| 8 (`pk_n`) | `H = L` | `0`, a valid value. `L ≤ 0` or an invalid bar: missing |
| 9 (`gk_n`) | Negative daily term (possible only for an invalid bar) | Missing. `O = H = L = C` gives `0` |
| 10 (`log_volume_rel_22`) | `V_t = 0` (log of zero) or a zero window mean | Missing |
| 11, 13 (`vix`, `vix_change_5`) | VIX missing in the window | Missing |
| 12 (`vix_rv22_ratio`) | `rv_22 = 0` (zero denominator) | Missing |
| 15, 16 (`xs_mean_rv_22`, `xs_dispersion_5`) | Any of the nine missing in the window | Missing, never a partial cross-section |
| 17 (`xs_mean_corr_66`) | Any of the nine missing, or constant over the window (undefined correlation) | Missing |
| Target | `RVar = 0` | Status `zero_variance`, `log_rv` missing |

**Dependencies of the market features.** Feature 14 depends on SPY only; features 15 to 17 depend on the fixed nine sector ETFs only. A gap in one of the nine never invalidates feature 14, and SPY never enters 15 to 17.

**Experiment boundary.** The feature builder receives only rows dated on or after the experiment start. The return dated at the first session uses the previous close (computed in the data layer) and is visible; nothing else dated before the start is.

