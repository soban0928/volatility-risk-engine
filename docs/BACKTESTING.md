# Volatility targeting and backtesting: accounting specification (milestone 6)

Written on 2026-12-11, before implementation. It interprets the frozen specification: section 7 (S1–S6), V6, E4 and the milestone 6 acceptance criteria. Choices the frozen text leaves open are marked **[convention]**. They are fixed here before any backtest result exists, and are listed in `docs/CHANGELOG_SPEC.md`. None changes a frozen parameter.

Development data only. The data loader truncates every series before the holdout (H2), and no holdout row is loaded.

## 1. Scope

- **Traded asset:** SPY only (7.1). The frozen specification defines no sector-ETF strategy and no multi-asset allocation, so no sector strategy is reported as a result.
  - XLE (experiment A) and XLF (experiment B) appear only in two labelled single-asset diagnostics (sections 10 and 11). These illustrate the documented XGBoost spike and the GARCH parameter reuse.
- **Strategies:** one volatility-targeted strategy per **primary-set** model, namely `rw`, `ewma`, `har`, `garch` and `xgb_full` (7.4). Every model's role is read from its stored predictions. Anything other than `primary` is rejected.
  - Secondary and robustness models are not traded.
- **Benchmarks:**
  - unscaled buy-and-hold SPY;
  - one constant-exposure benchmark per strategy (7.4).
- **Forecasts:** the only input is the stored out-of-sample predictions (milestones 3–5), verified against their manifests on load. No model is refitted.

## 2. Notation and timing

Sessions are master-calendar trading days, indexed `s`. Everything dated `s` refers to the period ending at the close of `s` (7.2).

| Symbol | Meaning |
|---|---|
| `t` | Forecast origin. Data through the close of `t` is final |
| `V_t` | Stored forecast: annualised variance of SPY over sessions `t+1 … t+5` |
| Availability | After 16:15 ET on session `t` (the VIX close, the last input, is struck at 16:15) |
| `w*_t = min(0.10 / sqrt(V_t), 1.5)` | Target weight, the fraction of NAV invested in SPY |
| Execution | Close of session `t+1`, at the adjusted closing price. The trade is sized on the NAV and drifted weight at that close |
| `h_s` | Weight held **during** session `s` (close `s−1` → close `s`), set at the close of `s−1` after trading. This is the beginning-of-period weight |
| `d_s` | Drifted weight at the close of `s`, **before** trading. This is the end-of-period weight |
| `R_s` | SPY simple total return over session `s`: `adj_close_s / adj_close_{s−1} − 1` |

**Lag rule (frozen).** `h_s = w*_{s−2}`. The shift is applied in exactly one function, `backtest.strategy.held_targets`.

A signal from origin `t`:
- is never used for `R_{t+1}`;
- earns only `R_{t+2}`;
- is then superseded by `w*_{t+1}`.

Forecast evaluation still scores `V_t` against sessions `t+1 … t+5`. This one-session offset is the cost of a realistic execution lag, and is not corrected (7.2).

## 3. Accounting (frozen section 7.3)

```
rf_s = DTB3_carried[s−1] / 100 / 360 × days(s−1, s)                cash rate (S1)
b_s  = 0.0050 / 360 × days(s−1, s)                                  borrowing spread (S2)
g_s  = h_s·R_s + (1 − h_s)·rf_s − max(h_s − 1, 0)·b_s               gross return of session s
d_s  = h_s·(1 + R_s) / (1 + g_s)                                    drifted weight at close s
τ_s  = |h_{s+1} − d_s|                                              turnover at close s (S3)
N_s  = (1 + g_s)·(1 − c·τ_s) − 1,  c = 0.0001                       net return of session s
NAV_s = NAV_{s−1}·(1 + N_s)
```

**Simple returns throughout.**
- Portfolio accounting uses `R_s` (simple returns), never log returns. A weighted log return is not the log return of a portfolio, so log returns are not used here.
- Compounding is by product, `NAV_s = Π(1 + N)`.
- Log returns appear nowhere in the engine.

**Self-financing.**
- The NAV is split as `h_s` in SPY and `1 − h_s` in cash. Cash is negative when `h_s > 1`.
- Nothing enters or leaves the portfolio except returns, interest and costs.

**Cash and financing** (S1, S2):
- Positive cash `1 − h_s > 0` earns `rf_s`.
- Negative cash (borrowing `h_s − 1`) pays `rf_s` through the same term `(1 − h_s)·rf_s`, plus the spread `b_s` on the borrowed fraction only, `max(h_s − 1, 0)`.
- The spread is never charged on unborrowed capital, and the rate is never counted twice.
- `days(s−1, s)` counts calendar days, so weekends and holidays accrue. Friday to Monday is 3 days.
- `rf_s` uses the rate dated `s−1`, carried forward on bond-market holidays (D6).

**Transaction costs.**
- **Size.** At the close of `s` the portfolio trades from the drifted weight `d_s` to the next held weight `h_{s+1}`. Turnover is measured against the actual drifted weight (S3), not the previous target.
- **Charge.** The cost is `c·τ_s` times the pre-trade NAV `NAV_{s−1}(1 + g_s)`. It is deducted from NAV at that close, so it reduces the net return of session `s` (7.2).
- **Once per rebalance.** Each rebalance has one turnover `τ_s`, charged once. The next session's `g_{s+1}` contains no cost term.
- **[convention] Post-trade weight.** After the cost, the held weight is exactly `h_{s+1}` of the post-cost NAV. The frozen formula measures turnover as `|h_{s+1} − d_s|` against pre-cost NAV. Exact trade sizing would use `|h_{s+1}(1 − cτ_s) − d_s|`. The difference is `c·τ_s·h_{s+1}` of NAV, at most `1e-4 × 3 × 1.5 = 4.5e-4` of turnover and about 4.5e-8 of NAV per session. It is disclosed and not corrected, because the frozen 7.3 formula is kept exactly.

**Gross and net.**
- `g_s` is gross of transaction costs, but includes interest and the financing spread.
- `N_s` is net of everything.
- Gross NAV is `Π(1 + g_s)`.

## 4. Initial state, terminal treatment and gaps

**[convention] Common period.**
- For each view, the strategy origins are SPY's V6 common origins `t_0 … t_L`: the dates at which all ten frozen models have a forecast and a realised target. In development these are consecutive sessions in both experiments, with no gaps (checked: A 1,183 origins, 2020-02-27 to 2024-11-06; B 4,171 origins, 2008-04-15 to 2024-11-06).
- **Accounting sessions** are `s = t_0 + 1 … t_L + 2`, so every common origin's weight is held for exactly one session.
- Every strategy and benchmark in a view uses exactly these sessions, the same initial NAV of 1 and the same initial state. No strategy gets extra return observations from earlier forecast availability.

**[convention] Initial state (S4).**
- At the close of `t_0` the portfolio is all cash, with `NAV_{t_0} = 1` and `d_{t_0} = 0`.
- Under the one-session lag, no weight is executable yet, so `h_{t_0+1} = 0`. Session `t_0 + 1` earns `rf`.
- The first trade is at the close of `t_0 + 1`, to `w*_{t_0}`, and is charged like any other trade.

**[convention] Terminal treatment.**
- The last accounting session is `t_L + 2`. It is held at `w*_{t_L}`.
- There is no trade at its close (`τ = 0`) and no liquidation cost. The final NAV is marked to market.
- The same rule applies to the benchmarks.

**[convention] Missing forecasts inside the period.**
- No forecast is forward-filled. If `w*_{s−2}` does not exist for an accounting session (a gap in the common origins), the portfolio does not trade at the close of `s−1`: `h_s = d_{s−1}`, the drifted weight, with `τ_{s−1} = 0`.
- Each such session is counted and flagged (`no_signal = True`).
- No session is dropped from the calendar. Returns between eligible origins are always earned at the weight actually held.
- **Development data has no such session** for SPY. The rule exists for completeness and is tested.

**[convention] Invalid inputs.**
- A forecast that is non-finite or non-positive raises an error. None exist; the stores assert it.
- So does a missing SPY return or `rf` on an accounting session. Development data has none.

**[convention] Non-positive NAV.**
- If `1 + N_s ≤ 0`, the strategy is ruined at session `s`: NAV is set to 0, later returns are undefined, and statistics are reported with `ruined = True` and the ruin date.
- With the frozen cap of 1.5 this needs a one-day SPY loss of 67%. It is reachable only in tests.

## 5. Benchmarks

| Benchmark | Held weight | Trading |
|---|---|---|
| Buy-and-hold SPY | `h = 0` for session `t_0 + 1`, then `h_s = 1` | One purchase at the close of `t_0 + 1`, charged. With `h = 1`, `d_s = 1` exactly, so there is no further turnover |
| Constant exposure (one per strategy) | `h = 0` for session `t_0 + 1`, then `h_s = w̄` | Rebalanced daily to `w̄` against the drifted weight, with the same costs and financing |

- `w̄` is the strategy's mean held weight over sessions `t_0 + 2 … t_L + 2`.
- `w̄` is known only after the fact, so the constant-exposure benchmark is an attribution benchmark, not an investable rule (7.4). It separates the effect of the *average* exposure from the effect of *timing* the exposure.

## 6. Views (experiment A, experiment B, and B on A's dates)

| View | Forecasts | Sessions |
|---|---|---|
| 1. A | A's stored predictions | A's SPY common origins |
| 2. B on A's dates **(fresh simulation)** | B's stored predictions | A's SPY common origins (`t_0` = 2020-02-27). Initial state as in section 4: starts in cash with NAV 1 |
| 3. B | B's stored predictions | B's SPY common origins |

- **[convention]** View 2 is a **fresh simulation** starting on A's first common origin. It has the same initial state and sessions as view 1, so A and B differ only in their forecasts.
- **Continuous slice (reported separately).** View 3's NAV path restricted to view 2's accounting sessions and rebased to 1. It differs from the fresh simulation only in its starting position: it is already invested at `d` on the first session, with no initial purchase.

## 7. Performance statistics (7.5)

Let `N_s`, `s = 1 … n`, be the net session returns of the accounting sessions, `x_s = N_s − rf_s` the excess returns, and `A = 252`.

| Statistic | Formula |
|---|---|
| Cumulative net return | `NAV_n − 1`, with `NAV_0 = 1` |
| CAGR | `NAV_n^(A/n) − 1` (geometric; sessions, not calendar days) |
| Annualised arithmetic mean | `A · mean(N)`. Reported next to CAGR; not the same thing |
| Annualised volatility | `sqrt(A) · sd(N)`, sample standard deviation (`ddof = 1`) |
| Sharpe ratio | `sqrt(A) · mean(x) / sd(x)`, excess over the same `rf_s` the cash earns |
| Sortino ratio | `A · mean(x) / (sqrt(A) · sqrt(mean(min(x, 0)²)))` |
| Maximum drawdown | `max_s (1 − NAV_s / max_{u≤s} NAV_u)`, including `NAV_0 = 1` |
| Calmar | `CAGR / maximum drawdown` |
| Skewness, excess kurtosis | Population moments of `N` (`bias=True`, Fisher, so normal = 0) |
| Worst session | `min N` |
| Held weight | Mean, median, 1/5/25/75/95/99% quantiles and maximum of `h_s` over forecast-driven sessions `t_0 + 2 … t_L + 2` |
| Cap binding | Share of origins with `0.10 / sqrt(V_t) > 1.5` |
| Very low target exposure | Share of origins with `w*_t < 0.25` and `< 0.10` (thresholds fixed here, before results) |
| Annualised turnover | `A · mean(τ)` |
| Transaction cost drag | `Σ c·τ_s·(1 + g_s)`, the sum of costs as fractions of the previous NAV. Annualised: `A · mean(·)` |
| Financing | Annualised mean of: cash interest `max(1 − h, 0)·rf`, borrowing interest `max(h − 1, 0)·rf` and spread `max(h − 1, 0)·b` |
| Gross statistics | The same statistics on `g_s` |
| Realised volatility against target | Full-period annualised volatility minus 0.10. Rolling 66-session annualised volatility: mean, sd, 5/95% quantiles, RMSE against 0.10, share of windows outside [8%, 12%] |

Higher return alone is not evidence of better risk targeting. Tracking of the 10% target is judged on the realised-volatility rows.

**S6 inference** (frozen, no other tests are added):
- A stationary bootstrap (Politis–Romano) with geometric block lengths of mean 21 sessions, wrapping circularly, 10,000 resamples, and seed `cfg.seed`.
- The same resampled indices are used for every series in a view. That pairs the strategies with buy-and-hold.
- Reported: 95% percentile intervals for each Sharpe ratio, and for each strategy's Sharpe minus buy-and-hold's.

## 8. Robustness and sensitivity (reported separately)

- **7.6 sensitivity grid:**
  - target volatility {8, 10, 12, 15}%;
  - cap {1.0, 1.5, 2.0};
  - cost {0, 1, 5, 10} bp;
  - lag {0, 1}.

  That is 96 cells per strategy and view, development only. It is reported to show fragility and is never used to choose parameters.
  - **Lag 0** (`h_s = w*_{s−1}`) is not executable in practice, since the forecast exists only after 16:15. It is a sensitivity only.
  - **[convention]** Under lag 0 the accounting sessions are `t_0 + 1 … t_L + 1`. The first trade is at the close of `t_0`, charged at the start (`NAV` after the cost is `1 − c·w*_{t_0}`), and each origin's weight is still held for exactly one session.
- **Publication-lagged financing** (approved 2026-12-10):
  - `rf_s = DTB3_carried[s−2] / 100 / 360 × days(s−1, s)`, for both cash interest and borrowing.
  - The spread and everything else are unchanged.
  - The excess returns for the Sharpe ratio use the same lagged `rf`.
  - Frozen parameters, all five strategies and benchmarks, all three views.
- Robustness models (for example `xgb_full_enc`) are not traded.

## 9. Diagnostics defined in advance

**Crisis windows (E4):** 2008-09-01 to 2009-03-31 (B only), and 2020-02-20 to 2020-04-30.
- **[convention]** Recovery windows are the six calendar months after each: 2009-04-01 to 2009-09-30, and 2020-05-01 to 2020-10-31. They were fixed here before results.
- Per window: cumulative net return, annualised volatility, maximum drawdown, mean held weight, turnover and costs for each strategy and buy-and-hold.
- Also the return difference from buy-and-hold, and the **return capture**: the strategy's cumulative return divided by buy-and-hold's.
  - **[convention, amended during implementation, before any result was reported]** The capture ratio is shown only when buy-and-hold's window return is at least 5% in absolute value. Near zero the ratio is unstable: in A's 2020 crisis window, buy-and-hold returned −1.4% and the ratios ranged from −1.3 to +0.5. The difference is always shown.
- All windows are restricted to the accounting sessions.

**XGBoost forecast-spike diagnostics (descriptive, no new strategy):**
- **Spike definition [convention]:** an origin where `sqrt(V_t) ≥ 1.5 × rv_22_t`, the forecast volatility at least 1.5 times the trailing 22-session realised volatility. It is defined for every primary model, so `xgb_full` is compared with the others.
- Reported:
  - frequency and size of spikes and of very low target weights (< 0.25, < 0.10);
  - exposure changes `w*_t − w*_{t−1}` at spikes;
  - turnover and cost in the five sessions from each spike;
  - the ten largest forecasts per model, with their weights and the realised volatility;
  - crisis and recovery performance;
  - whether low exposure lowered realised volatility or only forfeited return. The comparison is against buy-and-hold and against the strategy's own constant-exposure benchmark.
- **XLE example (experiment A):** the weight path a hypothetical single-asset XLE volatility-targeting position would have had under `xgb_full` and `garch` from 2020-03-01 to 2020-06-30. It uses the same engine and rules on XLE's V6 common origins. **Diagnostic only, not a strategy.**

**GARCH parameter reuse:**
- SPY's `garch` predictions use reused parameters at **no** origin in either experiment (`params_reused = 0`; parameter age is at most 20 sessions). So reuse cannot affect the primary SPY strategy. This is stated and verified in code.
- To show what reuse would do where it occurs, the reused-parameter forecasts of the assets with the longest reuse (XLE in A, XLF in B) are compared with the `garch_tol` sensitivity variant from milestone 4. The comparison covers:
  - the number of affected origins and the parameter age;
  - the implied target-weight differences;
  - the single-asset diagnostic performance difference.
- Diagnostic only.

## 10. Worked numerical example

Six accounting sessions.
- `c = 1 bp`, DTB3 = 5.00% throughout, spread 50 bp, day count 360.
- Session 2 follows a weekend (3 calendar days).
- The forecasts at origins `s0 … s4` are `V = 0.015625, 0.0064, 0.0025, 0.04, 0.01`, so `w* = 0.8, 1.25, 1.5 (capped from 2.0), 0.5, 1.0`. Hence `h_1 = 0` (cash) and `h_s = w*_{s−2}`.

The example covers:
- ordinary exposure (`0.8`);
- leverage (`1.25`, `1.5` at the cap);
- de-leveraging to a cash holding (`0.5`);
- full exposure (`1.0`);
- a weekend accrual;
- the terminal session.

| s | days | `R_s` | `h_s` | `rf_s` | `b_s` | `g_s` | `d_s` | `h_{s+1}` | `τ_s` | `N_s` | `NAV_s` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | +1.0% | 0 | 0.0001388889 | 0.0000138889 | 0.0001388889 | 0 | 0.8 | 0.8 | 0.0000588778 | 1.0000588778 |
| 2 | 3 | −2.0% | 0.8 | 0.0004166667 | 0.0000416667 | −0.0159166667 | 0.7966804979 | 1.25 | 0.4533195021 | −0.0159612771 | 0.9840966609 |
| 3 | 1 | +1.5% | 1.25 | 0.0001388889 | 0.0000138889 | 0.0187118056 | 1.2454454666 | 1.5 | 0.2545545334 | 0.0186858738 | 1.0024853669 |
| 4 | 1 | +0.5% | 1.5 | 0.0001388889 | 0.0000138889 | 0.0074236111 | 1.4963913724 | 0.5 | 0.9963913724 | 0.0073232323 | 1.0098268001 |
| 5 | 1 | −1.0% | 0.5 | 0.0001388889 | 0.0000138889 | −0.0049305556 | 0.4974527183 | 1.0 | 0.5025472817 | −0.0049805625 | 1.0047972946 |
| 6 | 1 | +2.0% | 1.0 | 0.0001388889 | 0.0000138889 | 0.0200000000 | 1.0 | — (terminal) | 0 | 0.0200000000 | 1.0248932405 |

How each regime works out:
- **Cash (s = 1).** `g = rf`. The trade to 0.8 costs `1e-4 × 0.8 × (1 + g) = 8.0e-5` of NAV.
- **Weekend (s = 2).** Three days of interest on the 20% cash: `0.2 × 0.05 × 3/360`.
- **Leverage (s = 4).**
  - `g = 1.5 × 0.005 − 0.5 × rf − 0.5 × b = 0.0075 − 0.0000694444 − 0.0000069444`.
  - Borrowing pays `rf` and the spread on the 0.5 borrowed only.
- **Drift and turnover (s = 2).**
  - SPY fell, so the 0.8 holding drifted to `0.79668`.
  - Turnover is `1.25 − 0.79668 = 0.45332`, not `1.25 − 0.8 = 0.45`.
- **Full exposure (s = 6).**
  - `h = 1` gives `g = R` exactly, and `d = 1`.
  - No trade at the terminal close.

Gross NAV `Π(1 + g) = 1.0252014641`, so the six sessions cost `3.08e-4` in transaction costs.

The tests reproduce every cell to 1e-12. The expected values come from this independent computation, not from the engine.

## 11. Storage and reproducibility

**Location.** Write-once directory `artifacts/backtest/dev-<A config hash>-<B config hash>-<prediction content hash>/`. Contents:
- `sessions.parquet`: per view, strategy and session. Columns `h`, `R`, `rf`, `b`, `g`, `d`, `τ`, `N`, `NAV`, gross NAV, cost, financing components and `no_signal`.
- `stats.parquet`, `bootstrap.parquet` (intervals), `sensitivity.parquet`, `robustness_rf_lag.parquet`, `diagnostics_*.parquet`.
- `report.md`, SVG charts and `manifest.json`.

**Manifest contents.**
- The prediction manifests' content hashes and commits for every model consumed (primary, plus `garch_tol` for the diagnostic).
- Config hashes, the snapshot id, the code commit and its dirty flag.
- Python and package versions, including xgboost and numpy.
- Every strategy assumption from `cfg.strategy`, plus the conventions in this document.

**Determinism.**
- There is no wall-clock field except `created_utc` and the runtime in the manifest.
- A rerun is compared by content hash and refuses to overwrite.
- The bootstrap uses `numpy.random.default_rng(cfg.seed)`.

**Canonical environment:** Python 3.12 with the locked dependencies.

## 12. Milestone 6 close-out (2026-12-12, after approval)

*This section reported research results and is omitted from this public edition.*

