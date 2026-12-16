# Volatility Forecasting and Risk Targeting Engine

An educational quantitative research project. It asks whether a gradient-boosted tree model (XGBoost) forecasts five-day realised volatility of US equity ETFs better than standard econometric benchmarks. It also asks whether better forecasts translate into a better volatility-targeted portfolio, or into better-calibrated one-day Value at Risk.

The design was frozen in [docs/SPECIFICATION.md](docs/SPECIFICATION.md) before results were seen. The last two years of data were held back and evaluated once, under the frozen research methodology. Null and negative results are reported alongside positive ones.

> **Status.** The research is complete: the specification was frozen, the holdout was evaluated once, and the results below are final. This is a portfolio research project, not a maintained product or investment advice.
>
> **Try it without market data:** `uv sync && uv run volengine demo` runs the full dashboard on synthetic data (section 14). Every screenshot in this README comes from that demonstration, which describes no real market.

## 1. Research objective

Forecast annualised five-day realised variance for SPY and the eleven Select Sector SPDR ETFs.

- **Models:** XGBoost against four benchmarks (random walk, EWMA, HAR-RV, GARCH(1,1)).
- **Validation:** purged walk-forward validation.
- **Evaluation:**
  - forecast accuracy, with QLIKE loss and Diebold–Mariano tests;
  - economic value, through a 10%-volatility-target SPY strategy;
  - tail-risk calibration, through one-day 95% VaR coverage tests.

## 2. The problem

Volatility forecasts drive position sizing, risk limits and VaR. Simple models such as EWMA, HAR and GARCH are hard to beat, because realised volatility is persistent and the observable target is noisy: five squared daily returns are a rough estimate of the underlying variance.

Machine learning can use more information, such as intraday range, VIX and cross-asset stress. It can also overfit, cannot extrapolate beyond its training range, and needs careful validation when targets overlap in time. This project tests that trade-off under conditions designed to avoid self-deception:

- a frozen specification;
- identical evaluation origins for every model;
- purging of overlapping targets;
- a holdout that was evaluated once.

## 3. Research questions

1. **Primary (confirmatory).** On SPY in experiment A, does `xgb_full` have a different holdout QLIKE from GARCH and from HAR? (EWC Diebold–Mariano, Holm-adjusted, 5% level; [protocol](docs/HOLDOUT_PROTOCOL.md) section 6.)
2. Does a longer training history (experiment B, from 2005) help XGBoost?
3. Do the gains come from the algorithm, from pooling across assets, or from extra features? (Ablation and pooling models.)
4. Does forecast accuracy translate into better volatility-targeting performance?
5. Do the forecasts give calibrated one-day 95% VaR?

Only question 1 is confirmatory. Everything else is secondary or exploratory.

## 4. Key findings

Development and holdout results were evaluated separately. This edition states the findings qualitatively; the numbers are kept in the private research record (section 18).

**Primary hypothesis: not supported at the 5% level.** On the SPY holdout, XGBoost had the lowest QLIKE of the three primary models, but the Holm-adjusted Diebold–Mariano tests against GARCH and HAR did not reject. With about one hundred independent five-day windows the test cannot distinguish the models. That is not evidence that they are equally accurate.

**What the evidence supports:**

1. **Traditional econometric models compete strongly with machine learning.** In development, GARCH led the primary models on aggregate QLIKE in experiment A, and XGBoost led in experiment B; on the holdout, XGBoost led. No pooled comparison against GARCH, HAR or EWMA was significant after Holm adjustment in experiment A in either period. The random walk was clearly worse throughout.
2. **More history helped XGBoost in development, less clearly on the holdout.**
3. **Accuracy, economic performance and tail calibration are different objectives.** QLIKE rankings and strategy Sharpe rankings disagreed in both periods.
4. **Volatility targeting traded return for lower risk.** Every strategy had lower volatility and smaller drawdowns than buy-and-hold, but none had a higher Sharpe ratio, and for some the bootstrap interval for the difference lay entirely below zero. Against constant exposure at the same mean weight, timing added no risk-adjusted return.
5. **Extreme forecasts cause underexposure.** Forecast volatility spikes push target weights down sharply; the effect is material but bounded.
6. **Empirical residual quantiles fix unconditional VaR coverage, not clustering.** Filtered historical simulation gave no Kupiec rejection on the holdout, while normal quantiles under-covered for the random walk. Independence rejections remained for some models.

## 5. Architecture

```mermaid
flowchart LR
    Y[Yahoo prices<br/>Cboe VIX<br/>FRED DTB3] --> S[Snapshot<br/>raw + clean, hashed]
    G[volengine demo<br/>seeded synthetic prices] -.-> S
    S --> F[Features and targets<br/>dev / holdout stores]
    F --> W[Walk-forward<br/>refit every 21 sessions]
    W --> P[(Prediction stores<br/>with manifests)]
    P --> E[Evaluation<br/>QLIKE, DM, MZ]
    P --> B[Backtest<br/>vol targeting]
    P --> V[VaR<br/>FHS, normal, HS]
    E & B & V --> R[(Report artifacts<br/>parquet + markdown)]
    R --> A[Read-only API<br/>FastAPI]
    A --> D[Dashboard<br/>8 pages]
```

Every stage writes an artifact directory with a manifest recording its inputs, config hash, git commit and file hashes. Later stages refuse inputs whose manifests do not match. The holdout stores are separate from the development stores and are marked `includes_holdout: true`.

The API and dashboard only read verified artifacts. The dashboard is plain JavaScript modules with a vendored charting library (ECharts), no build step and no network access beyond the local server. The demonstration (dotted line) feeds synthetic prices into the same pipeline, so its artifacts pass the same checks.

## 6. Forecasting models

All models produce an annualised five-day variance forecast `V_t` on one shared refit schedule.

| Role | Model | Summary |
|---|---|---|
| Primary | `rw` | Last five squared returns, annualised |
| Primary | `ewma` | RiskMetrics, λ = 0.94 |
| Primary | `har` | HAR-RV by OLS per asset (1-, 5- and 22-session components) |
| Primary | `garch` | GARCH(1,1), zero mean, normal QMLE (`arch`); filter updated daily between refits |
| Primary | `xgb_full` | Pooled XGBoost on 17 feature groups; target `ln(RV_t / RV22_t)`; Duan smearing back-transform |
| Secondary | `xgb_close`, `xgb_ohlc` | Feature ablation (close-only; close plus OHLC) |
| Secondary | `har_pooled`, `xgb_close_asset`, `xgb_full_asset` | Pooling decomposition |
| Robustness | `garch_tol`, `har_log`, `xgb_full_enc`, `xgb_full_vixlag`, rolling-window variants | Reported separately, never promoted |

- **XGBoost tuning** uses a fixed grid, re-selected every 252 sessions on a purged validation tail, with early stopping.
- **The log-ratio target** was the one decision left open during development. It was chosen on development QLIKE in experiment A, before any holdout data was loaded.
- **Details:** [docs/XGBOOST.md](docs/XGBOOST.md), [docs/GARCH.md](docs/GARCH.md). The result sections of the methods documents are omitted from this edition.

## 7. Features and walk-forward validation

**Features (at origin t, using data to the close of t):**

- realised volatility over several windows;
- returns and drawdown;
- Parkinson and Garman–Klass range estimators;
- volume;
- VIX level and change;
- SPY and cross-sector volatility, dispersion and correlation.

**Target:** `RVar_t = (252/5) Σ r²_{t+1..t+5}`.

**Walk-forward:**

- **Refits:** every 21 sessions on an expanding window.
- **Purge:** a training row t is used at refit R only if t + 5 ≤ R.
- **Validation tail:** the last 252 usable rows tune XGBoost and estimate its smearing factor.
- **Minimum history:** 756 rows per asset.
- **Identical origins:** every model is scored on exactly the same origins.

**Experiments:**

- **A** sees data from 2016-11-14.
- **B** sees data from 2005-01-03.
- B restricted to A's origins is the only like-for-like A-against-B comparison.

## 8. Leakage prevention

- **Holdout gate.** In development the loader truncates data before the holdout start H = 2024-11-14. Development origins satisfy t + 5 < H.
- **Holdout run requirements.** The holdout run needs:
  - an explicit `--holdout` flag;
  - a clean working tree;
  - HEAD at the governing tag (`spec-frozen`, then the corrective `spec-frozen-fix1`).

  Every stage is logged in [docs/HOLDOUT_LOG.md](docs/HOLDOUT_LOG.md).
- **Purging** of overlapping five-day targets, at every refit.
- **Tuning and smearing** use only the purged in-train validation tail, never in-sample fits.
- **Timing.** The VIX close (16:15 ET) overlaps the target window by 15 minutes. This is disclosed, and a lagged-VIX robustness model is reported.
- **Verification.** 145 pre-holdout checks (`scripts/verify_holdout.py`) and a separate-route recomputation of the headline results from the stored forecasts, kept in the private research record.

## 9. Economic backtest

**Strategy (SPY):**

- target weight `w*_t = min(0.10 / sqrt(V_t), 1.5)`, traded at the close of t+1 and held from t+1 to t+2 (a realistic one-session execution lag);
- 1 bp cost per unit of turnover;
- cash earns the previous session's 3-month T-bill rate (ACT/360); borrowing above 1× pays 50 bp extra.

**Benchmarks:** buy-and-hold, and constant exposure at each strategy's mean weight. The constant-exposure benchmark is an attribution benchmark, not an investable rule.

**Statistics:** block-bootstrap intervals for Sharpe differences. The holdout portfolios start fresh at the first holdout origin.

Details: [docs/BACKTESTING.md](docs/BACKTESTING.md).

## 10. VaR and risk evaluation

**Definition:** one-day 95% VaR of the next session's simple return.

**Methods:**

- **Normal:** a normal quantile on each model's one-day variance.
- **FHS:** filtered historical simulation, using the empirical quantile of past standardised residuals.
- **HS:** plain historical simulation.

**Tests:**

- Kupiec (unconditional coverage);
- Christoffersen (independence and conditional coverage);
- pinball loss.

GARCH and EWMA use their native one-step forecasts; HAR and XGBoost five-day forecasts are scaled to one day (an approximation). Details: [docs/VAR.md](docs/VAR.md).

## 11. Results

The result tables are not included in this edition. The dashboard shows every analysis on synthetic data (section 14), and the methods documents describe how each statistic is computed.

## 12. Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). `.python-version` selects 3.12; uv installs it if needed:

```bash
git clone https://github.com/soban0928/volatility-risk-engine.git
```

```bash
cd volatility-risk-engine
```

```bash
uv sync --locked --extra dev
```

Or with pip (the versions are not locked):

```bash
pip install -e ".[dev]"
```

## 13. Reproduction

The research numbers need the pinned data snapshot `20261117T001257Z-a6bcd8bb`, which is not distributed (section 18). With it:

```bash
uv run volengine snapshot verify --config configs/experiment_a.yaml
```

```bash
uv run volengine features build --config configs/experiment_a.yaml
```

```bash
uv run volengine walkforward --config configs/experiment_a.yaml
```

```bash
uv run volengine evaluate --config configs/experiment_a.yaml --config configs/experiment_b.yaml
```

```bash
uv run volengine backtest --config configs/experiment_a.yaml --config configs/experiment_b.yaml
```

```bash
uv run volengine var --config configs/experiment_a.yaml --config configs/experiment_b.yaml
```

- **Experiment B.** Repeat `features build` and `walkforward` for `configs/experiment_b.yaml`.
- **Your own snapshot.** Without the pinned snapshot, `volengine snapshot create --config …` downloads a new one. Yahoo revises adjusted history, so expect close but not identical numbers.
- **The holdout run** is gated by [docs/HOLDOUT_PROTOCOL.md](docs/HOLDOUT_PROTOCOL.md) and was logged in [docs/HOLDOUT_LOG.md](docs/HOLDOUT_LOG.md).

## 14. Dashboard and demonstration

**Demonstration (no market data needed):**

```bash
uv run volengine demo
```

The first run builds synthetic artifacts into `./demo/` (approximately 6–15 minutes depending on hardware and concurrent workloads; done once). The command then serves the dashboard at `http://127.0.0.1:8000/dashboard`. It works offline. The demonstration:
- simulates five fictitious instruments, a volatility index and a short rate from a fixed seed;
- runs them through the unchanged research pipeline;
- marks every page with a "Synthetic demonstration" banner.

Its numbers describe no market and are not research results. Details are in [docs/DEMO.md](docs/DEMO.md).

**Research artifacts** (needs the private snapshot, section 13):

```bash
uv run volengine serve --config configs/experiment_a.yaml --config configs/experiment_b.yaml
```

| Page | Shows |
|---|---|
| Overview | The question, the primary comparison, a forecast chart, strategy and VaR summaries |
| Forecasting | Forecast against realised volatility per asset and model, errors, metrics; optional log scale |
| Model comparison | QLIKE, variance MSE, RMSE and MAE for all assets and the market asset; Diebold–Mariano tests with Holm adjustment; development against holdout; coverage; secondary comparisons |
| Backtesting | Linked NAV, drawdown, rolling volatility against the 10% target, and exposure; statistics, costs and financing; paired Sharpe intervals; constant-exposure attribution |
| Risk analytics | One-day 95% VaR against returns with the stored breach flags; Kupiec, Christoffersen and conditional-coverage tests; FHS against normal; cuts; warm-up |
| Robustness | Feature tiers, pooling, robustness variants, the strategy sensitivity grid (lag 0 marked not executable), lagged financing, the five-day VaR diagnostic |
| Methodology | The frozen design in brief |
| Provenance | Snapshot, config hashes, artifacts, environment, date ranges and an on-demand hash check |

![Overview (synthetic demonstration data)](docs/screenshots/demo-overview.jpg)
*Overview, synthetic demonstration data.*

![Model comparison (synthetic demonstration data)](docs/screenshots/demo-comparison.jpg)
*Model comparison, synthetic demonstration data.*

![Backtesting (synthetic demonstration data)](docs/screenshots/demo-backtesting.jpg)
*Backtesting, synthetic demonstration data.*

![Risk analytics (synthetic demonstration data)](docs/screenshots/demo-risk.jpg)
*Risk analytics, synthetic demonstration data.*

- **Read-only.** The API only reads stored, hash-verified artifacts; it never computes new research results, and the dashboard computes none either.
- **Periods.** Every endpoint takes `period=development` (the default) or `period=holdout`. As-of queries never return a forecast made after the requested date.
- **Details:** [docs/API.md](docs/API.md) and the OpenAPI documentation at `/docs`.

## 15. Testing

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```

- **Offline.** The tests use synthetic data and need no network or market data.
- **Browser tests.** `tests/browser/` drives every dashboard page in a real browser (Playwright with a local Chrome). They are skipped when no browser is available.
- **CI.** A GitHub Actions workflow is included (`.github/workflows/ci.yml`). It has not yet run remotely, because the repository has no remote. All reported passes are local.

## 16. Repository structure

```
configs/            experiment A and B configurations (hashed)
src/volengine/
  data/             download, cleaning, validation, snapshot store
  features/         features, targets, feature-set store
  models/           rw, ewma, har, garch, xgboost, robustness variants
  validation/       walk-forward, metrics, DM / MZ tests, calibration
  backtest/         strategy, accounting engine, performance
  risk/             VaR methods and coverage tests
  reporting/        evaluation, backtest, VaR and holdout reports; SVG charts
  api/              FastAPI app, artifact discovery, dashboard
  holdout.py        holdout authorisation gate and log
  cli.py            the `volengine` command
  demo.py           synthetic demonstration (volengine demo)
scripts/            holdout verification, API smoke test, screenshots, public export
tests/              offline test suite (synthetic data), browser tests
docs/               specification, protocol, methods, API, demonstration, design
```

## 17. Limitations

1. **Noisy target.** Five squared returns are a noisy target, which caps achievable accuracy.
2. **Overlapping windows.** Overlapping windows leave about one independent observation per five sessions.
3. **Low holdout power.** About 100 independent windows and about 25 expected VaR breaches per asset give low power.
4. **Imprecise Sharpe ratios.** The Sharpe standard error over two years is about 0.75.
5. **The holdout is not prospective.**
   - It is historical data reserved inside one snapshot.
   - The milestone 1 data-quality report showed descriptive facts about it.
   - General knowledge of 2025–2026 markets cannot be excluded.
6. **Data source.**
   - Single source (Yahoo), not independently verified.
   - Adjusted history is revised by the provider.
   - The ETF universe was chosen with hindsight.
7. **Scope.** One strategy on one asset; simple cost and financing models; no market impact.
8. **Multiplicity.** There are many secondary comparisons, and only the primary result is confirmatory.

9. **Reproducibility.** Results are reproducible from the pinned snapshot, which is not distributed. A fresh download differs slightly, because the provider revises adjusted history; floating-point results can also differ slightly across platforms and library versions.

The full list is in [docs/SPECIFICATION.md](docs/SPECIFICATION.md) section 9.

## 18. Data sources and references

**Data:**

- **Yahoo Finance via `yfinance`:** ETF prices, dividends and splits.
- **Cboe:** VIX daily close.
- **FRED:** DTB3, the 3-month Treasury bill rate.

The terms of these providers restrict redistribution. No raw or derived market data (prices, returns, index values, forecasts or any per-date series) is distributed in this repository. To reproduce the research, download data yourself under each provider's terms. This edition quotes no research statistics: the providers' terms may also cover summary statistics computed from their data.

**Methods:**

- Corsi (2009), HAR-RV.
- Bollerslev (1986), GARCH.
- J.P. Morgan RiskMetrics (1996), EWMA.
- Patton (2011), QLIKE robustness.
- Diebold and Mariano (1995).
- Lazarus, Lewis, Stock and Watson (2018), EWC long-run variance.
- Holm (1979).
- Kupiec (1995) and Christoffersen (1998), VaR tests.
- Barone-Adesi, Giannopoulos and Vosper (1999), filtered historical simulation.
- Duan (1983), smearing.
- Moreira and Muir (2017), volatility-managed portfolios, and the subsequent debate on out-of-sample robustness.

## 19. Licensing and attribution

**Licence: MIT, for the original software only.** The project's own source code, tests, scripts, configuration and documentation are released under the MIT licence: see [LICENSE](LICENSE). The licence grants no right to any third-party market data or data derived from it (section 18). Bundled third-party assets (Apache ECharts, Inter, IBM Plex Mono) keep their own licences, whose full texts ship next to them: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**AI assistance.** The project was carried out by the repository owner with substantial AI assistance (Anthropic's Claude, via Claude Code). That covered:

- drafting the specification;
- implementing most of the code and tests;
- running the experiments;
- building the dashboard and the synthetic demonstration;
- writing the reports and this README.

The owner set the research direction, reviewed and approved each milestone, and made the decisions recorded in the specification's change log (kept in the private research record).

The project's technical audit is a self-audit. It has not been independently verified by a third party, and not every component has been independently re-derived by the owner.
