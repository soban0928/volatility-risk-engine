# Research API and dashboard: specification (milestone 8)

Written on 2026-12-12, before implementation. It implements frozen specification 10.3 (API) and the milestone 8 acceptance criteria. Deviations are marked **[decision]** and listed in `docs/CHANGELOG_SPEC.md`.

**What this is.** A local, read-only window onto the completed **development-period** research artifacts. It is **not** a live forecasting or trading service:
- every number it returns was computed earlier, by the research pipeline, and stored;
- no model is trained, no forecast regenerated, no market data downloaded and no experiment run during a request;
- holdout results are never served.

## 1. Architecture

```
configs/experiment_{a,b}.yaml
        │  (config hashes, snapshot id, artifacts_dir)
        ▼
api/artifacts.py   ArtifactSet: discovery + manifest checks + compatibility checks (start-up, once)
        │          lazy, hash-verified, cached parquet loading (per file, once)
        ▼
api/data.py        ResearchData: filtered, typed-agnostic DataFrame access (no HTTP knowledge)
        ▼
api/schemas.py     Pydantic response models (units in field descriptions)
api/app.py         FastAPI app factory: routes, request validation, error mapping
        ▼
api/dashboard.py + api/static/   read-only dashboard (HTML/CSS/vanilla JS) and SVG chart routes
reporting/svg.py   existing deterministic SVG line charts (reused, unchanged defaults)
```

**Layers.**

| Layer | Module | Responsibility | Must not |
|---|---|---|---|
| Artifact loading | `artifacts.py` | Find the artifact directories named by the two configs; read manifests; verify file hashes on first load; check compatibility | Accept a path from a request |
| Data access | `data.py` | Filter and join stored tables (asset, model, role, view, dates); as-of lookup | Know about HTTP |
| Request validation | `app.py`, using FastAPI and Pydantic | Enumerations, dates, ranges, limits | Touch files |
| Response construction | `schemas.py`, `app.py` | Typed models; `NaN`/`inf` → `null`; provenance | Compute research results |
| Presentation | `dashboard.py`, `static/` | Dashboard page and SVG charts built from the same data-access layer | Use data the API does not serve |

- **No fitting code.** The API package imports no model-fitting module (`volengine.models.*`, `validation.walkforward` fitting, `xgboost`, `arch`). A test enforces this (milestone 8 acceptance).
- **Prediction tables.** They are read with `pandas.read_parquet` directly. The `walkforward` loader is not imported.

## 2. Artifact discovery and compatibility

**Discovery.** The application is created from the two experiment configs: A, then B. Their config hashes fix every directory name, so nothing is globbed from user input.

| Artifact | Directory (under `paths.artifacts_dir`) | Required |
|---|---|---|
| Snapshot manifest | `snapshots/<data.snapshot_id>/manifest.json` | Yes |
| Feature targets | `features/<experiment>-<hash12>-dev/` (`targets.parquet`) | Yes |
| Predictions | `predictions/<experiment>-<hash12>-dev/<model>/` | Yes (every primary model) |
| Primary evaluation | `evaluation/dev-ten-A<hash8>-B<hash8>-ewc/` | Optional |
| Robustness evaluations | `robustness/evaluation-*-A<hash8>-B<hash8>-ewc/` | Optional |
| Backtest | `backtest/dev-A<hash8>-B<hash8>-<pred hash10>/`, exactly one match | Optional |
| VaR | `var/dev-A<hash8>-B<hash8>-<pred hash10>/`, exactly one match | Optional |

**Checks at start-up.** Failure of any check aborts start-up with a clear message, except where noted.
1. **Holdout.** Every manifest read must have `includes_holdout == false`; any other value aborts start-up. In milestone 8 this holds unconditionally (no `HOLDOUT_LOG.md` exists, and serving holdout results would need an approved milestone 9 change). As a second guard, rows dated on or after the holdout start are refused when a table is first indexed.
2. **Predictions.** Each prediction manifest's `config_hash` equals its config's hash and its `snapshot_id` equals the config's pinned snapshot. Both experiments use the same snapshot. Each model's stored `role` must be identical in A and B.
3. **Backtest and VaR.** Their manifests' `config_hash` and `snapshot_id` must match the configs. Every prediction `content_sha256` they recorded must equal the current prediction manifest's. They must have been built from **these** forecasts.
4. **Evaluations.** Each file named in the manifest is verified by SHA-256 on first load.
5. **Optional artifacts.** If one is missing, its endpoints return **503** with the expected artifact id (no path). If one is present but incompatible, start-up fails: incompatible artifacts are never mixed silently.

**Loading.**
- A parquet file is read on first use. Its SHA-256 is checked against the manifest, and a mismatch is an error (**503**). The table is then kept in memory.
- Large tables (`var/forecasts`, `backtest/sessions`, predictions) are indexed once by their selection keys, so later requests slice without re-reading.

## 3. Endpoints

All endpoints are `GET` and return JSON, except the dashboard and charts.

| Endpoint | Returns |
|---|---|
| `/health` | Status, snapshot id and date, config hashes, which artifact groups are available |
| `/experiments` | A and B: window start, development end, holdout start (**not served**), config hash, snapshot id |
| `/assets` | Per experiment and asset: data coverage, first and last forecast origin, evaluated VaR sessions |
| `/models` | Model registry: id, role, experiments in which it is stored |
| `/forecasts/{asset}` | Stored forecasts with realised targets; filters `experiment`, `model`, `role`, `start`, `end`, `limit`, `offset` |
| `/forecasts/{asset}/as_of` | The most recent eligible stored forecast at or before `date`, per model (section 4) |
| `/models/metrics` | Forecast evaluation: metrics, Diebold–Mariano tests and Mincer–Zarnowitz (exploratory); filters `view`, `role`, `asset` |
| `/backtest/summary` | Strategy and benchmark statistics and S6 bootstrap intervals; filter `view` |
| `/backtest/returns` | Daily strategy series: held weight, returns, NAV, drawdown, turnover, cost, financing; filters `view`, `series`, `start`, `end`, `limit`, `offset` |
| `/risk/var/{asset}` | VaR series and breaches; filters `view`, `model`, `method`, `start`, `end`, `limit`, `offset` |
| `/risk/var/cuts` | Crisis and non-crisis coverage cuts (stored `cuts` table); filters `asset`, `view`, `method` |
| `/risk/var/coverage` | Kupiec, Christoffersen and conditional coverage, pinball loss; filters `view`, `asset`, `method` |
| `/findings` | Fixed narrative findings for `period=development`, served only if the loaded evaluation, backtest and VaR artifacts are the ones the text was checked against; otherwise `status: stale` and no text |
| `/provenance` | The artifact set: ids, commits, config hashes, snapshot, content hashes, environment versions |
| `/dashboard` | Read-only dashboard (HTML) |
| `/charts/{name}.svg` | SVG charts used by the dashboard (section 9) |
| `/docs`, `/openapi.json` | Swagger UI and the OpenAPI schema (FastAPI built-in) |

**[decision] `as_of` replaces `latest`.** Frozen 10.3 lists `GET /forecasts/{asset}/latest`. Following the milestone 8 instruction, it is implemented as `/forecasts/{asset}/as_of` with a required `date`, and there is no `/latest` route. "Latest" would imply a current forecast. The added endpoints (`/experiments`, `/models`, `/provenance`, `/risk/var/cuts`, `/dashboard`, `/charts`) extend 10.3 without changing it.

**Query parameters.**

| Parameter | Values | Default | Error |
|---|---|---|---|
| `experiment` | `A`, `B` | `A` | 422 |
| `view` | `A`, `B_on_A`, `B` | `A` | 422 |
| `role` | `primary`, `secondary`, `robustness` | `primary` | 422 |
| `model` | A stored model id (repeatable) | Every model of `role` | Unknown: **404**. Role mismatch: 422 (`model X has role secondary; pass role=secondary`) |
| `asset` (path or query) | One of the twelve tickers | | Unknown: **404**. Never used to build a path |
| `method` | `fhs`, `normal`, `hs` | `fhs` | 422 |
| `series` | `rw`, `ewma`, `har`, `garch`, `xgb_full`, `buy_hold`, `const_<model>` (repeatable) | Five strategies plus `buy_hold` | Unknown: 404 |
| `start`, `end`, `date` | ISO `YYYY-MM-DD` | Open range | Malformed: 422. `start > end`: 422 |
| `limit` | 1 … 50,000 | 10,000 | 422 |
| `offset` | ≥ 0 | 0 | 422 |

**Roles.**
- **Primary is the default** everywhere. Secondary and robustness models are returned **only** when `role` asks for them.
- Each response carries the role of every model row.
- Strategy and VaR endpoints use primary models only, as frozen: R0 and 7.4. `garch_5d` (VaR) is exposed only with `role=robustness` on the VaR endpoints, labelled a diagnostic.

**Robustness metrics.** `/models/metrics?role=robustness` returns robustness-model rows from each current (EWC) robustness evaluation artifact. Each row carries its `evaluation` id, because each artifact has its own common-origin set. They are **never merged** with primary rows.

## 4. Historical as-of semantics

- **Availability.** A forecast stored for origin `t` became available after 16:15 ET on session `t` (F2: the VIX close is the last input).
- **The request.** `GET /forecasts/{asset}/as_of?date=D` means "what had the research pipeline produced by the end of day `D` (New York time)?". For each requested model it returns the stored forecast with the **largest origin `t ≤ D`**.
- **Never a later forecast.** No forecast with `t > D` is ever returned. If `D` is a weekend or holiday, the previous session's forecast is returned.
- **Response fields** (per model):
  - `requested_date`;
  - `origin`;
  - `sessions_since_origin`: SPY sessions after `t` up to `D`;
  - `available_after`: `"<t> 16:15 America/New_York"`;
  - `horizon_sessions = 5` and `target_window`: the sessions `t+1 … t+5`, with the last date taken from the target table when known;
  - `variance_annualised`, `volatility_annualised`;
  - role and provenance.

  It does **not** include the realised outcome, which was unknown at `D`.
- **Before the first stored origin.** **404** (`no stored forecast at or before D`).
- **[decision] After the development period.** If `D` is later than the last stored development origin of that experiment (2024-11-13), the request is refused with **422**. Holdout-period forecasts are not served, and returning the last development forecast for a later date would misrepresent what was known then.

## 5. Units and numerical conventions

| Quantity | Field | Unit |
|---|---|---|
| Forecast variance | `variance_annualised` (`V`) | Annualised variance of daily log returns over the next five sessions, decimal (0.04 = 20% volatility) |
| Forecast volatility | `volatility_annualised` | `sqrt(V)`, decimal annualised |
| Realised target | `realised_variance_annualised`, `realised_volatility_annualised` | `RVar = (252/5) Σ r²` over `t+1…t+5`, and `sqrt` |
| VaR variance | `sigma2_daily` | Daily variance of the log return, decimal |
| Returns | `asset_return`, `net_return`, `gross_return` | Simple returns, decimal per session |
| VaR | `var` | Positive fraction of asset value; breach if `asset_return < −var` |
| Exposure | `weight` (`h`) | Fraction of NAV held in SPY (above 1 = levered) |
| NAV | `nav`, `gross_nav` | Start 1.0 |
| Drawdown | `drawdown` | `1 − NAV / running max` (including the start), decimal ≥ 0 |
| Turnover | `turnover` | `|h_{s+1} − d_s|`, fraction of NAV |
| Cost | `cost` | Fraction of the previous NAV, per session |
| Financing | `cash_interest`, `borrow_interest`, `spread` | Fraction of the previous NAV, per session |
| Annualised statistics | `cagr`, `volatility_ann`, … | Decimal, 252 sessions a year |

- **Dates.** ISO `YYYY-MM-DD` session dates (the close of that session). Timestamps such as `created_utc` are ISO 8601 UTC.
- **Undefined values.** `NaN` and `±inf` become JSON `null`, never zero. Statistical tests always include their `status` (for example `no_breaches`, `insufficient_transitions`, a DM `status`), so a `null` p-value can be interpreted. Statistics are never recomputed or patched by the API.

**Provenance in responses.** Every data response contains:
- an `experiment` or `view`;
- the `artifact` id (directory name, never a path);
- the `snapshot_id` and `config_hash` (or the pair for views spanning both);
- `development_only: true`.

`/provenance` adds commits, content hashes and environment versions. Local paths, environment variables and hostnames are never returned.

## 6. Pagination and size

- **List endpoints.** They return `total`, `returned`, `offset`, `limit`, `next_offset` (null at the end) and `items`.
- **Default limit.** 10,000 rows: one asset, model and experiment B covers about 4,200 rows, so a single series fits in one page.
- **Empty result.** A valid filter that matches no rows returns **200** with `total = 0` and an empty `items`, not 404.

## 7. Error handling

| Case | Status | Body |
|---|---|---|
| Unknown asset, model or series | 404 | `{"detail": "...", "allowed": [...]}` |
| Invalid enumeration, date, range, limit, role mismatch, or as-of beyond development | 422 | FastAPI validation detail, or `{"detail": ...}` |
| Optional artifact missing, or a file hash mismatch at load | 503 | `{"detail": "...", "artifact": "<id>"}` |
| Any other error | 500 | Generic message. Internal paths are not echoed |

**Path safety.** Requests never supply file names. Path parameters are matched against fixed sets before any data access. Static dashboard files are served from an explicit allow-list, so `../` cannot reach other files (tested).

## 8. Dependencies

**[approved 2026-12-12]**
- Runtime: `fastapi>=0.115`, `uvicorn>=0.30`.
- Development only: `httpx>=0.27`, for FastAPI's `TestClient`; `playwright==1.66.0` for the browser tests (section 15).

The lockfile only added packages; no existing locked version changed. There is no database, authentication, background worker, cloud service or JavaScript build step. The dashboard is plain HTML, CSS and vanilla JavaScript with server-rendered SVG charts, using the existing `reporting/svg.py`.

## 9. Dashboard

`GET /dashboard` is one page, labelled throughout **"Development period (no holdout)"**. Its sections:
1. **Findings.** The research narrative (section 10), with the headline tables loaded from the API.
2. **Forecasts.** Actual against predicted volatility for the selected experiment, asset and model, and the QLIKE table.
3. **Backtest.** NAV, drawdown, rolling 66-session volatility against the 10% target, and held weight and turnover, for the selected view. Strategy, constant-exposure and buy-and-hold statistics; bootstrap intervals.
4. **VaR.** Returns, `−VaR` and breaches for the selected view, asset, model and method; the coverage table; crisis and non-crisis cuts.
5. **Roles.** Primary against secondary and robustness, with the robustness metrics in a separate table.
6. **Limitations and provenance.**

**Charts.** They are SVG from `/charts/{name}.svg`, rendered from the same data-access functions as the JSON endpoints, so the chart and the API agree (tested):

| Chart | Parameters |
|---|---|
| `forecast` | `experiment`, `asset`, `model`, `role` |
| `nav`, `drawdown`, `rolling_vol` | `view` |
| `exposure` | `view`, `model` |
| `var` | `view`, `asset`, `model`, `method` |

**Stored reports.** The reports in `docs/` and in the artifacts are unchanged and linked as the reference record.

## 10. Research narrative (dashboard text)

The statements must match the stored results and avoid causal or predictive claims:
1. **GARCH is strong on the shorter history.** In experiment A (ten-year window), GARCH has the best aggregate QLIKE.
2. **XGBoost benefits from a longer history.** In experiment B, `xgb_full` has the best aggregate QLIKE.
3. **Accuracy does not consistently translate into economic results.** Better QLIKE did not consistently give a better Sharpe ratio or target tracking.
4. **Volatility targeting reduced historical risk.** Volatility was near 10% and drawdowns roughly halved, but **no Sharpe improvement over buy-and-hold is statistically significant**.
5. **The constant-exposure comparison shows the trade-off.** Strategies had lower volatility and drawdowns but lower CAGR than their own constant exposure.
6. **XGBoost spikes can cause underexposure in recoveries.** The 2020 recovery example is shown, with its ex-post caveat.
7. **Breach frequency is not independence.** For example, `xgb_full` in A has about 5% breaches but significant clustering.
8. **Empirical quantiles improve coverage.** FHS gives better coverage than the normal quantile in the reported comparison (notably `rw`).

**Provisional.** All conclusions are provisional development-period findings, pending the holdout evaluation (milestone 9). Nothing here is a statement about future performance.

## 11. Performance and memory

Expected costs:
- start-up reads only manifests, so it is fast;
- the first request touching a table pays its read and hash, and later requests are in-memory slices;
- the largest table is VaR `forecasts`: 812k rows, about 100 MB in memory.

Start-up time, resident memory, first and repeated latency for representative endpoints, and response sizes are measured on the real artifacts and reported in the handoff. More optimisation is added only if a measured bottleneck needs it.

## 12. Local execution

```bash
uv sync --all-extras
uv run volengine serve --config configs/experiment_a.yaml --config configs/experiment_b.yaml
# dashboard:  http://127.0.0.1:8000/dashboard
# Swagger UI: http://127.0.0.1:8000/docs
```

- **Host.** `serve` binds to `127.0.0.1` by default and accepts `--host` and `--port`.
- **Requirements.** The API and dashboard need only the local artifacts named by the two configs, and no network. **[note]** FastAPI's built-in Swagger page (`/docs`) loads its JavaScript and CSS from a public CDN in the browser; offline, `/docs` is blank but `/openapi.json` and everything else work.

## 13. Milestone 8 close-out notes (2026-12-12)

- **Sources.** Every JSON value and chart is read from the artifacts named in section 2. The only values computed in the API are presentation transforms of stored series: `sqrt(V)`, drawdown from stored NAV, and the 66-session rolling volatility of stored net returns, using the formulas in `backtest.performance`. The dashboard computes nothing; it only formats and highlights the minimum of a served column.
- **Narrative findings** (`api/findings.py`, `GET /findings`). Each block of fixed text names the evaluation, backtest and VaR artifact ids it was checked against, and the date it was checked. If any loaded artifact differs, the API returns `status: "stale"` with the mismatch and no text, and the dashboard shows the notice instead. Tested in both directions.
- **Offline Swagger.** `/docs` uses FastAPI's default Swagger UI, which the browser loads from a public CDN. Offline, `/docs` renders blank; `/openapi.json`, every endpoint and the dashboard work without network access. No change was made, to avoid vendoring third-party assets.
- **Warning suppression.** Starlette 1.x emits a `StarletteDeprecationWarning` when its test client is imported with `httpx` rather than `httpx2`.
  - **Where it is silenced:** only at the import of `fastapi.testclient` in `tests/test_api.py` and `scripts/smoke_api.py`, inside `warnings.catch_warnings()`, with a message filter matching `install \`httpx2\` instead`.
  - **Why it hides nothing else:** the filter is removed as soon as the import finishes, and pytest's configured warning handling is unchanged everywhere else. `test_httpx2_filter_hides_only_that_warning` shows that unrelated warnings, including other deprecations and other mentions of httpx2, still surface, and that the filter is not left active.
- **Real-artifact smoke test.** Run `uv run python scripts/smoke_api.py`, optionally with `--config A --config B`. It checks the expected status of 22 requests and compares the as-of answer and the served forecast values with the stored parquet. It also requires the development findings to be `current`. It needs the local artifacts, so it is not in the offline suite.

## 14. Evaluation periods (milestone 9)

- **Selection.** Every endpoint takes `period=development` (the default, unchanged from milestone 8) or `period=holdout`. The dashboard has a matching selector, and `/dashboard?period=holdout` opens the holdout view directly.
- **Discovery.** `discover(cfg_a, cfg_b, period)` loads one period's artifacts. Each manifest's `includes_holdout` flag must match the requested period.
  - Development: `*-dev` feature sets and prediction stores; `evaluation/dev-…`, `backtest/dev-…`, `var/dev-…`; robustness evaluations without `holdout`.
  - Holdout: `*-holdout` stores; `evaluation/holdout-…`, `backtest/holdout-…`, `var/holdout-…`, `robustness/evaluation-holdout-…`.
  - A development set never loads a holdout artifact, and the reverse is also true.
- **Start-up.** `create_app_from_configs` (and `volengine serve`) requires the development artifacts. It adds the holdout period when the holdout feature sets exist. If they exist but fail verification, start-up fails rather than hiding them. Without them, `period=holdout` returns 404.
- **Period windows.**
  - The full-calendar holdout stores also contain the development origins: the walk-forward is continuous, and those rows are identical to the development artifacts (`docs/HOLDOUT_LOG.md`). With `period=holdout`, forecasts, targets, strategy sessions and VaR rows are restricted to origins on or after H, so the development results are served only by `period=development`.
  - Development artifacts are still refused if they contain any row on or after H.
- **As-of.**
  - Development: dates after the last development session return 422, which points to `period=holdout`.
  - Holdout: dates before H return 422, which points to `period=development`.
  - Both: the answer is the latest stored origin at or before the date, within the period, and never a later forecast.
- **Holdout-only differences.**
  - The holdout backtest has no crisis-window table (`windows` is empty) and no sensitivity grid (7.6 is development only).
  - The holdout VaR `origins` table reports holdout eligibility (`first_holdout_eval_origin`, `holdout_evaluated`).
  - The A-only robustness evaluation of the 5.4 target candidates is not served, as in development.
- **Findings.** `GET /findings?period=holdout` serves the holdout text, which is tied to the holdout evaluation, backtest and VaR artifact ids. The text is withheld if any of those differ.
- **Provenance.** Every response's `provenance` carries `period`, `development_only` and a period note.
- **Layout fixes.**
  - Grid columns use `minmax(min(560px, 100%), 1fr)`, and grid children and sections have `min-width: 0`.
  - Charts are block-level at 100% width; tables scroll inside their own container; the navigation scrolls horizontally instead of widening the page.
  - Checked at 1440×900 and 1024×768: the document width does not exceed the viewport.
- **Screenshots.** Full-page screenshots at 1440 px are in `docs/review/m9/`.

## 15. Redesigned dashboard (milestone 10, stage 1)

The quantitative engine, the artifacts and every JSON contract are unchanged. The additions are presentation routes, a transport setting and one corrected note.

**Routes.** All are excluded from the OpenAPI schema.

| Route | Serves |
|---|---|
| `GET /dashboard`, `GET /dashboard/{view}` | The redesigned single-page dashboard. `view` must be one of `overview`, `forecasting`, `comparison`, `backtesting`, `risk`, `robustness`, `methodology` or `provenance`; anything else returns 404. Every view returns the same page, and the view is chosen client-side from the URL |
| `GET /dashboard/assets/{path}` | Files under `static/app/`: CSS, JavaScript modules, and the vendored ECharts bundle and fonts with their licence files. The allowlist is built once from the packaged directory, so a request path is never joined to a filesystem path. `Cache-Control: no-cache` |
| `GET /dashboard/legacy`, `GET /dashboard/legacy/{app.js,style.css}` | The milestone 8/9 dashboard, unchanged apart from its asset paths. Still served; no longer linked from the redesigned dashboard |

**State in the URL.**
- Query parameters: `period`, `experiment`, `asset`, `models`, `start`, `end`. A parameter at its default is omitted.
- Back and forward restore the view and its selections. Chart zoom writes `start` and `end` with `replaceState`, so zooming does not fill the history.

**Data.**
- The frontend reads only the JSON endpoints in section 3, through one client (`js/api.js`).
- It formats values and converts units, and computes nothing else, with one exception: the Overview's VaR summary adds up the stored per-asset breach, expected and observation counts, and counts the stored Kupiec p-values below 0.05.

**Compression.**
- `GZipMiddleware` (minimum 1 KB) compresses responses whose client accepts gzip.
- Bodies are byte-identical after decompression (tested). This affects transport only.

**Backtest summary note: correction.**
- `notes[0]` of `/backtest/summary` was a fixed sentence: every paired Sharpe interval contains zero.
- That is true for development, but false for the holdout. In the holdout, the interval lies entirely below zero for `ewma` and `garch` in view A, and for `ewma`, `garch` and `har` in views B and B_on_A.
- The sentence is now generated from the stored `bootstrap` rows that the same response returns:
  - it names the series whose interval lies entirely below zero, or entirely above zero;
  - otherwise it keeps the original wording ("No Sharpe difference from buy-and-hold …").
- No number changed. The constant-exposure note now says that it describes the development period.

**Development-only dependency.** `playwright==1.66.0` (Apache-2.0) is used for `tests/browser/`. It drives a locally installed Chrome, and the package never imports it. The lockfile only added `playwright` and `greenlet`; no existing locked version changed.

**Third-party assets.** See `THIRD_PARTY_NOTICES.md`.

## 16. Milestone 10, stage 2: the remaining pages and demonstration mode

No quantitative code, artifact or existing field changed. Stage 2 adds read-only endpoints over tables that were already stored and verified, a few fields, and the synthetic demonstration (`docs/DEMO.md`).

**New endpoints.** Each takes `period`.

| Endpoint | Serves |
|---|---|
| `GET /provenance/integrity` | Re-hashes (SHA-256) every file listed in every loaded artifact manifest and runs the snapshot verifier. Returns `ok`, `files_checked`, `mismatches`, `snapshot_problems` and one row per artifact with any mismatched file names. Cached per period; read-only. An unreadable snapshot manifest is reported as a problem, never as a server error |
| `GET /models/coverage` | The stored per-model forecast coverage (`{view}_coverage`) and target exclusions (`{view}_exclusions`) of the evaluation artifact; `view` |
| `GET /backtest/sensitivity` | The stored 7.6 strategy grid (`sensitivity.parquet`: target volatility × cap × cost × lag, with a `frozen` flag on the specified setting) and the publication-lagged financing run (`rf_lag_stats.parquet`); `view`. The grid exists for development only and is empty for the holdout |

**New fields.**
- `/health`:
  - `market_asset`, the strategy and headline asset, from `strategy.asset` in the config;
  - `demo`.
- `/provenance`:
  - `demo`;
  - `governance`, the release record of the real research run: tags, commits, holdout start, environment and lockfile hash, transcribed from `docs/HOLDOUT_RESULTS.md` and the M9 environment record. Like the findings, it is served only when the loaded snapshot and holdout artifacts are exactly the ones it describes, and never in demonstration mode.
- `/backtest/summary`: `strategy`, the frozen strategy settings copied from the backtest manifest.
- `/risk/var/coverage`: `conventions`, the level, the normal quantile, the residual window, the test definitions and the variance-scaling rule, copied from the VaR manifest.

**Notes.**
- **Development-only finding.** The development-period finding in `/backtest/summary` (strategies against their constant exposure, `docs/BACKTESTING.md` 12.2) is now returned only for the real development artifacts. Previously it was returned for every period.
- **Financing note.** The publication-lagged financing note names "the cash rate" rather than a specific series.

**Demonstration mode.**
- **Detection.** `demo` is true only when every raw series in the loaded snapshot was generated by `volengine.demo`. Development and holdout must agree, or start-up fails.
- **What changes in demonstration mode.**
  - `/findings` returns 404.
  - `/provenance.governance` is null.
  - The development finding note is omitted.
- **Validation is unchanged.** Every artifact is discovered, pinned and hash-verified exactly as in the research run.

**Dashboard.**
- **Pages.** All eight pages are implemented, and nothing is marked pending.
- **Frontend rules.**
  - The frontend still reads only the JSON endpoints.
  - It computes no research statistic.
  - VaR breach markers are the stored `breach` flags.
  - Backtest charts plot the stored session rows.
  - Every table shows stored rows.
- **Where the frontend derives values.**
  - Ranges in sentences (for example "realised volatility of 9.6%–11.9%") are the minimum and maximum of the stored rows shown.
  - The heat-map shading is a display scale.
- **New URL keys.**
  - `scale=log` (Forecasting);
  - `bench=const` (Backtesting);
  - `model` and `method` (Risk);
  - `dates=a`, experiment B scored on A's origins (the stored `B_on_A` view).
- **Zoom.** Mouse-wheel zoom on time-series charts needs Shift, so the wheel scrolls the page.

**Command.** `volengine demo [--root DIR] [--port N] [--host ADDR] [--build-only]` builds the demonstration once and serves it; see `docs/DEMO.md`.
