# Milestone 10 design proposal: research workstation dashboard

**Status: for design approval. Nothing here is implemented in the application.**

This proposal covers presentation only. The models, evaluation periods, artifacts and numbers stay frozen, and the FastAPI backend and the research engine stay as they are.

It **revises** `docs/UI_REDESIGN_BRIEF.md` in two places, both explained below:
- **Frontend architecture:** no build toolchain (section 4). The brief proposed Vite with React or Svelte.
- **Charting:** one charting library (section 5). The brief proposed Lightweight Charts plus a second library.

## Contents

| # | Deliverable | Where |
|---|---|---|
| 1 | Screenshots of the current dashboard, 1440 px | `docs/review/m9/development_full.jpg`, `holdout_full.jpg` (1440 × 7200); `*_viewport.jpg` (1440 × 900) |
| 2 | Existing brief | `docs/UI_REDESIGN_BRIEF.md` (unchanged) |
| 3 | API and chart-data inventory | Section 3 |
| 4 | Frontend architecture | Section 4 |
| 5 | Charting library | Section 5 |
| 6 | Navigation and page layouts | Section 6 |
| 7 | Two design concepts | Section 7; `docs/design/m10/concept_*.html` and `.jpg` |
| 8 | Design system | Section 8; `docs/design/m10/tokens.css` |
| 9 | Release hygiene | `docs/review/m10/RELEASE_HYGIENE.md` |
| 10 | Implementation plan | Section 9 |

The current screenshots were taken after the last frontend change (`3528d1d`), so they show the dashboard as it is now.

## 1. Diagnosis of the current dashboard

- **One long page (about 7,200 px).** The findings, five tables, seven static charts and the controls compete on a single scroll.
- **Generic light theme.** Every table uses the same weight. Nothing marks the primary result as more important than a robustness table.
- **Static charts.** The SVG charts have no crosshair, dates, zoom or toggles. The model colours are matplotlib-like defaults and are not consistent across charts.
- **Tables.** They cannot be sorted. Units appear only in headers, and the number formats are mixed (five decimals in one column beside four in the next).

**What is sound and stays:**
- the API contract;
- provenance on every response;
- the period switch, and the period text tied to each artifact;
- the separation of primary and robustness models;
- `smoke_api.py`, which checks every displayed number.

## 2. Principles

1. **Every number is a stored artifact value.** Synthetic data appears only in demo mode, under a permanent banner. Nothing is "live", and there are no tickers, clocks or pulsing dots.
2. **The result leads the page.** Each view opens with its conclusion in one sentence, including null results. "Not supported at 5%" is shown as plainly as a positive result would be.
3. **The period is always visible.** The holdout is outlined in amber in the context bar on every view. Development and holdout values are never mixed in one table without labelled columns.
4. **Density without noise.** 13 px base text, tabular numerals, 1 px borders and 4 px corners. No gradients, glass effects, icon sets or animation beyond hover and focus states.
5. **Colour follows the model, everywhere.** It never follows rank or role. Text is never coloured by series.

## 3. API and chart-data inventory

There are 14 read-only JSON endpoints. All of them take `period`, and most take `experiment` or `view`, `asset`, `model` and `role`. Sizes were measured on the real artifacts with `limit` at its default of 10,000.

| Endpoint | Used by view | Rows (total) | Payload |
|---|---|---|---|
| `/health`, `/experiments`, `/assets`, `/models` | Shell, filters | 2 to 24 | under 7 KB |
| `/findings` | Overview | 8 items | 1.4 KB |
| `/provenance` | Provenance | 45 artifacts | 30 KB |
| `/forecasts/{asset}` | Forecasting | SPY, one model: 1,188 (A dev), 4,176 (B dev), 501 (holdout). All five B models: 20,880 | 0.35 MB, 1.2 MB, 0.15 MB per model |
| `/forecasts/{asset}/as_of` | Forecasting inspector | 5 | 2 KB |
| `/models/metrics` | Comparison, Robustness, Overview | 65 metric rows, plus DM and MZ | 106 KB |
| `/backtest/summary` | Backtesting, Overview | 11 stats rows, plus intervals | 27 KB |
| `/backtest/returns` | Backtesting | View A 7,104; view B 25,032 (paged at 10,000); holdout B 2,982 | 3.2 MB for view A |
| `/risk/var/{asset}` | VaR | SPY A 4,665 (all models); 933 per model | 0.26 MB per model |
| `/risk/var/coverage`, `/risk/var/cuts` | VaR | 60 and 90 | 44 KB and 34 KB |
| `/openapi.json` | Typed client (optional) | — | 31 KB |

- **Response times.** Every response took under 80 ms on the local server.
- **Gaps for the frontend.** No new endpoint is needed. Two optional, additive server changes would help:
  - **gzip compression** (FastAPI's `GZipMiddleware`). It shrinks JSON several times over, and the larger backtest pages are 3 to 5 MB uncompressed.
  - **Removing the stale wording** "holdout start (not served)" from the `/experiments` description.

  Neither change alters a number or the contract.

## 4. Frontend architecture

| | 1. FastAPI plus redesigned vanilla JS and CSS (**recommended**) | 2. Framework (React or Svelte with Vite and TypeScript) |
|---|---|---|
| Toolchain | None. Native ES modules served by FastAPI, as today | Node, npm, Vite, a lockfile and a build step. Built assets are either committed or built in CI |
| Size of the problem | 8 views, about 12 shared components, state that fits in a URL query string, no forms, read-only | Fits the problem but is not required by it |
| Maintainability | Good, if the code is organised as `/static/js/{api,state,components,views}/*.js` with one render function per component. Type checking via JSDoc and `// @ts-check` is possible without a build. | Better component ergonomics and typed API clients |
| Testing | Existing Python API tests, plus a browser check per view (section 9) | Adds a JS test runner as well |
| Audit and reproducibility | Everything served is in the repository, readable and offline | Built output differs from source, which adds supply-chain surface |
| Risk | It may become unwieldy past about 3,000 lines of JS | Toolchain upkeep, for a single-maintainer project |

- **Recommendation: option 1.** The application is a read-only viewer over a small, stable API.
  - A framework's real benefits are reactive state, component reuse and typing. A URL-state store and a dozen render functions give most of that.
  - It avoids a second toolchain in a Python project.
- **Revisit option 2 only if** the JS exceeds about 3,000 lines or interactive editing is ever added.
- **Not chosen for the CV.** A framework is not selected to lengthen a list of technologies.

**State model.**
- One store holds `period`, `experiment` or `view`, `asset`, `models`, `range` and `loss`. It is serialised to the query string, for example `/dashboard/comparison?period=holdout&experiment=A&asset=SPY`.
- The URL is therefore persistent, shareable and works with the back button.
- `localStorage` remembers only the last selection made with no URL parameters. It is never the source of truth.
- Routing uses the History API, with one FastAPI catch-all that returns `index.html` for `/dashboard/*`.

## 5. Charting library

All of these would be vendored into `static/vendor/` and served locally, which also works offline. **The CDN Swagger UI assets should be vendored too, or documented as the only online dependency.**

Versions, licences and sizes are from the npm registry on 2026-12-12. Sizes are the standalone minified bundle, raw and gzip.

| | **Apache ECharts 6.1.0** | Plotly.js 4.3.1 | TradingView Lightweight Charts 5.4.0 | uPlot 1.6.32 |
|---|---|---|---|---|
| Licence | Apache-2.0 (NOTICE file) | MIT | Apache-2.0. The README requires a visible TradingView attribution notice and a link on the page | MIT |
| Size, raw / gzip | 1,095 KB / 359 KB | full 4,708 / 1,446 KB; basic 1,165 / 390 KB | 195 / 61 KB | 49 / 21 KB |
| Time series: crosshair, tooltips, zoom and pan, range slider | Yes (`axisPointer`, `dataZoom` inside and slider) | Yes | Yes, the best financial feel | Crosshair and zoom yes; tooltips by plugin |
| Statistical charts: bars, dot and interval plots, heatmaps, box plots | Yes, all | Yes, all | **No**: time-series types only | Limited |
| Linked charts (shared crosshair and zoom) | `echarts.connect` | Possible, manual | Manual | Sync plugin |
| Legend toggles | Built in | Built in | Manual | Built in |
| Accessibility | `aria` module: generated text description and decal patterns. Keyboard support is limited, as in every canvas library | Basic; SVG output | Minimal | Minimal |
| Up to 25,000 points | Comfortable (canvas, `sampling: 'lttb'`, `large`) | Acceptable with WebGL types | Excellent | Excellent |
| Theming to a custom dark identity | Full theme object | Full, but its defaults are recognisable | Good | CSS plus options |
| Integration | One `<script>` tag and a small wrapper per chart type | One `<script>` tag | Simple for time series; a second library is still needed for the rest | More hand-work |

**Recommendation: Apache ECharts, as the only charting library.**
- It covers every chart the eight views need with one API, one theme and one tooltip style. The interval plots, dumbbells and per-asset heatmaps in the comparison views would otherwise need a second library next to Lightweight Charts.
- It is Apache-2.0 and needs no attribution on the page.
- It has the best built-in accessibility hooks of the four. Each chart is also paired with a "Table" toggle that shows the same rows, which is the primary accessible route.
- **Its weight (359 KB gzip) is acceptable** for a local, offline-capable application: it loads once and is cached. A tree-shaken custom build would need a bundler, which the architecture avoids.

**Not chosen:**
- **Plotly.js:** too heavy, with a familiar default look.
- **Lightweight Charts:** excellent but too narrow, and it needs attribution.
- **uPlot:** too low-level for the statistical views.

## 6. Navigation and page layouts

**Shell, shared by all eight views:**
- **Left rail (216 px).** "Results": Overview, Forecasting, Model comparison, Backtesting, VaR and risk, Robustness. "Reference": Methodology, Data and provenance. The footer shows the snapshot id, governing tag and "read-only".
- **Context bar** (sticky):
  - view title;
  - period switch (Development / Holdout);
  - experiment or view;
  - asset;
  - model chips with colour key, which act as toggles;
  - holdout badge.

  Controls that do not apply to a view are hidden, not disabled.
- **Content area.** A 12-column grid with 16 px gaps. Panels have a header (title, subtitle with units, artifact id on the right), then a body, then an optional note.

| View | Layout | Shared components | Distinct parts |
|---|---|---|---|
| 1. Research overview | Verdict strip; then a 7/5 grid | Panel, DataTable, IntervalGlyph, StatusLabel | Primary hypothesis strip; findings list tied to artifact ids |
| 2. Volatility forecasting | Full-width chart (realised against forecasts, range slider); right inspector (as-of lookup) | TimeSeriesChart, DataTable | As-of inspector: click a date, see each model's eligible forecast and target |
| 3. Model comparison | Claim line; DM table with dot plot; per-asset QLIKE heatmap (12 × 5); development-against-holdout dumbbell | DataTable, DotPlot, Heatmap | Loss switch (QLIKE or MSE); Holm family label on every test |
| 4. Economic backtesting | Three **linked** charts on one time axis (NAV, drawdown, held weight), shared crosshair and zoom; stats table with ΔSharpe intervals | TimeSeriesChart (connected), IntervalGlyph | Constant-exposure toggle; crisis-window table |
| 5. VaR and risk | Return series with the VaR line and breach markers; coverage heatmap (asset × model; Kupiec, Christoffersen); crisis cuts | TimeSeriesChart, Heatmap, StatusLabel | Method switch (FHS, normal, HS); "expected about 25 breaches" note |
| 6. Robustness | Variant against its reference, one table per evaluation artifact, never merged with primary rows | DataTable | Artifact id per table; label: "own common-origin set" |
| 7. Methodology | Reading layout (72-character measure) with a sticky contents list | Panel | Prose from the specification documents; links to the holdout protocol and log |
| 8. Data and provenance | Artifact table (id, commit, config hash, period, dirty flag with explanation); snapshot; environment; data-terms note | DataTable | Copy-hash buttons; corrective-tag explanation |

**States, for every panel:**
- **loading:** a skeleton of the final layout;
- **empty:** for example "no holdout VaR for `garch_5d`";
- **error:** the API's 404 or 422 message, plus a retry.

Each is a component, never inline text.

**Responsive behaviour.**
- Designed for 1280 to 1920 px.
- Below 1,100 px the grid becomes one column. At 1,024 px the rail narrows to short text labels; there are no icons.
- Mobile is out of scope.

## 7. Two design concepts

Both are static mockups in the proposed palette. Their numbers are copied from `docs/HOLDOUT_RESULTS.md`. Each forecast chart is **synthetic** and labelled as such. Screenshots are 1440 × 900. Fonts fall back to the system UI font, because Inter and IBM Plex are not yet vendored.

**Concept A: "Workstation"** (`concept_a_workstation.html` / `.jpg`, showing the research overview at the holdout)
- Left rail, plus a sticky context bar with model chips.
- A dense 12-column panel grid. The primary-hypothesis verdict strip sits across the top as labelled values in one bordered row, not KPI tiles.
- Small in-table encodings: relative QLIKE bars, ΔSharpe interval glyphs with the zero line.
- **Strengths:** high information density, fast cross-checking, suited to the data-heavy views (4 and 5).
- **Risks:** it can feel busy, and it needs discipline about what earns a panel.

**Concept B: "Research report"** (`concept_b_report.html` / `.jpg`, showing model comparison at the holdout)
- Top tabs and a filter strip, with a reading column of about 72 characters for the claim.
- A right-hand context column holding the period definition, artifact id, code commit, a "how to read this" note and related links.
- The DM table with a differential dot plot, and a development-against-holdout dumbbell per model.
- **Strengths:** explains as it shows, which suits portfolio visitors, and it is calm.
- **Risks:** lower density, and top tabs scale less well beyond eight views.

**Recommendation: A as the shell, with B's two patterns adopted inside it.**
- The left rail and context bar suit eight views and many filters.
- B's **claim line** and **context column** are used on the Overview, Comparison, Methodology and Provenance views. That is where a visitor needs the explanation more than the density.

## 8. Design system

**Tokens** (`docs/design/m10/tokens.css`):

| Group | Values |
|---|---|
| Surfaces | canvas `#0D1014`, panel `#15191F`, raised `#1A1F26`, border `#29313B`, strong border `#3A4450` |
| Text | primary `#DCE2EA` (13.5 : 1 on panel), muted `#84909F` (5.4 : 1) |
| Non-text graphics only | faint `#5E6875` (3.1 : 1): gridlines, disabled chips, separators. **Never used for text** in the build. The mockups still use it for axis ticks and footnotes; that will be corrected. |
| Accent (interaction only: focus ring, selected nav, links; **never a data series**) | `#5B9BD5` |
| Status (always paired with a text label and a ● or ✕ glyph) | ok `#3FB27F`, warning `#D9A441`, fail `#E26D6D` |
| Holdout marker | amber outline `#D9A441` |

**Model colours.** These were validated with the colour-vision checker against the panel colour `#15191F`, over all pairs. The worst colour-blind separation is ΔE 11.5 (target ≥ 8), and the worst normal-vision separation is ΔE 20.8 (floor 15).

| Model | Colour | Line |
|---|---|---|
| `xgb_full` | `#2F86E0` blue | solid |
| `garch` | `#E8742A` orange | solid |
| `har` | `#3CC3A0` aqua | solid |
| `ewma` | `#C9A2F7` lavender | solid |
| `rw` (baseline) | `#8A94A3` neutral | dashed |
| buy-and-hold (benchmark) | `#DCE2EA` text ink | dotted |
| Realised volatility | `#DCE2EA` | thin solid |

- **Lightness.** `har` and `ewma` sit slightly above the checker's lightness band, deliberately, for legibility on the dark surface.
- **Secondary and robustness models** use lighter or darker steps of their family colour, with a dashed pattern. They never get new hues.

**Typography.**
- Inter for interface text, IBM Plex Mono for ids and hashes. Both are under the SIL Open Font Licence 1.1, which allows bundling. Vendoring them needs a download, which needs approval at implementation time.
- Scale: 11, 12, 13 (base), 15, 18 and 20 px. Weights 400, 500 and 600 only.
- `font-variant-numeric: tabular-nums` on every number. Numbers are right-aligned, and so are their headers.

**Number formats.** One formatter module, so every view agrees.

| Quantity | Format |
|---|---|
| QLIKE | 4 decimals |
| p-values | 3 decimals, `< 0.001` floor; Holm p labelled as such |
| Sharpe | 3 decimals |
| Percentages (vol, CAGR, drawdown, breach rate) | 2 decimals with `%` |
| Counts | thousands separator (`35,712`) |
| Dates | ISO `YYYY-MM-DD` |

**Components** (about 12):
- Shell: Rail, ContextBar (SegmentedControl, Select, ModelChip).
- Content: Panel, DataTable (sortable, sticky header, units in headers, a CSV-copy action), TimeSeriesChart (an ECharts wrapper with theme, crosshair, tooltip, `dataZoom`, legend toggles and a table toggle), IntervalGlyph, DotPlot or Dumbbell, Heatmap.
- Labels and states: StatusLabel, PeriodBadge, ProvenanceLine, StateView (loading, empty, error).

**Chart conventions.**
- 1.5 to 2 px lines and recessive gridlines.
- One y-axis per chart. NAV and drawdown are separate linked charts, never a dual axis.
- Tooltips show the ISO date and the value with its unit for each visible series.
- A legend always appears with two or more series.
- Every chart has a title and units in its panel header.

**Accessibility.**
- All text is at least 4.5 : 1: primary is 13.5 : 1 and muted is 5.4 : 1 on the panel. The accent is 6.0 : 1.
- Visible focus rings, and keyboard access to all controls.
- Model identity is never shown by colour alone: there is always a legend or label, and dashes for baselines.
- Every chart has a table equivalent. `prefers-reduced-motion` is respected.

## 9. Implementation plan

Complexity: S is up to about a day, M is 2 to 3 days, L is 4 or more days of focused work.

| Step | Work | Size |
|---|---|---|
| 0 | **Approvals:** this proposal, ECharts, vendoring ECharts and the two fonts (downloads), optional gzip middleware | — |
| 1 | Shell: tokens, fonts, rail, context bar, URL-state store, router, catch-all route, StateView | M |
| 2 | Shared components: DataTable (sorting, formats), Panel, StatusLabel, PeriodBadge, formatter module | M |
| 3 | ECharts wrapper: theme, crosshair, tooltip, `dataZoom`, legend toggles, table toggle, `connect` | M |
| 4 | Views: Overview, Methodology, Provenance (mostly tables and prose) | M |
| 5 | Views: Model comparison and Robustness (DotPlot, Heatmap, Dumbbell) | M |
| 6 | Views: Forecasting (as-of inspector), Backtesting (linked charts), VaR (breach markers, coverage heatmap) | L |
| 7 | Remove the old page and the SVG chart route from the dashboard. The `/charts` API route stays for compatibility. | S |
| 8 | **Verification:** | M |
| | API tests unchanged and passing | |
| | `smoke_api.py` extended to compare every number each view renders against `/models/metrics`, `/backtest/summary` and `/risk/var/coverage` | |
| | Browser review of every view and period at 1280, 1440 and 1920 px | |
| | Interaction checks: crosshair, zoom, toggles, sorting, URL round-trip | |
| | Keyboard pass | |
| | A check that no research artifact or hash changed | |
| 9 | Demo mode (`volengine demo`, synthetic data, permanent banner). It is needed for public screenshots. | M |
| 10 | Stop for owner review | — |

**Test tooling.** Browser checks would use the built-in browser during review. An automated browser test suite (Playwright for Python) would be a new development dependency, so it is proposed as optional and needs approval.

**What does not change:**
- research code, configs and artifacts;
- API schemas, which stay additive only;
- the holdout log and tags;
- `findings.py` texts, unless the owner approves wording changes.
