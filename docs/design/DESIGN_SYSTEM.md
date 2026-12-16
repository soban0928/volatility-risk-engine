# volengine dashboard design system

This document describes the system as implemented in milestone 10, stage 1: the application shell, Overview and Forecasting. The source of truth is `src/volengine/api/static/app/css/tokens.css`. Components read tokens and never hard-code values. Charts read the same tokens through `js/models.js` and `js/charts/theme.js`.

## 1. Principles

- **Every number comes from the API.** The frontend formats values and converts units (decimal to percent) and nothing else.
  - **One documented exception:** the Overview's VaR summary adds up stored per-asset breach counts. It also counts assets whose stored Kupiec p-value is below 0.05.
- **The conclusion first, then the evidence.** Headline values get size and weight. Supporting tables are compact.
- **The period is always visible.** The holdout is marked amber in the header strip and in the period control.
- **Colour belongs to the model.** The same model has the same colour and line style on every page, in every chart, table and legend.
- **No decoration.** No gradients, glass effects, icon sets, animation (except a loading shimmer that respects reduced motion), marketing headings or live-market cues.

## 2. Colour

| Token | Value | Use | Contrast on panel `#15191F` |
|---|---|---|---|
| `--canvas` | `#0D1014` | Page background | — |
| `--sidebar` | `#0F1317` | Sidebar | — |
| `--panel` | `#15191F` | Framed panels | — |
| `--raised` | `#1A1F26` | Table headers, hover, tooltips | — |
| `--border` | `#29313B` | Panel borders, row rules | — |
| `--border-strong` | `#3A4450` | Hover borders, bars | — |
| `--text` | `#DCE2EA` | Primary text | 13.5 : 1 |
| `--text-muted` | `#8F9AA8` | Secondary text, labels, axis ticks, legends | 6.2 : 1 (5.8 : 1 on raised) |
| `--faint` | `#4A5462` | **Non-text only:** gridlines, dividers | — |
| `--accent` / `--accent-strong` | `#5B9BD5` / `#7FB3E3` | Selection, focus, links. **Never a data series** | 6.0 / 7.9 : 1 |
| `--period-holdout` | `#E0AD4F` | Holdout badge, strip and control | 8.6 : 1 |
| `--ok`, `--warn`, `--fail` | `#4CBF8A`, `#E0AD4F`, `#EC7A7A` | Status. Always with a text label | ≥ 6 : 1 |

The approved palette was a starting point, and one value was adjusted:
- Muted text moved from `#84909F` to `#8F9AA8`.
- **Why:** axis ticks and dense-table labels on the raised surface then stay above 4.5 : 1.

### Model colours

Validated with the colour-vision checker against `#15191F`, all pairs:
- the worst colour-blind separation is ΔE 11.5;
- the worst normal-vision separation is ΔE 20.8.

| Model | Token | Colour | Line |
|---|---|---|---|
| `xgb_full` | `--m-xgb_full` | `#2F86E0` | solid |
| `har` | `--m-har` | `#3CC3A0` | solid |
| `garch` | `--m-garch` | `#E8742A` | solid |
| `ewma` | `--m-ewma` | `#C9A2F7` | solid |
| `rw` (baseline) | `--m-rw` | `#9AA4B2` | dashed |
| buy-and-hold (benchmark) | `--m-buy_hold` | `#DCE2EA` | dotted |
| Realised volatility | `--m-realised` | `#DCE2EA` | thin solid |

**Display names.** Pages show XGBoost, HAR, GARCH, EWMA, Random Walk and Buy & Hold; the technical identifier (`xgb_full`, …) stays in the API, the methodology and every model cell's tooltip (`js/models.js`). Secondary and robustness variants take their base model's colour (for example `xgb_full_vixlag` → XGBoost blue). A strategy's constant-exposure benchmark (`const_X`) uses X's colour with a dotted line, labelled "Constant exposure · X".

Identity never relies on colour alone:
- every series appears with its name in a legend, chip or table cell;
- the baselines also differ by line pattern.

## 3. Typography

| Role | Size and weight | Font |
|---|---|---|
| Page heading | 23 / 650 | Inter |
| Section heading | 15 / 600 | Inter |
| Headline finding | 17 / 600 | Inter |
| Primary metric | 26 / 500, tabular | Inter |
| Interface text | 14 / 400 | Inter |
| Dense tables | 13, tabular | Inter |
| Labels, axis ticks, captions | 12 | Inter |
| Identifiers, hashes | 0.92 em | IBM Plex Mono |

- **Numerals.** Every number uses `font-variant-numeric: tabular-nums`. Numeric columns and their headers are right-aligned; a numeric header's sort arrow sits before the label, so the label's right edge lines up with the numbers.
- **Fonts.** Inter (variable, 100–900) and IBM Plex Mono (400 and 500) are vendored and served locally, with system fallbacks.

## 4. Space, shape and elevation

- **Space.** A 4 px grid (`--s1` to `--s8`, 4–40 px). Content padding is 24–32 px, and the gap between sections is 24 px.
- **Corners.** 6 px on panels, 4 px on controls, and fully rounded only on model chips.
- **Separation.** Spacing and a 1 px border; there are no shadows.
- **Not every block is a panel.** Conclusions and context panels are unframed or outlined, so the page does not read as a stack of identical cards.

## 5. Components

| Component | Module | Notes |
|---|---|---|
| Shell: sidebar, header, period strip | `js/shell.js` | The sidebar collapses on desktop and becomes an overlay below 1,100 px. Esc closes the overlay |
| Segmented control | `components/controls.js` | Native buttons with `aria-pressed`. The holdout option is styled amber |
| Select | `components/controls.js` | Native `<select>` with a `<label>` |
| Model chips | `views/forecasting.js` | Toggle buttons with a colour and line key. At least one model always stays visible |
| Data table | `components/table.js` | Sortable headers are buttons with `aria-sort`. Numeric columns are right-aligned. Missing values sort last |
| Metric strip | `components/panels.js` | Labelled values in one bordered row, not KPI cards |
| Conclusion | `components/panels.js` | Concept B claim, with an accent rule |
| Context panel | `components/panels.js` | Concept B explanation beside the evidence |
| Interval glyph | `components/glyphs.js` | Bootstrap interval with a zero line and point estimate; full ink when the interval excludes zero. It has an `aria-label` with the values |
| p-value glyph | `components/glyphs.js` | The stored p-value on a 0–1 track with the 5% cut, beside the number |
| Test decision | `components/glyphs.js` | "Rejects equal accuracy" or "Not rejected"; never "equivalent" |
| Identifier | `components/panels.js` | A long id shortened, with the full value as tooltip and a Copy button |
| Inline tag | CSS `.tag-inline` | "Executable" (green) or "Diagnostic" (amber), always with text |
| Heat table | `views/comparison.js`, `views/robustness.js` | One hue (accent blue), light to strong, from worse to better within the table; the frozen setting is outlined |
| Demo banner | `js/shell.js` | Striped amber band at the top of every page in demonstration mode; the tab title starts with "[Synthetic demo]" |
| States | `components/states.js` | Loading skeleton (`role=status`), empty, and error with Retry (`role=alert`) |

## 6. Charts (Apache ECharts 6.1.0)

- **Line styles.** Model lines are 1.6 px; realised volatility is 1.25 px. There is no smoothing, no sampling and no interpolation: `connectNulls: false`, so missing values are gaps.
- **x-axis.** A category axis of forecast origins (trading sessions), so there are no weekend gaps.
- **Tooltip.**
  - The origin date, its weekday and "close".
  - The realised window: the next session to the target end date.
  - Each visible model's forecast and its error in volatility points.
- **Crosshair.** Shown on both axes. It is linked across the main chart and the error panel.
- **Zoom.** Inside zoom (Shift + wheel, or drag) and a slider; a plain wheel scrolls the page. Both are synchronised with the URL (`start`, `end`) and with the date inputs. The y-axes rescale to the visible window (`weakFilter`, so a segment crossing the window edge is still drawn). The crosshair labels show percent and volatility points.
- **Sizing.** A `ResizeObserver` resizes the chart whenever its container changes: viewport, sidebar or grid.
- **Accessibility.** The ECharts `aria` description names the asset, period and range. A data table for the selected range is available under the chart.

## 7. Interaction states

| State | Treatment |
|---|---|
| Hover | Raised background, or a stronger border |
| Focus | A 2 px `--focus` outline, always visible with the keyboard |
| Selected | Accent tint, plus a 2 px accent bar: inset on the left for navigation, underneath for segmented controls |
| Disabled | The holdout option without artifacts. A native `disabled` attribute and a `title` explaining why |
| Not stored | An empty state that says why (for example "Development period only"), never a blank or a zero |

## 8. Page-specific charts (stage 2)

- **Backtesting.** One ECharts instance with four grids sharing a date axis, one zoom and a linked crosshair:
  - NAV;
  - drawdown, drawn below zero;
  - 66-session realised volatility, with the stored target as a dashed line;
  - held exposure.
  - Constant-exposure benchmarks are optional dotted lines.
- **Risk.**
  - Bars show the asset's daily return. The line is −VaR, so breaches sit below the line.
  - Hollow red rings mark exactly the rows whose stored `breach` flag is true.
- **Forecasting.** The axis has an optional log scale. Linear is the default, and every observation is kept on both scales.
