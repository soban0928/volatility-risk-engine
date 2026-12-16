// Robustness: the frozen robustness experiments, read from their own stored artifacts.
// Forecast variants are compared with their reference model on the same origins (each
// robustness evaluation stores both); strategy sensitivities come from the 7.6 grid and the
// lagged-financing run; VaR robustness from the five-day GARCH diagnostic. Nothing here is a
// new experiment, and no assumption is preferred after the fact.
import { h } from "../components/dom.js";
import { section, context } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { segmented, select } from "../components/controls.js";
import { empty, fill } from "../components/states.js";
import { pGlyph, decision } from "../components/glyphs.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, label, modelCell } from "../models.js";
import { viewKey } from "../state.js";

// Variant -> reference pairs (validation/metrics.py ROBUSTNESS_PAIRS), grouped by study.
const STUDIES = [
  { id: "encoding", title: "Asset encoding", pairs: [["xgb_full_enc", "xgb_full"]] },
  { id: "vix", title: "Lagged volatility index", pairs: [["xgb_full_vixlag", "xgb_full"]] },
  { id: "window", title: "Expanding against rolling estimation", pairs: [["xgb_full_rolling", "xgb_full"], ["har_rolling", "har"], ["garch_rolling", "garch"]] },
  { id: "garch", title: "GARCH persistence boundary", pairs: [["garch_tol", "garch"]] },
  { id: "loghar", title: "Log specification of HAR", pairs: [["har_log", "har"]] },
];
const METRICS = [
  { value: "sharpe", label: "Sharpe", f: (v) => fmt.ratio(v, 2), high: true },
  { value: "cagr", label: "CAGR", f: (v) => fmt.pct(v, 1), high: true },
  { value: "volatility_ann", label: "Volatility", f: (v) => fmt.pct(v, 1), high: false },
  { value: "max_drawdown", label: "Max drawdown", f: (v) => fmt.pct(v, 1), high: false },
];

const tag = (text, kind) => h("span", { class: `tag-inline ${kind}`, text });

export function create(root, { market, demo }) {
    const rateName = demo ? "short rate" : "T-bill rate";
  let last = null;
  let seq = 0;
  let grid = { series: "xgb_full", metric: "sharpe", cap: "1.5", lag: 1 };
  const capKey = (c) => (c === null || c === undefined ? "none" : String(c));
  const capLabel = (k) => (k === "none" ? "None" : `${k}×`);

  function render(s) {
    const my = ++seq;
    const isCurrent = () => my === seq;
    const view = viewKey(s);
    const rob = () => endpoints.metrics(s.period, view, null, undefined, "robustness");
    const sec = () => endpoints.metrics(s.period, view, null, undefined, "secondary");
    const sens = () => endpoints.sensitivity(s.period, view);
    const bt = () => endpoints.backtestSummary(s.period, view);

    const tiersEl = h("div", { class: "panel" });
    const poolEl = h("div", { class: "panel" });
    const variantsEl = h("div", { class: "panel" });
    const perAssetEl = h("div");
    const gridEl = h("div", { class: "panel" });
    const finEl = h("div", { class: "panel" });
    const varEl = h("div", { class: "panel" });

    root.replaceChildren(h("div", { class: "grid", "data-testid": "robustness" },
      h("div", { class: "span-12" }, h("p", { class: "muted lede", text: "The robustness experiments were fixed before results and are reported separately from the primary comparison. None replaces a primary model or a frozen strategy setting." })),
      section({ title: "Feature tiers", sub: "pooled XGBoost with nested feature sets · secondary family", span: 12, testid: "rb-tiers" }, tiersEl),
      section({ title: "Pooled and per-asset models", sub: "pooling decomposition · secondary family", span: 12, testid: "rb-pooling" }, poolEl),
      section({ title: "Forecast robustness variants", sub: "each against its reference model on the same origins · all assets", span: 12, testid: "rb-variants" }, variantsEl),
      h("div", { class: "span-12 side" },
        context("How to read the variants",
          h("p", {}, "Each robustness evaluation re-scores the reference models on the variant's own common origins, so the variant and its reference are compared on identical data."),
          h("p", {}, "These are descriptive comparisons. A lower QLIKE for a variant does not promote it: the primary models and settings were frozen before any result existed."),
          h("p", {}, tag("Executable", "ok"), " a strategy setting that could be traded as specified. ", tag("Diagnostic", "warn"), " a scenario that could not be traded (for example, acting on a forecast before it exists)."))),
      h("div", { class: "span-12" }, perAssetEl),
      section({ title: "Strategy sensitivity grid", sub: "target volatility × transaction cost · development period only · never used to choose parameters", span: 12, testid: "rb-grid" }, gridEl),
      section({ title: "Financing rate", sub: `${rateName} lagged for publication · all else unchanged`, span: 12, testid: "rb-financing" }, finEl),
      section({ title: "VaR: five-day GARCH diagnostic", sub: `${market} and all assets · FHS · GARCH's one-day variance against its five-day forecast scaled to one day`, span: 12, testid: "rb-var" }, varEl),
    ));

    fill(tiersEl, sec, (m) => {
      const agg = (x) => m.metrics.find((r) => r.model === x && r.ticker === "all");
      const tiers = ["xgb_close", "xgb_ohlc"].map(agg).filter(Boolean);
      const dm = m.dm.filter((r) => r.family === "ablation" && r.loss === "qlike" && r.method === "ewc" && r.scope === "pooled");
      if (!tiers.length) return empty("No secondary rows", "");
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model, { keyed: false }) },
        { key: "n", label: "Origins", numeric: true, format: fmt.count },
        { key: "qlike", label: "QLIKE", numeric: true, format: fmt.loss },
        { key: "qlike_rank", label: "Rank of 10", numeric: true },
      ], { rows: tiers, caption: "Feature tiers", testid: "table-rb-tiers" }),
      dataTable([
        { key: "model_a", label: "Pooled test", render: (r) => `${label(r.model_a)} vs ${label(r.model_b)}` },
        { key: "p_holm", label: "Holm p", numeric: true, render: (r) => pGlyph(r.p_holm) },
        { key: "d", label: "At 5%", sortable: false, render: (r) => decision(r.p_holm) },
      ], { rows: dm, caption: "Feature-tier tests", testid: "table-rb-tiers-dm" }),
      h("div", { class: "panel-foot", text: "Close-only features ⊂ OHLC ⊂ full market information. The full tier (XGBoost) is in the primary tables; its aggregate QLIKE is on the Model comparison page." })];
    }, { isCurrent });

    fill(poolEl, sec, (m) => {
      const dm = m.dm.filter((r) => r.family === "pooling" && r.loss === "qlike" && r.method === "ewc" && r.scope === "pooled");
      if (!dm.length) return empty("No pooling tests", "");
      return [dataTable([
        { key: "model_a", label: "Pooled test", render: (r) => h("span", { title: `${r.model_a} vs ${r.model_b}` }, `${label(r.model_a)} vs ${label(r.model_b)}`) },
        { key: "mean_diff", label: "Mean loss difference", numeric: true, format: (v) => fmt.num(v, 4), title: "L(first) − L(second); positive favours the second" },
        { key: "p_holm", label: "Holm p", numeric: true, render: (r) => pGlyph(r.p_holm) },
        { key: "d", label: "At 5%", sortable: false, render: (r) => decision(r.p_holm) },
      ], { rows: dm, caption: "Pooling decomposition", testid: "table-rb-pooling" }),
      h("div", { class: "panel-foot", text: "Pooled models share parameters across assets; per-asset models are fitted separately. The decomposition separates the effect of pooling from the effect of the algorithm." })];
    }, { isCurrent });

    fill(variantsEl, rob, (m) => {
      const out = [];
      for (const st of STUDIES) {
        for (const [v, ref] of st.pairs) {
          const vr = m.metrics.filter((r) => r.model === v && r.ticker === "all" && !r.is_reference);
          for (const row of vr) {
            const rr = m.metrics.find((r) => r.evaluation === row.evaluation && r.model === ref && r.ticker === "all");
            out.push({ study: st.title, variant: v, ref, n: row.n, qv: row.qlike, qr: rr ? rr.qlike : null, evaluation: row.evaluation });
          }
        }
      }
      if (!out.length) return empty("No robustness evaluations", "No robustness evaluation artifact is served for this period.");
      return [dataTable([
        { key: "study", label: "Study" },
        { key: "variant", label: "Variant", render: (r) => h("span", { title: `${r.variant} · evaluation ${r.evaluation}` }, label(r.variant)) },
        { key: "ref", label: "Reference", render: (r) => modelCell(r.ref) },
        { key: "n", label: "Origins", numeric: true, format: fmt.count },
        { key: "qv", label: "QLIKE · variant", numeric: true, format: fmt.loss },
        { key: "qr", label: "QLIKE · reference", numeric: true, format: fmt.loss },
        { key: "lower", label: "Lower QLIKE", sortable: false, render: (r) => (r.qr === null ? "–" : r.qv < r.qr ? "variant" : r.qv > r.qr ? "reference" : "equal") },
      ], { rows: out, caption: "Robustness variants", testid: "table-rb-variants" }),
      h("div", { class: "panel-foot", text: "Descriptive: aggregate QLIKE over all assets on each evaluation's own common origins. A variant evaluated in more than one artifact appears once per artifact (see the tooltip)." })];
    }, { isCurrent });

    fill(perAssetEl, rob, (m) => {
      const pairs = STUDIES.flatMap((st) => st.pairs).filter(([v]) => m.metrics.some((r) => r.model === v));
      const tickers = [...new Set(m.metrics.filter((r) => r.ticker !== "all").map((r) => r.ticker))];
      if (!pairs.length || !tickers.length) return null;
      const firstEval = Object.fromEntries(pairs.map(([v]) => [v, (m.metrics.find((r) => r.model === v) || {}).evaluation]));
      const rows = tickers.map((t) => {
        const o = { ticker: t };
        for (const [v, ref] of pairs) {
          const ev = firstEval[v];
          const a = m.metrics.find((r) => r.evaluation === ev && r.model === v && r.ticker === t);
          const b = m.metrics.find((r) => r.evaluation === ev && r.model === ref && r.ticker === t);
          o[v] = a && b ? { v: a.qlike, r: b.qlike } : null;
        }
        return o;
      });
      return h("details", { class: "ids", "data-testid": "rb-per-asset" },
        h("summary", { text: `Variants by asset (${tickers.length} assets)` }),
        h("div", { class: "panel" }, dataTable([
          { key: "ticker", label: "Asset" },
          ...pairs.map(([v, ref]) => ({
            key: v, label: label(v), title: `${v} against ${ref}: variant QLIKE / reference QLIKE`, numeric: true, sortable: false,
            render: (r) => (r[v] ? h("span", { class: `stack${r[v].v < r[v].r ? " better" : ""}`, title: `variant ${fmt.loss(r[v].v)}, ${label(ref)} ${fmt.loss(r[v].r)}` }, h("span", { text: fmt.loss(r[v].v) }), h("span", { class: "muted small", text: fmt.loss(r[v].r) })) : "–"),
          })),
        ], { rows, caption: "Robustness variants by asset", testid: "table-rb-per-asset" }),
        h("div", { class: "panel-foot", text: "Each cell: variant QLIKE above, reference QLIKE below, on that asset; highlighted where the variant is lower. Descriptive only." })));
    }, { lines: 1, isCurrent });

    // Sensitivity grid with local selectors.
    const drawGrid = ([sv, b]) => {
      if (!sv.grid.length) {
        return [empty(s.period === "holdout" ? "Development period only" : "No sensitivity grid",
          s.period === "holdout" ? "The 7.6 grid is defined on the development period; the holdout run does not recompute it. Switch the period to Development to see it." : ""),
        h("div", { class: "panel-foot", text: sv.notes.join(" ") })];
      }
      const st = b.strategy || {};
      const caps = [...new Set(sv.grid.map((r) => capKey(r.cap)))].sort((a, c) => (a === "none") - (c === "none") || Number(a) - Number(c));
      const tvs = [...new Set(sv.grid.filter((r) => r.series === grid.series && r.target_vol !== null).map((r) => r.target_vol))].sort((a, c) => a - c);
      const costs = [...new Set(sv.grid.map((r) => r.cost_bps))].sort((a, c) => a - c);
      const series = [...new Set(sv.grid.filter((r) => r.target_vol !== null).map((r) => r.series))].filter((x) => !x.startsWith("const_"));
      if (!caps.includes(grid.cap)) grid.cap = caps.includes(capKey(st.max_leverage)) ? capKey(st.max_leverage) : caps[0];
      const metric = METRICS.find((x) => x.value === grid.metric);
      const cells = sv.grid.filter((r) => r.series === grid.series && capKey(r.cap) === grid.cap && r.lag === grid.lag);
      const vals = cells.map((r) => r[grid.metric]).filter((v) => v !== null);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const shade = (v) => {
        if (v === null || hi === lo) return null;
        const x = (v - lo) / (hi - lo);
        const good = metric.high ? x : 1 - x;
        return { background: `rgba(91, 155, 213, ${(0.05 + 0.4 * good).toFixed(3)})` };
      };
      const frozen = (r) => Boolean(r.frozen);
      const rerun = () => gridEl.replaceChildren(...drawGrid([sv, b]));
      const table = h("div", { class: "table-wrap" }, h("table", { class: "data heat-table", "data-testid": "table-rb-grid" },
        h("caption", { class: "visually-hidden", text: `${metric.label} by target volatility and cost` }),
        h("thead", {}, h("tr", {}, h("th", { scope: "col", text: "Target vol \\ cost" }), costs.map((c) => h("th", { scope: "col", class: "n", text: fmt.bps(c) })))),
        h("tbody", {}, tvs.map((tv) => h("tr", {}, h("th", { scope: "row", class: "rowh", text: fmt.pct(tv, 0) }),
          costs.map((c) => {
            const r = cells.find((x) => x.target_vol === tv && x.cost_bps === c);
            if (!r) return h("td", { class: "n", text: "–" });
            const v = r[grid.metric];
            return h("td", { class: `n heat-cell${frozen(r) ? " frozen" : ""}${r.ruined ? " ruined" : ""}`, style: shade(v), title: `${label(grid.series)}: target ${fmt.pct(tv, 0)}, cap ${capLabel(capKey(r.cap))}, cost ${fmt.bps(c)}, lag ${r.lag}${frozen(r) ? " (frozen setting)" : ""}` }, metric.f(v));
          }))))));
      return [h("div", { class: "toolbar" },
        select({ label: "Strategy", value: grid.series, testid: "grid-series", options: series.map((x) => ({ value: x, label: label(x) })), onChange: (v) => { grid = { ...grid, series: v }; rerun(); } }),
        h("div", { class: "control" }, h("span", { class: "control-label", text: "Statistic" }),
          segmented({ label: "Statistic", value: grid.metric, options: METRICS, testid: "grid-metric", onChange: (v) => { grid = { ...grid, metric: v }; rerun(); } })),
        h("div", { class: "control" }, h("span", { class: "control-label", text: "Cap" }),
          segmented({ label: "Leverage cap", value: grid.cap, options: caps.map((c) => ({ value: c, label: capLabel(c) })), testid: "grid-cap", onChange: (v) => { grid = { ...grid, cap: v }; rerun(); } })),
        h("div", { class: "control" }, h("span", { class: "control-label", text: "Execution" }),
          segmented({ label: "Execution lag", value: String(grid.lag), testid: "grid-lag", options: [{ value: "1", label: "Lag 1 · executable" }, { value: "0", label: "Lag 0 · not executable" }], onChange: (v) => { grid = { ...grid, lag: Number(v) }; rerun(); } }))),
        grid.lag === 0 ? h("div", { class: "notice warn", role: "note" }, tag("Diagnostic", "warn"), " Lag 0 trades on a forecast at the close it is made, before it exists. It cannot be executed and shows only how much the one-session lag costs.") : null,
        table,
        h("div", { class: "panel-foot" }, h("span", { class: "frozen-key", "aria-hidden": "true" }), ` Outlined: the frozen setting (target ${fmt.pct(st.target_vol, 0)}, cap ${st.max_leverage}×, cost ${fmt.bps(st.cost_bps)}, lag ${st.execution_lag}). Shading runs from worse to better within this table. ${sv.notes[0]}`)];
    };
    fill(gridEl, () => Promise.all([sens(), bt()]), drawGrid, { isCurrent });

    fill(finEl, () => Promise.all([sens(), bt()]), ([sv, b]) => {
      const rows = ["buy_hold", ...PRIMARY].map((x) => {
        const base = b.stats.find((r) => r.series === x);
        const lag = sv.financing.find((r) => r.series === x);
        return base && lag ? { series: x, sb: base.sharpe, sl: lag.sharpe, cb: base.cagr, cl: lag.cagr } : null;
      }).filter(Boolean);
      if (!rows.length) return empty("No financing run", "");
      return [dataTable([
        { key: "series", label: "Strategy", render: (r) => modelCell(r.series) },
        { key: "sb", label: "Sharpe", numeric: true, format: (v) => fmt.ratio(v, 3) },
        { key: "sl", label: "Sharpe · lagged rate", numeric: true, format: (v) => fmt.ratio(v, 3) },
        { key: "cb", label: "CAGR", numeric: true, format: (v) => fmt.pct(v, 2) },
        { key: "cl", label: "CAGR · lagged rate", numeric: true, format: (v) => fmt.pct(v, 2) },
      ], { rows, caption: "Lagged financing", testid: "table-rb-financing" }),
      h("div", { class: "panel-foot" }, tag("Executable", "ok"), " ", sv.notes[2])];
    }, { isCurrent });

    fill(varEl, () => Promise.all([endpoints.varCoverage(s.period, view, "fhs", undefined, "robustness"), endpoints.varCoverage(s.period, view, "fhs")]), ([r5, base]) => {
      const tickers = [...new Set(base.items.map((r) => r.ticker))];
      const rows = tickers.map((t) => {
        const a = base.items.find((r) => r.ticker === t && r.model === "garch") || {};
        const b5 = r5.items.find((r) => r.ticker === t && r.model === "garch_5d") || {};
        return { ticker: t, T: a.T, e: a.expected, b1: a.breaches, p1: a.p_pof, s1: a.status_pof, b5: b5.breaches, p5: b5.p_pof, s5: b5.status_pof };
      });
      if (!r5.items.length) return empty("No diagnostic rows", "");
      return [dataTable([
        { key: "ticker", label: "Asset" },
        { key: "T", label: "Sessions", numeric: true, format: fmt.count },
        { key: "e", label: "Expected", numeric: true, format: (v) => fmt.num(v, 1) },
        { key: "b1", label: "GARCH one-day · breaches", numeric: true, format: fmt.count },
        { key: "p1", label: "Kupiec p", numeric: true, render: (r) => (r.s1 && r.s1 !== "ok" ? r.s1 : pGlyph(r.p1)) },
        { key: "b5", label: "Five-day scaled · breaches", numeric: true, format: fmt.count },
        { key: "p5", label: "Kupiec p", numeric: true, render: (r) => (r.s5 && r.s5 !== "ok" ? r.s5 : pGlyph(r.p5)) },
      ], { rows, caption: "GARCH five-day diagnostic", rowClass: (r) => (r.ticker === market ? "emph" : null), testid: "table-rb-var" }),
      h("div", { class: "panel-foot" }, tag("Diagnostic", "warn"), " The other primary models use their five-day forecast scaled to one day; GARCH has a native one-day variance. This row shows what the same approximation would do to GARCH. FHS against the normal quantile, and crisis cuts, are on the Risk analytics page.")];
    }, { isCurrent });
  }

  return {
    update(s, changed) {
      const k = `${s.period}|${viewKey(s)}`;
      if (k === last && !changed.includes("view")) return;
      last = k;
      render(s);
    },
  };
}
