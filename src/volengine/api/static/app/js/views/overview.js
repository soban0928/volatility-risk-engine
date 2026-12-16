// Research overview: purpose, conclusion, headline metrics, a compact forecast chart, and short
// summaries of model comparison, risk control and VaR calibration. Every number shown is read
// from the API for the selected period and experiment; nothing is hard-coded.
import { h, key } from "../components/dom.js";
import { section, context, metricStrip, claim } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { loading, empty, error, fill } from "../components/states.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, modelColour, lineStyle, label, modelCell } from "../models.js";
import { mount } from "../charts/theme.js";
import { align, option } from "../charts/forecast.js";

const CHART_MODELS = ["xgb_full", "har", "garch"];

const slot = (el, load, render, opts) => fill(el, load, render, opts);

function primaryDm(dm, scope, a) {
  return dm.find((r) => r.family === "primary" && r.loss === "qlike" && r.method === "ewc" && r.scope === scope && r.model_a === a && r.model_b === "xgb_full");
}

export function create(root, { market, demo }) {
  // The primary hypothesis is defined on the strategy asset (docs/HOLDOUT_PROTOCOL.md).
  const HEADLINE_ASSET = market;
  let chart = null;
  let last = null;

  function destroyChart() {
    if (chart) { chart.dispose(); chart = null; }
  }

  function render(s) {
    destroyChart();
    const { period, experiment: exp } = s;
    const holdout = period === "holdout";
    const opts = {};
    // Loaders, not promises: Retry calls them again (the API client caches successes only).
    const findings = () => endpoints.findings(period, opts);
    const metrics = () => endpoints.metrics(period, exp, null, opts);
    const backtest = () => endpoints.backtestSummary(period, exp, opts);
    const coverage = () => endpoints.varCoverage(period, exp, "fhs", opts);

    const conclusionEl = h("div");
    const metricsEl = h("div", { class: "panel" });
    const chartEl = h("div", { class: "chart", style: { height: "340px" }, "data-testid": "overview-chart" });
    const chartBox = h("div", { class: "panel" }, h("div", { class: "panel-body", style: { paddingBottom: "4px" } },
      h("div", { class: "legend", style: { marginBottom: "6px" } },
        h("span", {}, key(modelColour("realised")), "Realised"),
        CHART_MODELS.map((m) => h("span", { title: m }, key(modelColour(m), lineStyle(m)), label(m)))), chartEl));
    const comparisonEl = h("div", { class: "panel" });
    const riskEl = h("div", { class: "panel" });
    const varEl = h("div", { class: "panel" });
    const provEl = h("div");
    const findingsEl = h("div");

    root.replaceChildren(
      h("div", { class: "grid", "data-testid": "overview" },
        h("div", { class: "span-12" },
          h("p", { class: "muted", style: { marginBottom: "16px", maxWidth: "100ch" } },
            demo
              ? "The research question, applied to simulated data: can gradient-boosted trees forecast five-session volatility better than HAR and GARCH, and does better accuracy improve volatility targeting and value-at-risk?"
              : "Can gradient-boosted trees forecast five-session ETF volatility better than HAR and GARCH, and does better accuracy improve volatility targeting and value-at-risk? Stored, read-only research results."),
          conclusionEl),
        section({ title: "Primary comparison", sub: `${HEADLINE_ASSET} · experiment ${exp} · QLIKE (lower is better) · EWC Diebold–Mariano, Holm within the primary family`, testid: "headline" }, metricsEl),
        section({ title: "Realised and forecast volatility", sub: `${HEADLINE_ASSET} · annualised · forecast origin on the x-axis`, span: 8,
          aside: h("a", { href: "/dashboard/forecasting", "data-view": "forecasting", "data-asset": HEADLINE_ASSET, text: "Open in Forecasting →" }) }, chartBox),
        h("div", { class: "span-4", style: { display: "flex", flexDirection: "column", gap: "16px", paddingTop: "30px" } },
          context("How to read this",
            h("p", {}, "QLIKE penalises under-forecasting variance more than over-forecasting. Lower is better; differences are tested with Diebold–Mariano tests on the same origins."),
            h("p", {}, "A forecast made at the close of an origin date is compared with volatility realised over the next five sessions."),
            h("p", {}, "A test that does not reject is not evidence that two models are equally accurate: with about two years of five-session windows, statistical power is low."))),
        section({ title: "Model comparison", sub: "aggregate QLIKE over all assets", span: 6, testid: "comparison",
          aside: h("a", { href: "/dashboard/comparison", "data-view": "comparison", text: "Model comparison →" }) }, comparisonEl),
        section({ title: "Risk control", sub: `${HEADLINE_ASSET} volatility targeting, net of costs · experiment ${exp}`, span: 6, testid: "risk",
          aside: h("a", { href: "/dashboard/backtesting", "data-view": "backtesting", text: "Backtesting →" }) }, riskEl),
        section({ title: "VaR calibration", sub: "one-day 95% VaR · filtered historical simulation · all assets", span: 6, testid: "var",
          aside: h("a", { href: "/dashboard/risk", "data-view": "risk", text: "Risk analytics →" }) }, varEl),
        section({ title: demo ? "About this demonstration" : "Findings and limitations", span: 6, testid: "provenance" }, provEl, findingsEl),
      ),
    );

    // Conclusion: the vetted narrative for this period (api/findings.py), withheld if stale.
    // The synthetic demonstration never shows the research narrative.
    if (demo) {
      conclusionEl.replaceChildren(claim({
        eyebrow: "Synthetic demonstration",
        lead: "These results come from simulated prices for fictitious instruments.",
        detail: "They show how the application presents forecasts, tests, backtests and risk checks. They say nothing about real markets and are not the research findings.",
      }));
    } else slot(conclusionEl, findings, (f) => {
      if (f.status !== "current" || !f.items.length) {
        return empty("Narrative withheld", "The loaded artifacts differ from those the findings text was checked against.");
      }
      const first = f.items[0];
      return claim({
        eyebrow: holdout ? "Research conclusion · holdout, single logged run" : "Research conclusion · development period",
        lead: first.headline,
        detail: first.detail,
      });
    }, { lines: 3 });

    // Headline metrics: SPY QLIKE and the Holm-adjusted DM p-values of the primary family.
    slot(metricsEl, metrics, (m) => {
      const q = (model) => m.metrics.find((r) => r.ticker === HEADLINE_ASSET && r.model === model);
      const har = primaryDm(m.dm, HEADLINE_ASSET, "har");
      const garch = primaryDm(m.dm, HEADLINE_ASSET, "garch");
      if (!q("xgb_full") || !har || !garch) return empty("No primary comparison", "The evaluation artifact has no primary-family rows for this selection.");
      const sig = [har, garch].some((r) => r.p_holm !== null && r.p_holm < 0.05);
      const verdict = sig ? "Significant at 5% for at least one comparison" : "Not significant at 5% against HAR or GARCH";
      return metricStrip([
        { label: "XGBoost QLIKE", key: key(modelColour("xgb_full")), value: fmt.loss(q("xgb_full").qlike),
          note: `${fmt.count(q("xgb_full").n)} origins${q("xgb_full").qlike < Math.min(q("har").qlike, q("garch").qlike) ? " · lowest of the three" : ""}` },
        { label: "HAR QLIKE", key: key(modelColour("har")), value: fmt.loss(q("har").qlike) },
        { label: "GARCH QLIKE", key: key(modelColour("garch")), value: fmt.loss(q("garch").qlike) },
        { label: "Holm p, XGBoost vs HAR", value: fmt.p(har.p_holm) },
        { label: "Holm p, XGBoost vs GARCH", value: fmt.p(garch.p_holm), note: verdict },
      ], "headline-metrics");
    }, { lines: 2 });

    // Compact chart: SPY, three primary models. Full controls live in the Forecasting view.
    const chartRun = () => {
      destroyChart();
      chartEl.replaceChildren(loading(0, 300));
      Promise.all(CHART_MODELS.map((m) => endpoints.forecasts(period, exp, HEADLINE_ASSET, m, opts)))
        .then((rs) => {
          chartEl.replaceChildren();
          const d = align(Object.fromEntries(CHART_MODELS.map((m, i) => [m, rs[i].items])));
          if (!d.origins.length) { chartEl.replaceChildren(empty("No stored forecasts", "")); return; }
          chart = mount(chartEl);
          chart.chart.setOption(option(d, { models: CHART_MODELS, errorPanel: false, slider: true,
            description: `Realised and forecast annualised volatility for ${HEADLINE_ASSET}, ${period} period, experiment ${exp}, ${d.origins.length} forecast origins.` }));
        })
        .catch((e) => { const msg = error(e, chartRun); if (msg) chartEl.replaceChildren(msg); });
    };
    chartRun();

    // Model comparison: aggregate QLIKE with the pooled primary-family Holm p against xgb_full.
    slot(comparisonEl, metrics, (m) => {
      const rows = PRIMARY.map((model) => {
        const r = m.metrics.find((x) => x.ticker === "all" && x.model === model);
        const dm = model === "xgb_full" ? null : primaryDm(m.dm, "pooled", model);
        return r ? { model, qlike: r.qlike, n: r.n, p: dm ? dm.p_holm : null } : null;
      }).filter(Boolean);
      if (!rows.length) return empty("No aggregate metrics", "");
      const max = Math.max(...rows.map((r) => r.qlike));
      const best = Math.min(...rows.map((r) => r.qlike));
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model) },
        { key: "qlike", label: "QLIKE", numeric: true, format: fmt.loss },
        { key: "bar", label: "", sortable: false, render: (r) => h("span", { class: "bar", style: { width: `${Math.round((r.qlike / max) * 64)}px`, background: r.qlike === best ? modelColour(r.model) : null } }) },
        { key: "p", label: "Holm p vs XGBoost", numeric: true, format: (v, r) => (r.model === "xgb_full" ? "reference" : fmt.p(v)), title: "Pooled EWC Diebold–Mariano, Holm within the primary family" },
      ], { rows, sort: { key: "qlike", dir: "asc" }, caption: "Aggregate QLIKE by model", rowClass: (r) => (r.qlike === best ? "emph" : null), testid: "table-qlike" }),
      h("div", { class: "panel-foot", text: `Mean over ${fmt.count(rows[0].n)} asset-origins (${new Set(m.metrics.filter((x) => x.ticker !== "all").map((x) => x.ticker)).size} assets). Pooled tests rejecting at 5%: ${rows.filter((r) => r.p !== null && r.p < 0.05).map((r) => label(r.model)).join(", ") || "none"}.` })];
    });

    // Risk control: SPY strategies against buy-and-hold, with the paired bootstrap interval.
    slot(riskEl, backtest, (b) => {
      const order = ["buy_hold", ...PRIMARY];
      const rows = order.map((sname) => {
        const st = b.stats.find((x) => x.series === sname);
        const bs = b.bootstrap.find((x) => x.series === sname);
        return st ? { series: sname, vol: st.volatility_ann, dd: st.max_drawdown, sharpe: st.sharpe, lo: bs ? bs.diff_lo : null, hi: bs ? bs.diff_hi : null, diff: bs ? bs.diff_vs_benchmark : null } : null;
      }).filter(Boolean);
      const scale = Math.max(1, ...rows.flatMap((r) => [Math.abs(r.lo ?? 0), Math.abs(r.hi ?? 0)]));
      const pos = (v) => `${(50 + (v / scale) * 50).toFixed(1)}%`;
      const ci = (r) => (r.lo === null ? h("span", { class: "muted", text: "benchmark" }) :
        h("span", { class: "ci", role: "img", "aria-label": `Sharpe difference ${fmt.ratio(r.diff)}, 95% interval ${fmt.ratio(r.lo)} to ${fmt.ratio(r.hi)}` },
          h("span", { class: "axis" }), h("span", { class: "zero", style: { left: "50%" } }),
          h("span", { class: "range", style: { left: pos(r.lo), width: `calc(${pos(r.hi)} - ${pos(r.lo)})` } }),
          h("span", { class: "point", style: { left: pos(r.diff) } })));
      return [dataTable([
        { key: "series", label: "Series", render: (r) => modelCell(r.series) },
        { key: "vol", label: "Vol", numeric: true, format: (v) => fmt.pct(v, 1) },
        { key: "dd", label: "Max DD", numeric: true, format: (v) => fmt.pct(v, 1) },
        { key: "sharpe", label: "Sharpe", numeric: true, format: (v) => fmt.ratio(v, 2) },
        { key: "diff", label: "ΔSharpe, 95% CI", sortable: false, render: ci, title: "Paired stationary-bootstrap interval for the Sharpe difference against buy-and-hold" },
      ], { rows, caption: "Strategy statistics", testid: "table-risk" }),
      h("div", { class: "panel-foot", text: b.notes[0] })];
    });

    // VaR calibration: stored coverage rows summed per model (presentation-level totals).
    slot(varEl, coverage, (c) => {
      const rows = PRIMARY.map((model) => {
        const rs = c.items.filter((r) => r.model === model);
        if (!rs.length) return null;
        const sum = (k) => rs.reduce((a, r) => a + (r[k] ?? 0), 0);
        return { model, breaches: sum("breaches"), expected: sum("expected"), T: sum("T"), rejections: rs.filter((r) => r.p_pof !== null && r.p_pof < 0.05).length, assets: rs.length };
      }).filter(Boolean);
      if (!rows.length) return empty("No VaR coverage rows", "");
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model) },
        { key: "breaches", label: "Breaches", numeric: true, format: fmt.count },
        { key: "expected", label: "Expected", numeric: true, format: (v) => fmt.count(Math.round(v)) },
        { key: "rate", label: "Rate", numeric: true, sortValue: (r) => r.breaches / r.T, render: (r) => fmt.pct(r.breaches / r.T) },
        { key: "rejections", label: "Kupiec rej.", numeric: true, render: (r) => `${r.rejections} of ${r.assets}`, title: "Assets where the unconditional-coverage test rejects at 5%" },
      ], { rows, caption: "VaR coverage summary", testid: "table-var" }),
      h("div", { class: "panel-foot", text: c.notes[0] })];
    });

    // Findings (supporting), provenance and limitations.
    if (!demo) slot(findingsEl, findings, (f) => {
      if (f.status !== "current") return [];
      return h("details", { class: "ids", style: { marginTop: "16px" } },
        h("summary", { text: `All ${f.items.length} findings for this period` }),
        h("ol", { style: { margin: 0, paddingLeft: "20px", maxWidth: "110ch" } },
          f.items.map((it) => h("li", { style: { marginBottom: "6px" } }, h("strong", { text: it.headline }), " ", it.detail))),
        h("p", { class: "muted small", text: `${f.note} Checked ${f.checked}.` }));
    }, { lines: 1 });

    slot(provEl, () => endpoints.experiments(period), (ex) => {
      const e = ex.find((x) => x.experiment === exp);
      const limits = demo
        ? [
          "Simulated prices from a seeded regime-switching volatility process; no market data is used or reconstructed.",
          "The pipeline, tests and accounting are the research code; two settings are reduced so the demonstration builds in minutes (docs/DEMO.md).",
          "Statistical results here describe the simulation only.",
        ]
        : [
          holdout
            ? `The holdout (from ${e.holdout_start}) is a reserved historical period evaluated once. It is not a prospective test, and two years of five-session windows give little statistical power.`
            : `Development results were used to build and tune the methodology; the holdout from ${e.holdout_start} is the confirmatory test.`,
          `Single data source (daily bars). Only ${HEADLINE_ASSET} is traded in the strategy backtest.`,
          "Coverage tests use asymptotic references; non-rejection is not proof of calibration.",
          "These are historical research results, not forecasts of current markets or investment advice.",
        ];
      return h("div", {},
        h("h3", { class: "eyebrow-h", text: "Limitations" }),
        h("ul", { class: "plain-list" }, limits.map((t) => h("li", { text: t }))),
        h("p", { class: "muted small", style: { marginTop: "12px" } },
          "Snapshot, configuration hashes, code commits and artifact hashes: ",
          h("a", { href: "/dashboard/provenance", "data-view": "provenance", text: "Provenance →" })));
    }, { lines: 3 });
  }

  return {
    update(s, changed) {
      const key = `${s.period}|${s.experiment}`;
      if (key === last && !changed.includes("view")) return;
      last = key;
      render(s);
    },
    destroy: destroyChart,
  };
}
