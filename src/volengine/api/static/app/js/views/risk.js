// Risk analytics: one-day 95% VaR for one asset, model and quantile method, against the
// observed returns with the stored breach flags; coverage tests (Kupiec unconditional,
// Christoffersen independence, conditional coverage); descriptive quantile loss; FHS against
// the normal quantile; all assets; crisis cuts; and the residual warm-up. Stored rows only.
import { h } from "../components/dom.js";
import { section, context, metricStrip } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { segmented } from "../components/controls.js";
import { loading, empty, error, fill } from "../components/states.js";
import { pGlyph, decision } from "../components/glyphs.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, label, modelCell } from "../models.js";
import { viewKey } from "../state.js";
import { mount } from "../charts/theme.js";
import { option } from "../charts/var.js";

const METHOD_LABEL = { fhs: "Filtered historical simulation", normal: "Normal quantile", hs: "Historical simulation (baseline)" };
const testCell = (p, status) => (status && status !== "ok" ? h("span", { class: "muted", title: status, text: status.replace(/_/g, " ") }) : pGlyph(p));

export function create(root, { store }) {
  let chart = null;
  let rows = null;
  let key = null;
  let seq = 0;
  let zoomTimer = null;

  const toolbar = h("div", { class: "fc-toolbar" });
  const metricsEl = h("div");
  const chartEl = h("div", { class: "chart var-chart", "data-testid": "var-chart" });
  const chartFoot = h("div", { class: "panel-foot" });
  const covEl = h("div", { class: "panel" });
  const methodsEl = h("div", { class: "panel" });
  const assetsEl = h("div", { class: "panel" });
  const cutsEl = h("div", { class: "panel" });
  const warmEl = h("div", { class: "panel" });
  const sub = h("span", { class: "sub" });
  const convEl = h("div");

  root.replaceChildren(h("div", { class: "grid", "data-testid": "risk" },
    h("section", { class: "section span-12", "aria-labelledby": "rk-h" },
      h("div", { class: "section-head" }, h("h2", { id: "rk-h", text: "One-day 95% VaR and observed returns" }), sub),
      h("div", { class: "panel" }, toolbar, metricsEl, h("div", { class: "fc-chart-wrap" }, chartEl), chartFoot)),
    section({ title: "Coverage tests by model", sub: "this asset · selected method · full evaluation period", span: 8, testid: "rk-coverage" }, covEl),
    h("div", { class: "span-4 side" }, convEl),
    section({ title: "Empirical and normal quantiles", sub: "the same variance forecasts with two quantile rules, and the historical-simulation baseline", span: 12, testid: "rk-methods" }, methodsEl),
    section({ title: "All assets", sub: "selected model and method", span: 8, testid: "rk-assets" }, assetsEl),
    h("div", { class: "span-4 side" },
      context("Coverage and calibration",
        h("p", {}, "Unconditional coverage (Kupiec) asks whether breaches happen about 5% of the time. It says nothing about when they happen."),
        h("p", {}, "Independence (Christoffersen) asks whether a breach makes the next one more likely. Conditional coverage combines both."),
        h("p", {}, "With about 25 expected breaches a year per asset, these tests have little power. Not rejecting is not evidence of correct calibration."))),
    section({ title: "Cuts", sub: "this asset · selected model and method · fixed before results", span: 8, testid: "rk-cuts" }, cutsEl),
    section({ title: "Residual warm-up", sub: "this asset · evaluation starts once 250 residuals exist", span: 4, testid: "rk-warmup" }, warmEl),
  ));

  function renderToolbar(s) {
    toolbar.replaceChildren(h("div", { class: "fc-row" },
      h("span", { class: "control-label", text: "Model" }),
      segmented({ label: "VaR model", value: s.model, testid: "var-model", className: s.method === "hs" ? "inactive" : "",
        options: PRIMARY.map((m) => ({ value: m, label: label(m), title: s.method === "hs" ? "Historical simulation uses no model" : m })),
        onChange: (model) => store.set({ model }) }),
      h("span", { class: "fc-push" }),
      h("span", { class: "control-label", text: "Quantile" }),
      segmented({ label: "Quantile method", value: s.method, testid: "var-method",
        options: [{ value: "fhs", label: "FHS" , title: METHOD_LABEL.fhs }, { value: "normal", label: "Normal", title: METHOD_LABEL.normal }, { value: "hs", label: "Hist. sim.", title: METHOD_LABEL.hs }],
        onChange: (method) => store.set({ method }) })));
  }

  function drawChart(s) {
    if (!rows) return;
    if (!rows.length) {
      if (chart) { chart.dispose(); chart = null; }
      chartEl.replaceChildren(empty("No VaR forecasts", `Nothing is stored for ${s.asset} with this selection.`));
      return;
    }
    if (!chart) {
      chartEl.replaceChildren();
      chart = mount(chartEl);
      chart.chart.on("datazoom", onZoom);
    }
    const breaches = rows.filter((r) => r.breach).length;
    chart.chart.setOption(option(rows, {
      model: s.model, method: s.method, zoom: { start: s.start, end: s.end },
      description: `${s.asset} one-day returns with the ${METHOD_LABEL[s.method]} VaR${s.method === "hs" ? "" : ` of ${label(s.model)}`}, ${rows.length} sessions, ${breaches} stored breaches.`,
    }), { notMerge: true });
    chartFoot.replaceChildren(h("span", {}, `${fmt.count(rows.length)} evaluated sessions, ${fmt.range(rows[0].target, rows[rows.length - 1].target)}; ${fmt.count(breaches)} breaches marked, exactly the stored breach rows. Bars: the asset's simple return over the session. Line: −VaR, the return quantile formed at the previous close. Test results below cover the full period, not the zoomed range. Drag the slider, or hold Shift and scroll, to zoom.`));
  }

  function onZoom() {
    clearTimeout(zoomTimer);
    zoomTimer = setTimeout(() => {
      if (!chart || !rows || !rows.length) return;
      const dz = chart.chart.getOption().dataZoom[0];
      const a = rows[Math.max(0, Math.round(dz.startValue))].target;
      const b = rows[Math.min(rows.length - 1, Math.round(dz.endValue))].target;
      store.set({ start: a === rows[0].target ? null : a, end: b === rows[rows.length - 1].target ? null : b }, { replace: true });
    }, 180);
  }

  function syncZoom(s) {
    if (!chart || !rows || !rows.length) return;
    const d = rows.map((r) => r.target);
    const si = s.start && d.includes(s.start) ? d.indexOf(s.start) : 0;
    const ei = s.end && d.includes(s.end) ? d.indexOf(s.end) : d.length - 1;
    chart.chart.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, startValue: si, endValue: ei });
  }

  function load(s) {
    const my = ++seq;
    const isCurrent = () => my === seq;
    const view = viewKey(s);
    const m = s.method === "hs" ? "hs" : s.model;
    key = `${s.period}|${view}|${s.asset}|${s.model}|${s.method}`;
    rows = null;
    if (chart) { chart.dispose(); chart = null; }
    sub.textContent = `${s.asset} · ${view === "B_on_A" ? "experiment B on A's origins" : `experiment ${view}`} · ${s.period}`;
    renderToolbar(s);
    chartEl.replaceChildren(loading(0, 380));
    chartFoot.replaceChildren();
    const coverage = () => endpoints.varCoverage(s.period, view, s.method);
    const retry = () => load(store.get());

    endpoints.varSeries(s.period, view, s.asset, s.model, s.method)
      .then((r) => { if (my !== seq) return; rows = r.items.filter((x) => x.model === m); drawChart(store.get()); })
      .catch((e) => { if (my !== seq) return; const msg = error(e, retry); if (msg) chartEl.replaceChildren(msg); });

    fill(metricsEl, coverage, (c) => {
      const r = c.items.find((x) => x.ticker === s.asset && x.model === m);
      if (!r) return empty("No coverage row", "");
      return metricStrip([
        { label: "Evaluated sessions", value: fmt.count(r.T) },
        { label: "Expected breaches", value: fmt.num(r.expected, 1), note: `${fmt.pct(c.conventions ? c.conventions.alpha : 0.05, 0)} of sessions` },
        { label: "Observed breaches", value: fmt.count(r.breaches), note: `rate ${fmt.pct(r.rate, 2)}` },
        { label: "Kupiec p · unconditional", value: r.status_pof === "ok" ? fmt.p(r.p_pof) : r.status_pof },
        { label: "Christoffersen p · independence", value: r.status_ind === "ok" ? fmt.p(r.p_ind) : r.status_ind },
        { label: "Conditional coverage p", value: r.status_cc === "ok" ? fmt.p(r.p_cc) : r.status_cc },
        { label: "Mean quantile loss", value: fmt.num(r.pinball * 1e4, 2), note: "× 10⁻⁴, descriptive" },
      ], "var-metrics");
    }, { lines: 2, isCurrent });

    fill(covEl, coverage, (c) => {
      const list = c.items.filter((x) => x.ticker === s.asset);
      if (!list.length) return empty("No coverage rows", "");
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model) },
        { key: "T", label: "Sessions", numeric: true, format: fmt.count },
        { key: "expected", label: "Expected", numeric: true, format: (v) => fmt.num(v, 1) },
        { key: "breaches", label: "Breaches", numeric: true, format: fmt.count },
        { key: "rate", label: "Rate", numeric: true, format: (v) => fmt.pct(v, 2) },
        { key: "p_pof", label: "Kupiec p", numeric: true, render: (r) => testCell(r.p_pof, r.status_pof) },
        { key: "p_ind", label: "Independence p", numeric: true, render: (r) => testCell(r.p_ind, r.status_ind) },
        { key: "p_cc", label: "Cond. coverage p", numeric: true, render: (r) => testCell(r.p_cc, r.status_cc) },
        { key: "longest_run", label: "Longest run", numeric: true, title: "Longest run of consecutive breaches" },
        { key: "pinball", label: "Quantile loss ×10⁴", numeric: true, format: (v) => fmt.num(v * 1e4, 2), title: "Mean pinball loss at 5%, descriptive (not a test)" },
      ], { rows: list, caption: "VaR coverage by model", testid: "table-rk-coverage" }),
      h("div", { class: "panel-foot", text: c.notes.join(" ") })];
    }, { isCurrent });

    fill(convEl, coverage, (c) => {
      const t = (c.conventions && c.conventions.tests) || {};
      return context("Sign conventions",
        h("p", {}, "Returns are simple one-session returns of the asset, close to close. VaR is stored as a positive loss threshold: a VaR of 2% means a 5% chance, under the forecast, of losing more than 2%."),
        h("p", {}, "A breach is recorded when the return is below −VaR, strictly. The chart draws −VaR so that breaches are the bars below the line."),
        t.breach ? h("p", { class: "mono small", text: `breach: ${t.breach}` }) : null,
        h("p", {}, "The forecast is formed at the close of the previous session; no execution lag applies to VaR."));
    }, { lines: 3, isCurrent });

    fill(methodsEl, () => Promise.all(["fhs", "normal", "hs"].map((x) => endpoints.varCoverage(s.period, view, x))), (cs) => {
      const pick = (c, model) => c.items.find((x) => x.ticker === s.asset && x.model === model) || {};
      const rowsM = PRIMARY.map((model) => ({ model, f: pick(cs[0], model), n: pick(cs[1], model) }));
      const hs = cs[2].items.find((x) => x.ticker === s.asset) || {};
      return [dataTable([
        { key: "model", label: "Variance model", render: (r) => modelCell(r.model) },
        { key: "fb", label: "FHS breaches", numeric: true, sortValue: (r) => r.f.breaches, render: (r) => fmt.count(r.f.breaches) },
        { key: "fp", label: "FHS Kupiec p", numeric: true, sortValue: (r) => r.f.p_pof, render: (r) => testCell(r.f.p_pof, r.f.status_pof) },
        { key: "fc", label: "FHS cond. p", numeric: true, sortValue: (r) => r.f.p_cc, render: (r) => testCell(r.f.p_cc, r.f.status_cc) },
        { key: "nb", label: "Normal breaches", numeric: true, sortValue: (r) => r.n.breaches, render: (r) => fmt.count(r.n.breaches) },
        { key: "np", label: "Normal Kupiec p", numeric: true, sortValue: (r) => r.n.p_pof, render: (r) => testCell(r.n.p_pof, r.n.status_pof) },
        { key: "nc", label: "Normal cond. p", numeric: true, sortValue: (r) => r.n.p_cc, render: (r) => testCell(r.n.p_cc, r.n.status_cc) },
      ], { rows: rowsM, caption: "FHS against the normal quantile", testid: "table-rk-methods" }),
      h("div", { class: "panel-foot", text: `Expected breaches ${fmt.num(rowsM[0].f.expected, 1)} over ${fmt.count(rowsM[0].f.T)} sessions. FHS scales the forecast volatility by the empirical 5% quantile of past standardised residuals; the normal rule uses −1.645. Historical-simulation baseline (no model, last 250 returns): ${fmt.count(hs.breaches)} breaches, Kupiec p ${fmt.p(hs.p_pof)}, conditional p ${fmt.p(hs.p_cc)}.` })];
    }, { isCurrent });

    fill(assetsEl, coverage, (c) => {
      const list = c.items.filter((x) => x.model === m);
      return dataTable([
        { key: "ticker", label: "Asset" },
        { key: "T", label: "Sessions", numeric: true, format: fmt.count },
        { key: "breaches", label: "Breaches", numeric: true, format: fmt.count },
        { key: "expected", label: "Expected", numeric: true, format: (v) => fmt.num(v, 1) },
        { key: "rate", label: "Rate", numeric: true, format: (v) => fmt.pct(v, 2) },
        { key: "p_pof", label: "Kupiec p", numeric: true, render: (r) => testCell(r.p_pof, r.status_pof) },
        { key: "p_cc", label: "Cond. coverage p", numeric: true, render: (r) => testCell(r.p_cc, r.status_cc) },
        { key: "d", label: "Unconditional at 5%", sortable: false, render: (r) => decision(r.p_pof, { reject: "Rejected", keep: "Not rejected" }) },
      ], { rows: list, caption: "VaR coverage by asset", rowClass: (r) => (r.ticker === s.asset ? "emph" : null), testid: "table-rk-assets" });
    }, { isCurrent });

    fill(cutsEl, () => endpoints.varCuts(s.period, view, s.asset, s.method), (c) => {
      const list = c.items.filter((x) => x.model === m);
      if (!list.length) return empty("No cuts", "No stored cut for this selection.");
      return dataTable([
        { key: "cut", label: "Cut" },
        { key: "T", label: "Sessions", numeric: true, format: fmt.count },
        { key: "breaches", label: "Breaches", numeric: true, format: fmt.count },
        { key: "expected", label: "Expected", numeric: true, format: (v) => fmt.num(v, 1) },
        { key: "rate", label: "Rate", numeric: true, format: (v) => fmt.pct(v, 2) },
        { key: "p_pof", label: "Kupiec p", numeric: true, render: (r) => testCell(r.p_pof, r.status_pof) },
        { key: "p_ind", label: "Independence p", numeric: true, render: (r) => testCell(r.p_ind, r.status_ind) },
      ], { rows: list, caption: "VaR cuts", testid: "table-rk-cuts" });
    }, { isCurrent });

    fill(warmEl, () => Promise.all([endpoints.assets(s.period), endpoints.varSeries(s.period, view, s.asset, s.model, s.method)]), ([as, ser]) => {
      const a = as.find((x) => x.experiment === (view === "A" ? "A" : "B") && x.asset === s.asset) || {};
      const own = ser.items.filter((x) => x.model === m);
      return h("div", { class: "panel-body" }, h("dl", { class: "kv" },
        h("dt", { text: "First forecast origin" }), h("dd", { class: "num", text: fmt.date(a.first_forecast_origin) }),
        h("dt", { text: "First evaluated origin" }), h("dd", { class: "num", text: fmt.date(a.var_first_evaluated_origin) }),
        h("dt", { text: "Evaluated sessions" }), h("dd", { class: "num", text: fmt.count(a.var_evaluated_sessions) }),
        h("dt", { text: "Residuals, first and last" }), h("dd", { class: "num", text: own.length ? `${fmt.count(own[0].n_residuals)} → ${fmt.count(own[own.length - 1].n_residuals)}` : "–" })),
        h("p", { class: "muted small", style: { marginTop: "10px" }, text: s.period === "holdout"
          ? "Residual history continues from the development period; it is not reset at the holdout start."
          : "Forecasts made during the warm-up produce residuals but are not evaluated." }));
    }, { lines: 4, isCurrent });
  }

  return {
    update(s, changed) {
      const k = `${s.period}|${viewKey(s)}|${s.asset}|${s.model}|${s.method}`;
      if (k !== key || changed.includes("view")) { load(s); return; }
      if (changed.includes("start") || changed.includes("end")) syncZoom(s);
    },
    destroy() {
      clearTimeout(zoomTimer);
      if (chart) chart.dispose();
    },
  };
}
