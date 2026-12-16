// Forecasting workspace: realised against forecast volatility for one asset, with model
// toggles, a date range linked to the chart's zoom, a linked forecast-error panel, accuracy
// metrics, forecast coverage and a data table for the selected range.
import { h, key } from "../components/dom.js";
import { section, context } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { loading, empty, error } from "../components/states.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, modelColour, lineStyle, label, technical, modelCell } from "../models.js";
import { mount } from "../charts/theme.js";
import { align, option } from "../charts/forecast.js";

const PRESETS = [
  { value: "all", label: "All", n: null },
  { value: "1y", label: "1Y", n: 252 },
  { value: "6m", label: "6M", n: 126 },
  { value: "3m", label: "3M", n: 63 },
];
const TABLE_MAX = 300;

export function create(root, { store }) {
  let chart = null;
  let data = null; // aligned data for the current dataset
  let rows = null; // raw rows by model
  let datasetKey = null;
  let seq = 0;
  let zoomTimer = null;

  const toolbar = h("div", { class: "fc-toolbar" });
  const chartEl = h("div", { class: "chart fc-chart", "data-testid": "forecast-chart" });
  const chartFoot = h("div", { class: "panel-foot fc-foot" });
  const metricsEl = h("div", { class: "panel" });
  const coverageEl = h("div", { class: "panel" });
  const tableEl = h("div");
  const titleSub = h("span", { class: "sub" });

  root.replaceChildren(h("div", { class: "grid", "data-testid": "forecasting" },
    h("section", { class: "section span-12", "aria-labelledby": "fc-h" },
      h("div", { class: "section-head" }, h("h2", { id: "fc-h", text: "Realised and forecast volatility" }), titleSub),
      h("div", { class: "panel" }, toolbar, h("div", { class: "fc-chart-wrap" }, chartEl), chartFoot)),
    section({ title: "Accuracy on this asset", sub: "full period, common origins; not recomputed for the zoomed range", span: 12, testid: "fc-metrics" }, metricsEl),
    section({ title: "Forecast coverage", sub: "stored forecasts and targets per model", span: 12, testid: "fc-coverage" }, coverageEl),
    h("div", { class: "span-12 side" },
      context("Origin and realised window",
        h("p", {}, "Each point sits at its forecast origin: the close of session t, when the forecast is made."),
        h("p", {}, "The realised value at t is the annualised volatility of daily log returns over the next five sessions, t+1 to t+5. It is only known five sessions later."),
        h("p", {}, "Gaps are genuine: no forecast was stored, or the five-session window runs past the end of the data. Lines are never interpolated or smoothed."))),
    h("div", { class: "span-12" }, tableEl)));

  function zoomRange(s) {
    if (!data || !data.origins.length) return null;
    const o = data.origins;
    const clampStart = s.start ? o.find((d) => d >= s.start) : null;
    const clampEnd = s.end ? [...o].reverse().find((d) => d <= s.end) : null;
    return { start: clampStart || o[0], end: clampEnd || o[o.length - 1] };
  }

  let tb = null; // toolbar element references, rebuilt only when the dataset changes

  function activePreset(s, r) {
    const o = data.origins;
    if (!s.start && !s.end) return "all";
    const p = PRESETS.find((x) => x.n && !s.end && r && o.length - o.indexOf(r.start) === x.n);
    return p ? p.value : null;
  }

  function renderToolbar() {
    const o = data.origins;
    const startInput = h("input", { type: "date", class: "date", id: "fc-start", "aria-label": "Range start", min: o[0], max: o[o.length - 1], "data-testid": "range-start" });
    const endInput = h("input", { type: "date", class: "date", id: "fc-end", "aria-label": "Range end", min: o[0], max: o[o.length - 1], "data-testid": "range-end" });
    const apply = () => {
      let a = startInput.value || null, b = endInput.value || null;
      if (a && b && a > b) [a, b] = [b, a];
      store.set({ start: a && a > o[0] ? a : null, end: b && b < o[o.length - 1] ? b : null });
    };
    startInput.addEventListener("change", apply);
    endInput.addEventListener("change", apply);
    const chips = PRIMARY.map((m) => h("button", {
      type: "button", class: "chip", "data-model": m, "aria-pressed": "true",
      onClick: () => {
        const cur = store.get().models;
        const next = cur.includes(m) ? cur.filter((x) => x !== m) : PRIMARY.filter((x) => cur.includes(x) || x === m);
        if (next.length) store.set({ models: next });
      },
    }, key(modelColour(m), lineStyle(m)), h("span", { class: "label", text: label(m) })));
    const presets = PRESETS.map((p) => h("button", {
      type: "button", "data-value": p.value, "aria-pressed": "false", text: p.label,
      onClick: () => store.set({ start: p.n && o.length > p.n ? o[o.length - p.n] : null, end: null }),
    }));
    const count = h("span", { class: "muted small num", "data-testid": "range-count" });
    const scales = [["linear", "Linear"], ["log", "Log"]].map(([v, t]) => h("button", {
      type: "button", "data-value": v, "aria-pressed": "false", text: t,
      title: v === "log" ? "Logarithmic volatility axis: equal distances are equal ratios. No observation is removed." : "Linear volatility axis (default)",
      onClick: () => store.set({ scale: v }, { replace: true }),
    }));
    tb = { startInput, endInput, chips, presets, count, scales };
    toolbar.replaceChildren(
      h("div", { class: "fc-row" },
        h("span", { class: "control-label", text: "Models" }),
        h("span", { class: "legend-static" }, key(modelColour("realised")), "Realised"),
        h("div", { class: "chips", role: "group", "aria-label": "Models shown", "data-testid": "model-chips" }, chips)),
      h("div", { class: "fc-row" },
        h("span", { class: "control-label", text: "Range" }),
        h("div", { class: "seg", role: "group", "aria-label": "Range preset", "data-testid": "range-presets" }, presets),
        h("label", { class: "control-label", for: "fc-start", text: "From" }), startInput,
        h("label", { class: "control-label", for: "fc-end", text: "to" }), endInput,
        count,
        h("span", { class: "fc-push" }),
        h("span", { class: "control-label", text: "Scale" }),
        h("div", { class: "seg", role: "group", "aria-label": "Volatility axis scale", "data-testid": "scale" }, scales)),
    );
  }

  function updateToolbar(s) {
    if (!tb) return;
    const r = zoomRange(s);
    const o = data.origins;
    tb.startInput.value = r.start;
    tb.endInput.value = r.end;
    tb.count.textContent = `${fmt.count(o.indexOf(r.end) - o.indexOf(r.start) + 1)} origins`;
    const ap = activePreset(s, r);
    tb.presets.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === ap)));
    tb.chips.forEach((b) => {
      const on = s.models.includes(b.dataset.model);
      b.setAttribute("aria-pressed", String(on));
      b.title = `${on ? "Hide" : "Show"} ${technical(b.dataset.model)}`;
    });
    tb.scales.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === s.scale)));
  }

  function drawChart(s) {
    if (!data) return;
    if (!data.origins.length) {
      if (chart) { chart.dispose(); chart = null; }
      chartEl.replaceChildren(empty("No stored forecasts", `Nothing is stored for ${s.asset} in experiment ${s.experiment} for this period.`));
      return;
    }
    if (!chart) {
      chartEl.replaceChildren();
      chart = mount(chartEl);
      chart.chart.on("datazoom", onZoom);
    }
    const r = zoomRange(s);
    chart.chart.setOption(option(data, {
      models: PRIMARY.filter((m) => s.models.includes(m)),
      errorPanel: true,
      zoom: r,
      scale: s.scale,
      description: `Realised and forecast annualised volatility for ${s.asset}, experiment ${s.experiment}, ${s.period} period, ${r.start} to ${r.end}, with forecast minus realised below.`,
    }), { notMerge: true });
  }

  function onZoom() {
    clearTimeout(zoomTimer);
    zoomTimer = setTimeout(() => {
      if (!chart || !data) return;
      const dz = chart.chart.getOption().dataZoom[0];
      const o = data.origins;
      const a = o[Math.max(0, Math.round(dz.startValue))];
      const b = o[Math.min(o.length - 1, Math.round(dz.endValue))];
      store.set({ start: a === o[0] ? null : a, end: b === o[o.length - 1] ? null : b }, { replace: true });
    }, 180);
  }

  function syncZoom(s) {
    if (!chart || !data) return;
    const r = zoomRange(s);
    const o = data.origins;
    const dz = chart.chart.getOption().dataZoom[0];
    const si = o.indexOf(r.start), ei = o.indexOf(r.end);
    if (Math.round(dz.startValue) !== si || Math.round(dz.endValue) !== ei) {
      chart.chart.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, startValue: si, endValue: ei });
      chart.chart.dispatchAction({ type: "dataZoom", dataZoomIndex: 1, startValue: si, endValue: ei });
    }
  }

  function renderFoot(s) {
    if (!data) return;
    const n = data.origins.length;
    const beyond = data.realised.filter((v) => v === null || v === undefined).length;
    chartFoot.replaceChildren(
      h("span", {}, `Annualised volatility in percent${s.scale === "log" ? " on a logarithmic axis" : ""}; the axis rescales to the visible range and no observation is dropped. Lower panel: forecast minus realised, in volatility points (linear). Drag to pan; hold Shift and scroll to zoom; the slider sets the range. ${fmt.count(n)} origins`),
      beyond ? h("span", {}, `; ${fmt.count(beyond)} have no realised value (the five-session window is incomplete or runs past the data end).`) : ".",
    );
  }

  function renderCoverage(s) {
    const o = data.origins;
    const list = PRIMARY.map((m) => {
      const rs = rows[m] || [];
      const withF = rs.filter((r) => r.volatility_annualised !== null && r.volatility_annualised !== undefined);
      const scored = rs.filter((r) => r.target_status === "ok" && r.volatility_annualised !== null).length;
      return {
        model: m,
        forecasts: withF.length,
        missing: o.length - withF.length,
        scored,
        first: withF.length ? withF[0].origin : null,
        last: withF.length ? withF[withF.length - 1].origin : null,
      };
    });
    coverageEl.replaceChildren(dataTable([
      { key: "model", label: "Model", render: (r) => modelCell(r.model) },
      { key: "forecasts", label: "Forecasts stored", numeric: true, format: fmt.count },
      { key: "missing", label: "Origins without forecast", numeric: true, format: fmt.count, title: "Origins on the asset's calendar for which this model stored no forecast" },
      { key: "scored", label: "With realised target", numeric: true, format: fmt.count },
      { key: "first", label: "First origin", numeric: true, format: fmt.date },
      { key: "last", label: "Last origin", numeric: true, format: fmt.date },
    ], { rows: list, caption: "Forecast coverage", testid: "table-coverage" }));
  }

  function renderTable(s) {
    const r = zoomRange(s);
    const o = data.origins;
    const si = o.indexOf(r.start), ei = o.indexOf(r.end);
    const models = PRIMARY.filter((m) => s.models.includes(m));
    const idx = [];
    for (let i = si; i <= ei && idx.length < TABLE_MAX; i++) idx.push(i);
    const list = idx.map((i) => ({ origin: o[i], end: data.targetEnd[i], realised: data.realised[i], ...Object.fromEntries(models.map((m) => [m, data.forecast[m][i]])) }));
    tableEl.replaceChildren(h("details", { class: "ids", "data-testid": "fc-table" },
      h("summary", { text: `Values for the selected range (${ei - si + 1 > TABLE_MAX ? `first ${TABLE_MAX} of ${fmt.count(ei - si + 1)}` : fmt.count(ei - si + 1)} origins)` }),
      h("div", { class: "panel" }, dataTable([
        { key: "origin", label: "Origin", format: fmt.date },
        { key: "end", label: "Window end", format: fmt.date },
        { key: "realised", label: "Realised", numeric: true, format: (v) => fmt.vol(v, 2) },
        ...models.map((m) => ({ key: m, label: label(m), title: m, numeric: true, format: (v) => fmt.vol(v, 2) })),
      ], { rows: list, caption: "Forecast values for the selected range" }))));
  }

  function renderMetrics(s, my) {
    metricsEl.replaceChildren(loading(5));
    endpoints.metrics(s.period, s.experiment, s.asset)
      .then((m) => {
        if (my !== seq) return;
        const list = PRIMARY.map((model) => {
          const r = m.metrics.find((x) => x.model === model && x.ticker === s.asset);
          const dm = m.dm.find((x) => x.family === "primary" && x.loss === "qlike" && x.method === "ewc" && x.scope === s.asset && x.model_a === model && x.model_b === "xgb_full");
          return r ? { model, n: r.n, qlike: r.qlike, mse: r.mse_var, rmse: r.rmse_vol, mae: r.mae_vol, rank: r.qlike_rank, p: dm ? dm.p_holm : null } : null;
        }).filter(Boolean);
        if (!list.length) { metricsEl.replaceChildren(empty("No metrics", `No evaluation rows for ${s.asset}.`)); return; }
        const best = Math.min(...list.map((r) => r.qlike));
        metricsEl.replaceChildren(dataTable([
          { key: "model", label: "Model", render: (r) => modelCell(r.model) },
          { key: "n", label: "Origins", numeric: true, format: fmt.count },
          { key: "qlike", label: "QLIKE", numeric: true, format: fmt.loss },
          { key: "rank", label: "Rank (of 10)", numeric: true, title: "QLIKE rank among all ten evaluated models" },
          { key: "mse", label: "Variance MSE", numeric: true, format: fmt.loss },
          { key: "rmse", label: "RMSE (vol)", numeric: true, format: (v) => fmt.pct(v, 2) },
          { key: "mae", label: "MAE (vol)", numeric: true, format: (v) => fmt.pct(v, 2) },
          { key: "p", label: "Holm p vs XGBoost", numeric: true, format: (v, r) => (r.model === "xgb_full" ? "reference" : fmt.p(v)), title: "EWC Diebold–Mariano on QLIKE, Holm within the primary family for this asset" },
        ], { rows: list, sort: { key: "qlike", dir: "asc" }, caption: `Accuracy metrics for ${s.asset}`, rowClass: (r) => (r.qlike === best ? "emph" : null), testid: "table-metrics" }),
        h("div", { class: "panel-foot", text: "QLIKE and variance MSE rank models; RMSE and MAE are on volatility and are not ranked. A Holm p above 0.05 means the difference is not significant, not that the models are equally accurate." }));
      })
      .catch((e) => { if (my === seq) { const msg = error(e, () => renderMetrics(s, my)); if (msg) metricsEl.replaceChildren(msg); } });
  }

  function load(s) {
    const my = ++seq;
    datasetKey = `${s.period}|${s.experiment}|${s.asset}`;
    data = null;
    tb = null;
    if (chart) { chart.dispose(); chart = null; }
    titleSub.textContent = `${s.asset} · experiment ${s.experiment} · ${s.period} · annualised`;
    toolbar.replaceChildren(loading(1));
    chartEl.replaceChildren(loading(0, 480));
    chartFoot.replaceChildren();
    coverageEl.replaceChildren(loading(5));
    tableEl.replaceChildren();
    renderMetrics(s, my);
    const retry = () => load(store.get());
    Promise.all(PRIMARY.map((m) => endpoints.forecasts(s.period, s.experiment, s.asset, m)))
      .then((rs) => {
        if (my !== seq) return;
        rows = Object.fromEntries(PRIMARY.map((m, i) => [m, rs[i].items]));
        data = align(rows);
        const cur = store.get();
        if (data.origins.length) { renderToolbar(); updateToolbar(cur); } else toolbar.replaceChildren();
        drawChart(cur);
        renderFoot(cur);
        if (data.origins.length) { renderCoverage(cur); renderTable(cur); } else coverageEl.replaceChildren(empty("No stored forecasts", ""));
      })
      .catch((e) => {
        if (my !== seq) return;
        const msg = error(e, retry);
        toolbar.replaceChildren();
        if (msg) chartEl.replaceChildren(msg);
        coverageEl.replaceChildren();
      });
  }

  return {
    update(s, changed) {
      const k = `${s.period}|${s.experiment}|${s.asset}`;
      if (k !== datasetKey || changed.includes("view")) { load(s); return; }
      if (!data) return;
      if (changed.includes("models") || changed.includes("scale")) { drawChart(s); renderFoot(s); }
      else if (changed.includes("start") || changed.includes("end")) syncZoom(s);
      if (changed.some((c) => ["models", "start", "end", "scale"].includes(c))) updateToolbar(s);
      if (changed.some((c) => ["models", "start", "end"].includes(c))) renderTable(s);
    },
    destroy() {
      clearTimeout(zoomTimer);
      if (chart) chart.dispose();
    },
  };
}
