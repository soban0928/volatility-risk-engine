// Backtesting: volatility targeting on the market asset. Linked NAV, drawdown, rolling
// volatility (with the stored target) and exposure; strategy statistics with costs and
// financing; paired Sharpe-difference intervals; the constant-exposure attribution and the
// crisis windows. Values are stored artifact rows; the page computes no statistic.
import { h, key } from "../components/dom.js";
import { section, context, claim, metricStrip } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { loading, empty, error, fill } from "../components/states.js";
import { ciGlyph } from "../components/glyphs.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, label, technical, modelCell, modelColour, lineStyle } from "../models.js";
import { viewKey } from "../state.js";
import { mount } from "../charts/theme.js";
import { alignSessions, option } from "../charts/backtest.js";

const FIELDS = ["nav", "drawdown", "rolling_vol_66", "weight"];
// Stored notes name series by technical id; show display names in prose.
const named = (text) => text.replace(/\b(xgb_full|har|garch|ewma|rw|buy_hold|buy-and-hold)\b/g, (m) => (m === "buy-and-hold" ? "buy & hold" : label(m)));

export function create(root, { store, market, demo }) {
  const rateName = demo ? "the synthetic short rate" : "the T-bill rate";
  let chart = null;
  let data = null;
  let datasetKey = null;
  let seq = 0;
  let summary = null;
  let zoomTimer = null;

  const leadEl = h("div");
  const toolbar = h("div", { class: "fc-toolbar" });
  const chartEl = h("div", { class: "chart bt-chart", "data-testid": "backtest-chart" });
  const chartFoot = h("div", { class: "panel-foot" });
  const statsEl = h("div", { class: "panel" });
  const constEl = h("div", { class: "panel" });
  const costEl = h("div", { class: "panel" });
  const windowsEl = h("div");
  const convEl = h("div");
  const sub = h("span", { class: "sub" });

  root.replaceChildren(h("div", { class: "grid", "data-testid": "backtesting" },
    h("div", { class: "span-12" }, leadEl),
    h("section", { class: "section span-12", "aria-labelledby": "bt-h" },
      h("div", { class: "section-head" }, h("h2", { id: "bt-h", text: "Strategy paths" }), sub),
      h("div", { class: "panel" }, toolbar, h("div", { class: "fc-chart-wrap" }, chartEl), chartFoot)),
    section({ title: "Strategy statistics", sub: "full period, net of costs and financing; not recomputed for a zoomed range", span: 12, testid: "bt-stats" }, statsEl),
    section({ title: "Costs and financing", sub: "full period", span: 12, testid: "bt-costs" }, costEl),
    section({ title: "Risk reduction and return", sub: "each strategy against its own constant exposure", span: 12, testid: "bt-const" }, constEl),
    h("div", { class: "span-8" }, windowsEl),
    h("div", { class: "span-4 side" },
      context("Why constant exposure",
        h("p", {}, "Any average exposure below one lowers volatility and drawdowns against buy & hold. The constant-exposure benchmark holds each strategy's own mean weight every day, with the same costs and financing."),
        h("p", {}, "The difference between a strategy and its constant exposure is the effect of timing the exposure. The mean weight is known only after the fact, so this is an attribution benchmark, not an investable rule.")), convEl),
  ));

  function renderToolbar(s) {
    const chips = PRIMARY.map((m) => h("button", {
      type: "button", class: "chip", "data-model": m, "aria-pressed": String(s.models.includes(m)), title: technical(m),
      onClick: () => {
        const cur = store.get().models;
        const next = cur.includes(m) ? cur.filter((x) => x !== m) : PRIMARY.filter((x) => cur.includes(x) || x === m);
        if (next.length) store.set({ models: next });
      },
    }, key(modelColour(m), lineStyle(m)), h("span", { class: "label", text: label(m) })));
    const consts = h("button", {
      type: "button", class: "chip", "aria-pressed": String(s.consts), "data-testid": "toggle-consts",
      title: "Add each shown strategy's constant-exposure benchmark (dotted)",
      onClick: () => store.set({ consts: !store.get().consts }),
    }, key(cssMuted(), "dotted"), h("span", { class: "label", text: "Constant exposure" }));
    toolbar.replaceChildren(h("div", { class: "fc-row" },
      h("span", { class: "control-label", text: "Strategies" }),
      h("span", { class: "legend-static", title: "buy_hold — always shown" }, key(modelColour("buy_hold"), "dotted"), label("buy_hold")),
      h("div", { class: "chips", role: "group", "aria-label": "Strategies shown", "data-testid": "strategy-chips" }, chips),
      h("span", { class: "fc-push" }),
      h("div", { class: "chips" }, consts)));
  }

  const cssMuted = () => getComputedStyle(document.documentElement).getPropertyValue("--text-muted").trim();

  const shown = (s) => [...PRIMARY.filter((m) => s.models.includes(m)), "buy_hold", ...(s.consts ? PRIMARY.filter((m) => s.models.includes(m)).map((m) => `const_${m}`) : [])];

  function drawChart(s) {
    if (!data) return;
    if (!data.dates.length) { chartEl.replaceChildren(empty("No sessions", "The backtest artifact has no sessions for this view.")); return; }
    if (!chart) {
      chartEl.replaceChildren();
      chart = mount(chartEl);
      chart.chart.on("datazoom", onZoom);
    }
    const series = shown(s);
    chart.chart.setOption(option(data, {
      series,
      target: summary && summary.strategy ? summary.strategy.target_vol : null,
      zoom: { start: s.start, end: s.end },
      height: chartEl.clientHeight || 760,
      description: `Net asset value, drawdown, 66-session realised volatility and held exposure of ${series.map(label).join(", ")}, ${s.period} period, view ${viewKey(s)}.`,
    }), { notMerge: true });
  }

  function onZoom() {
    clearTimeout(zoomTimer);
    zoomTimer = setTimeout(() => {
      if (!chart || !data) return;
      const dz = chart.chart.getOption().dataZoom[0];
      const o = data.dates;
      const a = o[Math.max(0, Math.round(dz.startValue))];
      const b = o[Math.min(o.length - 1, Math.round(dz.endValue))];
      store.set({ start: a === o[0] ? null : a, end: b === o[o.length - 1] ? null : b }, { replace: true });
    }, 180);
  }

  function syncZoom(s) {
    if (!chart || !data) return;
    const o = data.dates;
    const si = s.start && o.includes(s.start) ? o.indexOf(s.start) : 0;
    const ei = s.end && o.includes(s.end) ? o.indexOf(s.end) : o.length - 1;
    const dz = chart.chart.getOption().dataZoom[0];
    if (Math.round(dz.startValue) !== si || Math.round(dz.endValue) !== ei) {
      chart.chart.dispatchAction({ type: "dataZoom", dataZoomIndex: 0, startValue: si, endValue: ei });
    }
  }

  function renderSummary(s, b, my) {
    if (my !== seq) return;
    const stat = (x) => b.stats.find((r) => r.series === x);
    const boot = (x) => b.bootstrap.find((r) => r.series === x);
    const bh = stat("buy_hold");
    const strat = PRIMARY.map(stat).filter(Boolean);
    if (!strat.length) {
      leadEl.replaceChildren(empty("No strategy statistics", "The backtest artifact stores no statistics for this view."));
      statsEl.replaceChildren(); constEl.replaceChildren(); costEl.replaceChildren();
      return;
    }
    const range = (k, f) => {
      const v = strat.map((r) => r[k]);
      return `${f(Math.min(...v))}–${f(Math.max(...v))}`;
    };
    const target = b.strategy ? b.strategy.target_vol : null;
    if (!bh) leadEl.replaceChildren(empty("Buy & hold not stored", "The comparison with buy & hold needs its stored statistics."));
    else leadEl.replaceChildren(
      claim({
        eyebrow: `${s.period === "holdout" ? "Holdout" : "Development"} period · ${market} · ${viewKey(s) === "B_on_A" ? "experiment B on A's origins" : `experiment ${s.experiment}`}`,
        lead: `${strat.every((r) => r.volatility_ann < bh.volatility_ann && r.max_drawdown < bh.max_drawdown) ? "Volatility targeting lowered risk: the" : "The"} strategies realised volatility of ${range("volatility_ann", (v) => fmt.pct(v, 1))} and maximum drawdowns of ${range("max_drawdown", (v) => fmt.pct(v, 1))}, against ${fmt.pct(bh.volatility_ann, 1)} and ${fmt.pct(bh.max_drawdown, 1)} for buy & hold.`,
        detail: `Return is the other side of the trade-off: CAGR ${range("cagr", (v) => fmt.pct(v, 1))} against ${fmt.pct(bh.cagr, 1)}, Sharpe ${range("sharpe", (v) => fmt.ratio(v, 2))} against ${fmt.ratio(bh.sharpe, 2)}. ${named(b.notes[0])}`,
      }),
      h("div", { class: "panel", style: { marginTop: "16px" } }, metricStrip([
        { label: "Target volatility", value: target === null ? "–" : fmt.pct(target, 0), note: "frozen strategy setting" },
        { label: "Buy & hold volatility", key: key(modelColour("buy_hold"), "dotted"), value: fmt.pct(bh.volatility_ann, 1) },
        { label: "Buy & hold max drawdown", value: fmt.pct(bh.max_drawdown, 1) },
        { label: "Buy & hold Sharpe", value: fmt.ratio(bh.sharpe, 2) },
        { label: "Sessions", value: fmt.count(bh.sessions), note: fmt.range(bh.first_session, bh.last_session) },
      ], "bt-metrics")),
    );

    const rows = ["buy_hold", ...PRIMARY].map((x) => {
      const r = stat(x);
      const bs = boot(x);
      return r ? { ...r, diff: bs ? bs.diff_vs_benchmark : null, lo: bs ? bs.diff_lo : null, hi: bs ? bs.diff_hi : null, slo: bs ? bs.sharpe_lo : null, shi: bs ? bs.sharpe_hi : null } : null;
    }).filter(Boolean);
    const scale = Math.max(0.5, ...rows.flatMap((r) => [Math.abs(r.lo ?? 0), Math.abs(r.hi ?? 0)]));
    statsEl.replaceChildren(dataTable([
      { key: "series", label: "Strategy", render: (r) => modelCell(r.series) },
      { key: "cagr", label: "CAGR", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "volatility_ann", label: "Volatility", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "sharpe", label: "Sharpe", numeric: true, format: (v) => fmt.ratio(v, 2) },
      { key: "max_drawdown", label: "Max drawdown", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "weight_mean", label: "Mean exposure", numeric: true, format: (v) => fmt.pct(v, 0) },
      { key: "diff", label: "Sharpe − buy & hold, 95% CI", sortable: false, render: (r) => (r.series === "buy_hold" ? h("span", { class: "muted", text: "benchmark" }) : h("span", { class: "ci-cell" }, ciGlyph(r.lo, r.hi, r.diff, scale), h("span", { class: "num", text: `${fmt.ratio(r.diff, 2)} [${fmt.ratio(r.lo, 2)}, ${fmt.ratio(r.hi, 2)}]` }))), title: "Paired stationary-bootstrap 95% percentile interval (mean block 21 sessions)" },
    ], { rows, caption: "Strategy statistics", testid: "table-bt-stats" }),
    h("div", { class: "panel-foot", text: `Net of transaction costs, financing and spread. Sharpe uses excess returns over the same cash rate. ${b.notes.slice(1).join(" ")}` }));
    costEl.replaceChildren(dataTable([
      { key: "series", label: "Strategy", render: (r) => modelCell(r.series) },
      { key: "turnover_ann", label: "Turnover / yr", numeric: true, format: (v) => `${fmt.num(v, 1)}×`, title: "Annualised turnover, multiples of NAV" },
      { key: "cost_ann", label: "Costs / yr", numeric: true, format: (v) => fmt.pct(v, 2), title: "Annualised transaction-cost drag" },
      { key: "cash_interest_ann", label: "Cash interest / yr", numeric: true, format: (v) => fmt.pct(v, 2), title: "Interest earned on uninvested cash" },
      { key: "borrow_interest_ann", label: "Borrowing / yr", numeric: true, format: (v) => fmt.pct(v, 2), title: "Interest paid on exposure above 100%" },
      { key: "spread_ann", label: "Spread / yr", numeric: true, format: (v) => fmt.pct(v, 2), title: "Borrowing spread on exposure above 100%" },
    ], { rows, caption: "Costs and financing", testid: "table-bt-costs" }),
    h("div", { class: "panel-foot", text: "Annualised means, as fractions of NAV. Interest and spread enter the gross return; transaction costs are deducted at each rebalance." }));

    const crows = PRIMARY.map((x) => {
      const a = stat(x), c = stat(`const_${x}`);
      return a && c ? { series: x, va: a.volatility_ann, vc: c.volatility_ann, da: a.max_drawdown, dc: c.max_drawdown, ca: a.cagr, cc: c.cagr, sa: a.sharpe, sc: c.sharpe, w: c.weight_mean } : null;
    }).filter(Boolean);
    constEl.replaceChildren(crows.length ? dataTable([
      { key: "series", label: "Strategy", render: (r) => modelCell(r.series) },
      { key: "w", label: "Mean weight", numeric: true, format: (v) => fmt.pct(v, 0) },
      { key: "va", label: "Vol", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "vc", label: "Vol · const", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "da", label: "Max DD", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "dc", label: "Max DD · const", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "ca", label: "CAGR", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "cc", label: "CAGR · const", numeric: true, format: (v) => fmt.pct(v, 1) },
      { key: "sa", label: "Sharpe", numeric: true, format: (v) => fmt.ratio(v, 2) },
      { key: "sc", label: "Sharpe · const", numeric: true, format: (v) => fmt.ratio(v, 2) },
    ], { rows: crows, caption: "Strategies against their constant exposure", testid: "table-bt-const" }) : empty("No constant-exposure rows", ""));

    const win = b.windows.filter((r) => ["buy_hold", ...PRIMARY].includes(r.series));
    windowsEl.replaceChildren(section({ title: demo ? "Configured date windows" : "Crisis and recovery windows", sub: demo ? "calendar ranges taken from the research configuration; no crisis is simulated at these dates" : "windows fixed before results; development period only", testid: "bt-windows" },
      h("div", { class: "panel" }, win.length ? dataTable([
        { key: "window", label: "Window" },
        { key: "series", label: "Strategy", render: (r) => modelCell(r.series) },
        { key: "sessions", label: "Sessions", numeric: true, format: fmt.count },
        { key: "cumulative_return", label: "Return", numeric: true, format: (v) => fmt.spct(v, 1) },
        { key: "volatility_ann", label: "Vol", numeric: true, format: (v) => fmt.pct(v, 1) },
        { key: "max_drawdown", label: "Max DD", numeric: true, format: (v) => fmt.pct(v, 1) },
        { key: "weight_mean", label: "Mean exposure", numeric: true, format: (v) => fmt.pct(v, 0) },
        { key: "minus_buy_hold", label: "− buy & hold", numeric: true, format: (v) => fmt.spct(v, 1), title: "Window return minus buy & hold's" },
      ], { rows: win, caption: "Crisis and recovery windows", testid: "table-bt-windows" })
        : empty(s.period === "holdout" ? "No windows in the holdout" : "No windows stored", s.period === "holdout" ? "The windows were defined on development-period dates; the holdout run has none." : ""))));

    const st = b.strategy;
    convEl.replaceChildren(context("Execution and accounting",
      st ? h("dl", { class: "kv" },
        h("dt", { text: "Asset" }), h("dd", { text: st.asset }),
        h("dt", { text: "Target weight" }), h("dd", { text: `min(${fmt.pct(st.target_vol, 0)} / forecast vol, ${st.max_leverage})` }),
        h("dt", { text: "Execution" }), h("dd", { text: `Signal from the close of t is traded at the close of t+${st.execution_lag} and first earns session t+${st.execution_lag + 1}` }),
        h("dt", { text: "Costs" }), h("dd", { text: `${fmt.bps(st.cost_bps)} per unit of turnover` }),
        h("dt", { text: "Financing" }), h("dd", { text: `Cash earns ${rateName}; borrowing pays it plus ${fmt.bps(st.borrow_spread_bps)}, ${st.day_count}-day year` })) : null,
      h("p", { class: "muted small", style: { marginTop: "10px" } }, "Simple returns, compounded by product. Frozen conventions: ", h("a", { href: "/dashboard/methodology#m-execution", "data-view": "methodology", text: "methodology" }), ".")));
  }

  function load(s) {
    const my = ++seq;
    const view = viewKey(s);
    datasetKey = `${s.period}|${view}`;
    data = null;
    if (chart) { chart.dispose(); chart = null; }
    sub.textContent = `${market} · ${view === "B_on_A" ? "experiment B on A's origins" : `experiment ${view}`} · ${s.period}`;
    renderToolbar(s);
    chartEl.replaceChildren(loading(0, 600));
    chartFoot.replaceChildren();
    leadEl.replaceChildren(loading(3));
    statsEl.replaceChildren(loading(6));
    constEl.replaceChildren(loading(5));
    costEl.replaceChildren(loading(5));
    windowsEl.replaceChildren();
    convEl.replaceChildren();
    const all = [...PRIMARY, "buy_hold", ...PRIMARY.map((m) => `const_${m}`)];
    const retry = () => load(store.get());
    endpoints.backtestSummary(s.period, view)
      .then((b) => { summary = b; renderSummary(store.get(), b, my); if (data) drawChart(store.get()); })
      .catch((e) => { if (my === seq) { const msg = error(e, retry); if (msg) leadEl.replaceChildren(msg); statsEl.replaceChildren(); constEl.replaceChildren(); } });
    endpoints.backtestReturns(s.period, view, all)
      .then((r) => {
        if (my !== seq) return;
        data = alignSessions(r.items, all, FIELDS);
        drawChart(store.get());
        chartFoot.replaceChildren(h("span", {}, `${fmt.count(data.dates.length)} accounting sessions, ${fmt.range(data.dates[0], data.dates[data.dates.length - 1])}. Drawdown is drawn below zero. Rolling volatility needs 66 sessions, so it starts later. Statistics below always cover the full period. Drag the slider, or hold Shift and scroll, to zoom; all four panels move together.`));
      })
      .catch((e) => { if (my === seq) { const msg = error(e, retry); if (msg) chartEl.replaceChildren(msg); } });
  }

  return {
    update(s, changed) {
      const k = `${s.period}|${viewKey(s)}`;
      if (k !== datasetKey || changed.includes("view")) { summary = null; load(s); return; }
      if (changed.includes("models") || changed.includes("consts")) { renderToolbar(s); drawChart(s); }
      else if (changed.includes("start") || changed.includes("end")) syncZoom(s);
    },
    destroy() {
      clearTimeout(zoomTimer);
      if (chart) chart.dispose();
    },
  };
}
