// Linked strategy panels: NAV, drawdown, rolling 66-session realised volatility with the
// target line, and held exposure. One ECharts instance, one shared date axis, one zoom and a
// linked crosshair. Every plotted value is a stored session row (/backtest/returns); drawdown
// is drawn below zero (it is stored as a positive fraction). Gaps are never bridged.
import { modelColour, lineStyle, label } from "../models.js";
import { fmt } from "../format.js";
import { theme, axisCommon } from "./theme.js";

/** Align session rows by date. Returns {dates, by: {series: {field: [v|null]}}}. */
export function alignSessions(rows, series, fields) {
  const dates = [...new Set(rows.map((r) => r.date))].sort();
  const index = new Map(dates.map((d, i) => [d, i]));
  const by = {};
  for (const s of series) {
    by[s] = Object.fromEntries(fields.map((f) => [f, new Array(dates.length).fill(null)]));
  }
  for (const r of rows) {
    const b = by[r.series];
    if (!b) continue;
    const i = index.get(r.date);
    for (const f of fields) b[f][i] = r[f] ?? null;
  }
  return { dates, by };
}

const PANELS = [
  { key: "nav", title: "Net asset value (start = 1)", fmt: (v) => v.toFixed(2), tip: (v) => v.toFixed(3) },
  { key: "drawdown", title: "Drawdown", sign: -1, fmt: (v) => `${Math.round(v * 100)}%`, tip: (v) => fmt.pct(-v, 1) },
  { key: "rolling_vol_66", title: "Realised volatility, 66 sessions", fmt: (v) => `${Math.round(v * 100)}%`, tip: (v) => fmt.pct(v, 1) },
  { key: "weight", title: "Held exposure", fmt: (v) => `${Math.round(v * 100)}%`, tip: (v) => fmt.pct(v, 0) },
];

function tooltip(d, series, i) {
  const head = `<div class="tt-head">${d.dates[i]}</div><div class="tt-sub">Values at the close; exposure is the weight held during the session</div>`;
  const rows = series.map((s) => {
    const b = d.by[s];
    const cells = PANELS.map((p) => {
      const v = b[p.key][i];
      return `<td class="n">${v === null ? "–" : p.tip(v)}</td>`;
    }).join("");
    return `<tr><td><span class="tt-key" style="border-color:${modelColour(s)};border-top-style:${lineStyle(s)}"></span>${label(s)}</td>${cells}</tr>`;
  });
  return `<div class="tt tt-wide">${head}<table><tr class="tt-real"><td></td><td class="n muted">NAV</td><td class="n muted">DD</td><td class="n muted">Vol 66</td><td class="n muted">Exp.</td></tr>${rows.join("")}</table></div>`;
}

/**
 * opts: {series (ordered), target (decimal or null), zoom: {start, end}, description, height}
 */
export function option(d, opts) {
  const t = theme();
  const ax = axisCommon(t);
  const H = opts.height || 760;
  const top = 26;
  const bottom = 56;
  const gap = 34;
  const weights = [0.34, 0.2, 0.24, 0.22];
  const usable = H - top - bottom - gap * (PANELS.length - 1);
  let y = top;
  const grids = weights.map((w) => {
    const g = { left: 64, right: 24, top: y, height: Math.round(usable * w) };
    y += g.height + gap;
    return g;
  });
  const xAxes = grids.map((_, gi) => ({
    type: "category", gridIndex: gi, data: d.dates, boundaryGap: false, ...ax,
    axisLabel: { ...ax.axisLabel, show: gi === grids.length - 1 },
    axisTick: { ...ax.axisTick, show: gi === grids.length - 1 },
    splitLine: { show: false },
  }));
  const yAxes = PANELS.map((p, gi) => ({
    type: "value", gridIndex: gi, scale: p.key !== "weight", ...ax,
    min: p.key === "weight" ? 0 : undefined,
    max: p.key === "drawdown" ? 0 : undefined,
    name: p.title, nameLocation: "end", nameGap: 8,
    nameTextStyle: { ...ax.nameTextStyle, align: "left", padding: [0, 0, 0, -56], color: t.text, fontWeight: 500 },
    axisLabel: { ...ax.axisLabel, formatter: p.key === "drawdown" ? (v) => (v === 0 ? "0%" : `−${Math.abs(Math.round(v * 100))}%`) : p.fmt },
    axisPointer: { label: { formatter: ({ value }) => (p.key === "nav" ? value.toFixed(3) : `${(value * 100).toFixed(1)}%`) } },
    splitNumber: p.key === "nav" ? 4 : 3,
  }));
  const series = [];
  PANELS.forEach((p, gi) => {
    for (const s of opts.series) {
      const raw = d.by[s][p.key];
      series.push({
        name: label(s), id: `${p.key}-${s}`, type: "line", xAxisIndex: gi, yAxisIndex: gi,
        data: p.sign ? raw.map((v) => (v === null ? null : -v)) : raw,
        showSymbol: false, connectNulls: false, smooth: false, sampling: undefined,
        lineStyle: { width: s === "buy_hold" ? 1.4 : 1.5, color: modelColour(s), type: lineStyle(s), opacity: s.startsWith("const_") ? 0.75 : 1 },
        itemStyle: { color: modelColour(s) }, emphasis: { disabled: true },
      });
    }
  });
  if (opts.target) {
    series.push({
      name: "target", id: "target", type: "line", xAxisIndex: 2, yAxisIndex: 2, data: [], silent: true,
      markLine: {
        symbol: "none", silent: true,
        label: { show: true, position: "insideEndTop", color: t.text, fontSize: 12, fontFamily: t.font, formatter: `Target ${Math.round(opts.target * 100)}%` },
        lineStyle: { color: t.text, width: 1, type: [6, 4], opacity: 0.8 },
        data: [{ yAxis: opts.target }],
      },
    });
  }
  const xIdx = grids.map((_, i) => i);
  const val = (iso, fb) => (iso && d.dates.includes(iso) ? iso : fb);
  const startValue = val(opts.zoom && opts.zoom.start, d.dates[0]);
  const endValue = val(opts.zoom && opts.zoom.end, d.dates[d.dates.length - 1]);
  return {
    animation: false,
    backgroundColor: "transparent",
    textStyle: { fontFamily: t.font },
    aria: { enabled: true, label: { description: opts.description } },
    grid: grids,
    xAxis: xAxes,
    yAxis: yAxes,
    axisPointer: { link: [{ xAxisIndex: "all" }], label: { backgroundColor: t.raised, color: t.text, fontFamily: t.font, fontSize: 12, borderColor: t.border, borderWidth: 1 } },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.muted, type: "dashed", width: 1 } },
      backgroundColor: t.raised, borderColor: t.border, borderWidth: 1, padding: [10, 12],
      textStyle: { color: t.text, fontSize: 13, fontFamily: t.font },
      extraCssText: "box-shadow:none;border-radius:6px;", confine: true,
      formatter: (ps) => (ps && ps.length ? tooltip(d, opts.series, ps[0].dataIndex) : ""),
    },
    dataZoom: [
      { type: "inside", xAxisIndex: xIdx, filterMode: "weakFilter", startValue, endValue, zoomOnMouseWheel: "shift", moveOnMouseWheel: false },
      {
        type: "slider", xAxisIndex: xIdx, filterMode: "weakFilter", startValue, endValue,
        height: 22, bottom: 12, borderColor: t.border, backgroundColor: "transparent",
        fillerColor: "rgba(91,155,213,0.14)", handleStyle: { color: t.raised, borderColor: t.muted },
        moveHandleStyle: { color: t.border }, dataBackground: { lineStyle: { color: t.muted, opacity: 0.5 }, areaStyle: { opacity: 0 } },
        selectedDataBackground: { lineStyle: { color: t.text, opacity: 0.6 }, areaStyle: { opacity: 0 } },
        textStyle: { color: t.muted, fontSize: 12, fontFamily: t.font }, labelFormatter: (_, v) => v,
      },
    ],
    series,
  };
}
