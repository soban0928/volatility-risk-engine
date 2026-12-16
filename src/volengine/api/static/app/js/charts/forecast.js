// Actual against forecast volatility. x is the forecast origin (close of session t). The
// realised value plotted at t is measured over sessions t+1 ... t+5 (docs/API.md section 5).
// Missing values stay gaps: no smoothing, no interpolation, no sampling.
import { modelColour, lineStyle, label } from "../models.js";
import { fmt, weekday } from "../format.js";
import { theme, axisCommon } from "./theme.js";

/**
 * Align stored rows by origin. rowsByModel: {model: [forecast rows]}.
 * Returns {origins, realised, targetEnd, forecast: {model: [v|null]}, status: [..]}.
 * Realised values are the stored targets (identical across models for an origin).
 */
export function align(rowsByModel) {
  const origins = [...new Set(Object.values(rowsByModel).flat().map((r) => r.origin))].sort();
  const index = new Map(origins.map((d, i) => [d, i]));
  const realised = new Array(origins.length).fill(null);
  const targetEnd = new Array(origins.length).fill(null);
  const status = new Array(origins.length).fill(null);
  const forecast = {};
  for (const [m, rows] of Object.entries(rowsByModel)) {
    const arr = new Array(origins.length).fill(null);
    for (const r of rows) {
      const i = index.get(r.origin);
      arr[i] = r.volatility_annualised ?? null;
      if (realised[i] === null && r.realised_volatility_annualised !== null && r.realised_volatility_annualised !== undefined) {
        realised[i] = r.realised_volatility_annualised;
      }
      if (!targetEnd[i] && r.target_end_date) targetEnd[i] = r.target_end_date;
      if (!status[i]) status[i] = r.target_status;
    }
    forecast[m] = arr;
  }
  return { origins, realised, targetEnd, status, forecast };
}

function tooltip(d, models, i) {
  const origin = d.origins[i];
  const next = d.origins[i + 1];
  const span = d.targetEnd[i]
    ? `${next ? next : "next session"} → ${d.targetEnd[i]}`
    : "not observable: the five sessions extend beyond the data";
  const real = d.realised[i];
  const rows = models.map((m) => {
    const v = d.forecast[m][i];
    const err = v !== null && real !== null ? v - real : null;
    return `<tr><td><span class="tt-key" style="border-color:${modelColour(m)};border-top-style:${lineStyle(m)}"></span>${label(m)}</td>` +
      `<td class="n">${v === null ? "no forecast" : fmt.vol(v)}</td><td class="n muted">${err === null ? "" : fmt.volPts(err)}</td></tr>`;
  });
  return `<div class="tt"><div class="tt-head">Origin ${origin} <span class="muted">${weekday(origin)} close</span></div>` +
    `<div class="tt-sub">Realised over ${span}</div><table>` +
    `<tr class="tt-real"><td><span class="tt-key" style="border-color:var(--m-realised)"></span>Realised</td><td class="n">${real === null ? "–" : fmt.vol(real)}</td><td class="n muted">error</td></tr>` +
    rows.join("") + "</table></div>";
}

/**
 * Build the chart option.
 * opts: {models (visible, ordered), errorPanel (bool), zoom: {start, end} (ISO or null), height}
 */
export function option(d, opts) {
  const t = theme();
  const ax = axisCommon(t);
  const models = opts.models;
  const withErr = opts.errorPanel;
  const top = 16;
  const grids = withErr
    ? [{ left: 64, right: 24, top, bottom: "38%" }, { left: 64, right: 24, top: "68%", bottom: 64 }]
    : [{ left: 56, right: 20, top, bottom: opts.slider === false ? 32 : 64 }];
  const xAxes = grids.map((_, gi) => ({
    type: "category",
    gridIndex: gi,
    data: d.origins,
    boundaryGap: false,
    ...ax,
    axisLabel: { ...ax.axisLabel, show: gi === grids.length - 1 },
    axisTick: { ...ax.axisTick, show: gi === grids.length - 1 },
    splitLine: { show: false },
  }));
  const log = opts.scale === "log";
  const yAxes = [
    {
      type: log ? "log" : "value", gridIndex: 0, ...(log ? { logBase: 10 } : { scale: true }), ...ax,
      name: log ? "Annualised volatility (log scale)" : "Annualised volatility", nameLocation: "middle", nameGap: 44,
      axisLabel: { ...ax.axisLabel, formatter: (v) => `${+(v * 100).toPrecision(2)}%` },
      axisPointer: { label: { formatter: ({ value }) => `${(value * 100).toFixed(1)}%` } },
    },
  ];
  if (withErr) {
    yAxes.push({
      type: "value", gridIndex: 1, ...ax,
      name: "Forecast − realised", nameLocation: "middle", nameGap: 44,
      axisLabel: { ...ax.axisLabel, formatter: (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v * 100))}` },
      axisPointer: { label: { formatter: ({ value }) => `${value >= 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(1)} pts` } },
    });
  }
  const series = [
    {
      name: "Realised", id: "realised", type: "line", xAxisIndex: 0, yAxisIndex: 0, data: d.realised,
      showSymbol: false, connectNulls: false, smooth: false, z: 3,
      lineStyle: { width: 1.25, color: t.text, opacity: 0.9 }, itemStyle: { color: t.text },
      emphasis: { disabled: true },
    },
    ...models.map((m) => ({
      name: label(m), id: `f-${m}`, type: "line", xAxisIndex: 0, yAxisIndex: 0, data: d.forecast[m],
      showSymbol: false, connectNulls: false, smooth: false, z: 4,
      lineStyle: { width: 1.6, color: modelColour(m), type: lineStyle(m) }, itemStyle: { color: modelColour(m) },
      emphasis: { disabled: true },
    })),
  ];
  if (withErr) {
    for (const m of models) {
      series.push({
        name: `${label(m)} error`, id: `e-${m}`, type: "line", xAxisIndex: 1, yAxisIndex: 1,
        data: d.forecast[m].map((v, i) => (v === null || d.realised[i] === null ? null : v - d.realised[i])),
        showSymbol: false, connectNulls: false, smooth: false,
        lineStyle: { width: 1, color: modelColour(m), type: lineStyle(m), opacity: 0.85 },
        itemStyle: { color: modelColour(m) }, emphasis: { disabled: true },
      });
    }
    series.push({
      name: "zero", type: "line", xAxisIndex: 1, yAxisIndex: 1, data: [], silent: true,
      markLine: { symbol: "none", silent: true, label: { show: false }, lineStyle: { color: t.muted, width: 1, type: "solid" }, data: [{ yAxis: 0 }] },
    });
  }
  const xIdx = grids.map((_, i) => i);
  const zoomVal = (iso, fallback) => (iso && d.origins.includes(iso) ? iso : fallback);
  const startValue = zoomVal(opts.zoom && opts.zoom.start, d.origins[0]);
  const endValue = zoomVal(opts.zoom && opts.zoom.end, d.origins[d.origins.length - 1]);
  const dataZoom = [{ type: "inside", xAxisIndex: xIdx, filterMode: "weakFilter", startValue, endValue, zoomOnMouseWheel: "shift", moveOnMouseWheel: false, moveOnMouseMove: true }];
  if (opts.slider !== false) {
    dataZoom.push({
      type: "slider", xAxisIndex: xIdx, filterMode: "weakFilter", startValue, endValue,
      height: 24, bottom: 14, borderColor: t.border, backgroundColor: "transparent",
      fillerColor: "rgba(91,155,213,0.14)", handleStyle: { color: t.raised, borderColor: t.muted },
      moveHandleStyle: { color: t.border }, dataBackground: { lineStyle: { color: t.muted, opacity: 0.5 }, areaStyle: { opacity: 0 } },
      selectedDataBackground: { lineStyle: { color: t.text, opacity: 0.6 }, areaStyle: { opacity: 0 } },
      textStyle: { color: t.muted, fontSize: 12, fontFamily: t.font }, labelFormatter: (_, v) => v,
    });
  }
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
      axisPointer: { type: "cross", lineStyle: { color: t.muted, type: "dashed", width: 1 }, crossStyle: { color: t.muted, type: "dashed", width: 1 } },
      backgroundColor: t.raised, borderColor: t.border, borderWidth: 1, padding: [10, 12],
      textStyle: { color: t.text, fontSize: 13, fontFamily: t.font },
      extraCssText: "box-shadow:none;border-radius:6px;",
      confine: true,
      formatter: (ps) => (ps && ps.length ? tooltip(d, models, ps[0].dataIndex) : ""),
    },
    dataZoom,
    series,
  };
}
