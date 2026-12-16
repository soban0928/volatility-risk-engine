// One-day VaR against observed returns. x is the target session t+1. The VaR is stored as a
// positive loss threshold and drawn at −VaR (the return quantile); breach markers are drawn
// only on rows whose stored `breach` flag is true, never re-derived here.
import { modelColour, label } from "../models.js";
import { fmt } from "../format.js";
import { theme, axisCommon, cssVarSafe } from "./theme.js";

export function option(rows, opts) {
  const t = theme();
  const ax = axisCommon(t);
  const fail = cssVarSafe("--fail", "#ec7a7a");
  const dates = rows.map((r) => r.target);
  const ret = rows.map((r) => (r.asset_return === null ? null : r.asset_return));
  const q = rows.map((r) => (r.var === null ? null : -r.var));
  const breaches = rows.map((r, i) => (r.breach ? [i, r.asset_return] : null)).filter(Boolean);
  const colour = opts.method === "hs" ? t.text : modelColour(opts.model);
  const name = opts.method === "hs" ? "Historical simulation" : label(opts.model);
  const val = (iso, fb) => (iso && dates.includes(iso) ? iso : fb);
  const startValue = val(opts.zoom && opts.zoom.start, dates[0]);
  const endValue = val(opts.zoom && opts.zoom.end, dates[dates.length - 1]);
  const pct = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(Math.abs(v) < 0.1 ? 1 : 0)}%`;
  return {
    animation: false,
    backgroundColor: "transparent",
    textStyle: { fontFamily: t.font },
    aria: { enabled: true, label: { description: opts.description } },
    grid: { left: 64, right: 24, top: 20, bottom: 64 },
    xAxis: { type: "category", data: dates, boundaryGap: true, ...ax, splitLine: { show: false } },
    yAxis: {
      type: "value", scale: true, ...ax,
      name: "One-day return", nameLocation: "middle", nameGap: 46,
      axisLabel: { ...ax.axisLabel, formatter: pct },
      axisPointer: { label: { formatter: ({ value }) => fmt.spct(value, 2) } },
    },
    axisPointer: { label: { backgroundColor: t.raised, color: t.text, fontFamily: t.font, fontSize: 12, borderColor: t.border, borderWidth: 1 } },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: t.muted, type: "dashed", width: 1 } },
      backgroundColor: t.raised, borderColor: t.border, borderWidth: 1, padding: [10, 12],
      textStyle: { color: t.text, fontSize: 13, fontFamily: t.font },
      extraCssText: "box-shadow:none;border-radius:6px;", confine: true,
      formatter: (ps) => {
        if (!ps || !ps.length) return "";
        const r = rows[ps[0].dataIndex];
        return `<div class="tt"><div class="tt-head">Session ${r.target}</div><div class="tt-sub">Formed at the close of ${r.origin} · ${fmt.count(r.n_residuals)} residuals</div><table>` +
          `<tr><td>Return</td><td class="n">${fmt.spct(r.asset_return, 2)}</td></tr>` +
          `<tr><td>VaR (loss threshold)</td><td class="n">${fmt.pct(r.var, 2)}</td></tr>` +
          `<tr><td>Breach</td><td class="n">${r.breach ? "yes: return below −VaR" : "no"}</td></tr></table></div>`;
      },
    },
    dataZoom: [
      { type: "inside", filterMode: "weakFilter", startValue, endValue, zoomOnMouseWheel: "shift", moveOnMouseWheel: false },
      {
        type: "slider", filterMode: "weakFilter", startValue, endValue, height: 22, bottom: 12,
        borderColor: t.border, backgroundColor: "transparent", fillerColor: "rgba(91,155,213,0.14)",
        handleStyle: { color: t.raised, borderColor: t.muted }, moveHandleStyle: { color: t.border },
        dataBackground: { lineStyle: { color: t.muted, opacity: 0.5 }, areaStyle: { opacity: 0 } },
        selectedDataBackground: { lineStyle: { color: t.text, opacity: 0.6 }, areaStyle: { opacity: 0 } },
        textStyle: { color: t.muted, fontSize: 12, fontFamily: t.font }, labelFormatter: (_, v) => v,
      },
    ],
    series: [
      {
        name: "Return", id: "returns", type: "bar", data: ret, barMaxWidth: 3, large: true,
        itemStyle: { color: t.muted, opacity: 0.75 }, emphasis: { disabled: true },
      },
      {
        name: `−VaR · ${name}`, id: "var", type: "line", data: q, showSymbol: false, connectNulls: false, smooth: false, step: false,
        lineStyle: { width: 1.5, color: colour }, itemStyle: { color: colour }, emphasis: { disabled: true }, z: 3,
      },
      {
        name: "Breach", id: "breaches", type: "scatter", data: breaches, symbol: "circle", symbolSize: 7, z: 4,
        itemStyle: { color: "transparent", borderColor: fail, borderWidth: 1.6 }, emphasis: { disabled: true },
      },
    ],
  };
}
