// ECharts styling derived from the design tokens. Text in charts uses the accessible text
// colours (never the faint token); gridlines use the faint token.
import { cssVar } from "../models.js";

export function theme() {
  return {
    text: cssVar("--text"),
    muted: cssVar("--text-muted"),
    faint: cssVar("--faint"),
    border: cssVar("--border"),
    raised: cssVar("--raised"),
    accent: cssVar("--accent"),
    font: cssVar("--font-sans"),
    mono: cssVar("--font-mono"),
  };
}

export function axisCommon(t) {
  return {
    axisLine: { lineStyle: { color: t.border } },
    axisTick: { lineStyle: { color: t.border } },
    axisLabel: { color: t.muted, fontSize: 12, fontFamily: t.font, hideOverlap: true },
    splitLine: { lineStyle: { color: t.faint, opacity: 0.45, width: 1 } },
    nameTextStyle: { color: t.muted, fontSize: 12, fontFamily: t.font },
  };
}

/** Mount an ECharts instance that follows its container's size (viewport or sidebar changes). */
export function mount(el) {
  const chart = window.echarts.init(el, null, { renderer: "canvas" });
  const ro = new ResizeObserver(() => chart.resize());
  ro.observe(el);
  return {
    chart,
    dispose() {
      ro.disconnect();
      chart.dispose();
    },
  };
}

/** A design token with a fallback (for colours read once per chart). */
export function cssVarSafe(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}
