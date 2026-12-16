// Small inline glyphs for tables: confidence intervals, p-values and rank shading. They only
// position stored values; nothing is estimated here.
import { h } from "./dom.js";
import { fmt } from "../format.js";

/** An interval on a symmetric axis with a zero line. `scale` is the half-width of the axis. */
export function ciGlyph(lo, hi, point, scale, labelText) {
  if (lo === null || lo === undefined || hi === null || hi === undefined) return h("span", { class: "muted", text: "–" });
  const pos = (v) => `${(50 + (Math.max(-scale, Math.min(scale, v)) / scale) * 50).toFixed(1)}%`;
  return h("span", { class: "ci", role: "img", "aria-label": labelText || `${fmt.ratio(point)}, 95% interval ${fmt.ratio(lo)} to ${fmt.ratio(hi)}`, title: `${fmt.ratio(lo)} to ${fmt.ratio(hi)}` },
    h("span", { class: "axis" }), h("span", { class: "zero", style: { left: "50%" } }),
    h("span", { class: `range${hi < 0 ? " below" : lo > 0 ? " above" : ""}`, style: { left: pos(lo), width: `calc(${pos(hi)} - ${pos(lo)})` } }),
    point === null || point === undefined ? null : h("span", { class: "point", style: { left: pos(point) } }));
}

/** A p-value on a 0–1 axis with the 5% line, plus the number. */
export function pGlyph(p) {
  if (p === null || p === undefined) return h("span", { class: "muted", text: "–" });
  return h("span", { class: "pg" },
    h("span", { class: "pg-track", "aria-hidden": "true" },
      h("span", { class: "pg-cut" }),
      h("span", { class: `pg-dot${p < 0.05 ? " sig" : ""}`, style: { left: `${(Math.min(1, p) * 100).toFixed(1)}%` } })),
    h("span", { class: "num", text: fmt.p(p) }));
}

/** Decision wording for a two-sided test at 5%: never "equivalent". */
export function decision(p, { reject = "Rejects equal accuracy", keep = "Not rejected" } = {}) {
  if (p === null || p === undefined) return h("span", { class: "muted", text: "No test" });
  return h("span", { class: `decision ${p < 0.05 ? "sig" : "ns"}`, text: p < 0.05 ? reject : keep });
}

/** Background shading for a stored rank (1 = best) among `n`; single hue, light to strong. */
export function rankShade(rank, n) {
  if (!rank) return null;
  const a = 0.06 + 0.36 * (1 - (rank - 1) / Math.max(1, n - 1));
  return { background: `rgba(91, 155, 213, ${a.toFixed(3)})` };
}
