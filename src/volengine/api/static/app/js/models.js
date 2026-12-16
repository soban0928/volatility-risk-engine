// Model identity: order, display names and series style. Colours are read from the design
// tokens so that CSS and charts can never disagree. Display names are for reading; the
// technical identifier (as stored in the artifacts and served by the API) is kept on every
// model label as a tooltip and in the methodology and provenance views.
import { h, key } from "./components/dom.js";

export const PRIMARY = ["xgb_full", "har", "garch", "ewma", "rw"];

export const MODEL_INFO = {
  // Primary models (specification section 3)
  xgb_full: { label: "XGBoost", line: "solid", note: "pooled, full feature tier" },
  har: { label: "HAR", line: "solid", note: "per asset, OLS" },
  garch: { label: "GARCH", line: "solid", note: "GARCH(1,1), per asset" },
  ewma: { label: "EWMA", line: "solid", note: "RiskMetrics, λ = 0.94" },
  rw: { label: "Random Walk", line: "dashed", note: "last realised variance" },
  buy_hold: { label: "Buy & Hold", line: "dotted", note: "benchmark" },
  // Secondary: feature ablation and pooling decomposition
  xgb_close: { label: "XGBoost · close-only", note: "pooled, close-derived features (tier 1–7)" },
  xgb_ohlc: { label: "XGBoost · OHLC", note: "pooled, close and range features (tier 1–9)" },
  har_pooled: { label: "HAR · pooled", note: "all assets jointly, shared slopes" },
  xgb_close_asset: { label: "XGBoost · close-only, per asset", note: "fitted separately per asset" },
  xgb_full_asset: { label: "XGBoost · per asset", note: "full features, fitted separately per asset" },
  // Robustness variants (separate evaluations, never promoted)
  xgb_full_enc: { label: "XGBoost · asset encoding", note: "adds an asset identifier feature" },
  xgb_full_vixlag: { label: "XGBoost · lagged vol. index", note: "Volatility-index (VIX) features lagged one session" },
  xgb_full_rolling: { label: "XGBoost · rolling window", note: "rolling instead of expanding training window" },
  har_rolling: { label: "HAR · rolling window", note: "rolling instead of expanding training window" },
  garch_rolling: { label: "GARCH · rolling window", note: "rolling instead of expanding estimation window" },
  garch_tol: { label: "GARCH · persistence bound", note: "α + β < 1 − 10⁻⁸ instead of the strict rule" },
  har_log: { label: "Log-HAR", note: "log specification with smearing correction" },
  xgb_full_log_rv: { label: "XGBoost · log-RV target", note: "alternative target transformation" },
  xgb_full_log_ratio: { label: "XGBoost · log-ratio target", note: "alternative target transformation" },
  garch_5d: { label: "GARCH · five-day (diagnostic)", note: "five-day variance scaled to one day" },
  hs: { label: "Historical simulation", note: "unconditional 250-session baseline" },
};

export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Base model of a series: const_garch -> garch. */
export const baseOf = (id) => String(id).replace(/^const_/, "");

export function modelColour(model) {
  return cssVar(`--m-${baseOf(model)}`) || cssVar("--text-muted");
}

export function lineStyle(model) {
  if (String(model).startsWith("const_")) return "dotted";
  return (MODEL_INFO[model] && MODEL_INFO[model].line) || "solid";
}

/** Display name. Constant-exposure benchmarks are named after their strategy. */
export function label(model) {
  if (String(model).startsWith("const_")) return `Constant exposure · ${label(baseOf(model))}`;
  return (MODEL_INFO[model] && MODEL_INFO[model].label) || model;
}

/** Tooltip text: technical identifier and a short description. */
export function technical(model) {
  const info = MODEL_INFO[baseOf(model)];
  return `${model}${info && info.note ? ` — ${info.note}` : ""}`;
}

/** A model label with its colour key; the technical identifier is the tooltip. */
export function modelCell(model, { keyed = true } = {}) {
  return h("span", { class: "model-cell", title: technical(model), "data-model": model },
    keyed ? key(modelColour(model), lineStyle(model)) : null, label(model));
}
