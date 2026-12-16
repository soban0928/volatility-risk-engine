// Shared application state, mirrored in the URL so that every selection is shareable and the
// browser's back and forward buttons work. The URL is the source of truth; nothing is stored
// in localStorage. Each view declares which keys apply to it (router.js); keys that do not
// apply are neither written to the URL nor used by that view.
import { PRIMARY } from "./models.js";

export const BASE = "/dashboard";

export const DEFAULTS = {
  view: "overview",
  period: "development",
  experiment: "A",
  dates: "own", // experiment B scored on its own origins, or on experiment A's ("a": view B_on_A)
  asset: "SPY", // replaced at start-up by the served market asset (/health market_asset)
  models: PRIMARY.slice(),
  model: "xgb_full", // single model (risk analytics)
  method: "fhs", // VaR quantile method
  scale: "linear", // forecasting y-axis
  consts: false, // backtesting: show constant-exposure benchmarks
  start: null,
  end: null,
};

const PERIODS = ["development", "holdout"];
const EXPERIMENTS = ["A", "B"];
const METHODS = ["fhs", "normal", "hs"];
const ISO = /^\d{4}-\d{2}-\d{2}$/;

/** The stored evaluation view for the experiment selection: A, B or B_on_A. */
export function viewKey(s) {
  return s.experiment === "B" && s.dates === "a" ? "B_on_A" : s.experiment;
}

/** Parse the state from a location. Unknown values fall back to defaults. */
export function parse(loc = window.location) {
  const q = new URLSearchParams(loc.search);
  const path = loc.pathname.replace(/\/+$/, "");
  const view = path.startsWith(`${BASE}/`) ? path.slice(BASE.length + 1) : DEFAULTS.view;
  const models = q.has("models")
    ? q.get("models").split(",").filter((m) => PRIMARY.includes(m))
    : DEFAULTS.models.slice();
  return {
    view: view || DEFAULTS.view,
    period: PERIODS.includes(q.get("period")) ? q.get("period") : DEFAULTS.period,
    experiment: EXPERIMENTS.includes(q.get("experiment")) ? q.get("experiment") : DEFAULTS.experiment,
    dates: q.get("dates") === "a" ? "a" : "own",
    asset: /^[A-Z]{2,5}$/.test(q.get("asset") || "") ? q.get("asset") : DEFAULTS.asset,
    models: models.length ? models : DEFAULTS.models.slice(),
    model: PRIMARY.includes(q.get("model")) ? q.get("model") : DEFAULTS.model,
    method: METHODS.includes(q.get("method")) ? q.get("method") : DEFAULTS.method,
    scale: q.get("scale") === "log" ? "log" : "linear",
    consts: q.get("bench") === "const",
    start: ISO.test(q.get("start") || "") ? q.get("start") : null,
    end: ISO.test(q.get("end") || "") ? q.get("end") : null,
  };
}

// Keys written to the URL per view (beyond period and experiment, which are global).
const URL_KEYS = {
  forecasting: ["asset", "models", "scale", "start", "end"],
  backtesting: ["dates", "models", "consts", "start", "end"],
  risk: ["dates", "asset", "model", "method", "start", "end"],
  comparison: ["dates"],
  robustness: ["dates"],
};

/** The URL for a state; default values and keys that do not apply are omitted. */
export function toUrl(s) {
  const q = new URLSearchParams();
  if (s.period !== DEFAULTS.period) q.set("period", s.period);
  if (s.experiment !== DEFAULTS.experiment && !["methodology", "provenance"].includes(s.view)) {
    q.set("experiment", s.experiment);
  }
  const keys = URL_KEYS[s.view] || [];
  if (keys.includes("dates") && s.experiment === "B" && s.dates === "a") q.set("dates", "a");
  if (keys.includes("asset") && s.asset !== DEFAULTS.asset) q.set("asset", s.asset);
  if (keys.includes("models")) {
    const all = PRIMARY.every((m) => s.models.includes(m)) && s.models.length === PRIMARY.length;
    if (!all) q.set("models", s.models.join(","));
  }
  if (keys.includes("model") && s.model !== DEFAULTS.model) q.set("model", s.model);
  if (keys.includes("method") && s.method !== DEFAULTS.method) q.set("method", s.method);
  if (keys.includes("scale") && s.scale === "log") q.set("scale", "log");
  if (keys.includes("consts") && s.consts) q.set("bench", "const");
  if (keys.includes("start") && s.start) q.set("start", s.start);
  if (keys.includes("end") && s.end) q.set("end", s.end);
  const path = s.view === DEFAULTS.view ? BASE : `${BASE}/${s.view}`;
  const qs = q.toString();
  return qs ? `${path}?${qs}` : path;
}

/** A tiny observable store. `set` writes the URL (push or replace) and notifies listeners. */
export function createStore() {
  let state = parse();
  const listeners = new Set();
  const notify = (prev) => {
    const changed = Object.keys(state).filter((k) => JSON.stringify(state[k]) !== JSON.stringify(prev[k]));
    if (changed.length) listeners.forEach((fn) => fn(state, changed));
  };
  window.addEventListener("popstate", () => {
    const prev = state;
    state = parse();
    notify(prev);
  });
  return {
    get: () => state,
    subscribe: (fn) => (listeners.add(fn), () => listeners.delete(fn)),
    set(patch, { replace = false } = {}) {
      const prev = state;
      state = { ...state, ...patch };
      // Changing the dataset or the view invalidates a stored date range.
      if (["view", "period", "experiment", "dates", "asset"].some((k) => k in patch && patch[k] !== prev[k])) {
        if (!("start" in patch)) state.start = null;
        if (!("end" in patch)) state.end = null;
      }
      const url = toUrl(state);
      if (url !== window.location.pathname + window.location.search) {
        history[replace ? "replaceState" : "pushState"](null, "", url);
      }
      notify(prev);
    },
  };
}
