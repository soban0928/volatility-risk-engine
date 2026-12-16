// Views and navigation. `controls` lists the shared header controls that apply to a view; a
// control that is not listed is not shown and its state does not affect that view.
import * as overview from "./views/overview.js";
import * as forecasting from "./views/forecasting.js";
import * as comparison from "./views/comparison.js";
import * as backtesting from "./views/backtesting.js";
import * as risk from "./views/risk.js";
import * as robustness from "./views/robustness.js";
import * as methodology from "./views/methodology.js";
import * as provenance from "./views/provenance.js";

export const VIEWS = [
  { id: "overview", title: "Overview", group: "Research", module: overview, controls: ["period", "experiment"] },
  { id: "forecasting", title: "Forecasting", group: "Research", module: forecasting, controls: ["period", "experiment", "asset"] },
  { id: "comparison", title: "Model comparison", group: "Research", module: comparison, controls: ["period", "experiment", "dates"] },
  { id: "backtesting", title: "Backtesting", group: "Research", module: backtesting, controls: ["period", "experiment", "dates"] },
  { id: "risk", title: "Risk analytics", group: "Research", module: risk, controls: ["period", "experiment", "dates", "asset"] },
  { id: "robustness", title: "Robustness", group: "Research", module: robustness, controls: ["period", "experiment", "dates"] },
  { id: "methodology", title: "Methodology", group: "Reference", module: methodology, controls: [] },
  { id: "provenance", title: "Provenance", group: "Reference", module: provenance, controls: ["period"] },
];

export function find(id) {
  return VIEWS.find((v) => v.id === id) || null;
}

export function moduleFor(view) {
  return view.module;
}

/** Intercept same-origin dashboard links so navigation keeps the shared state. */
export function interceptLinks(store) {
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-view]");
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    const patch = { view: a.dataset.view };
    if (a.dataset.asset) patch.asset = a.dataset.asset;
    store.set(patch);
    const target = a.hash ? document.getElementById(a.hash.slice(1)) : null;
    if (target) target.scrollIntoView();
    else {
      document.getElementById("main")?.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    }
  });
}
