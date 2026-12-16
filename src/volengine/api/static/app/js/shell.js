// Application shell: sidebar navigation, workspace header with the shared controls, the
// evaluation-period strip and, for the synthetic demonstration, a banner on every page.
// Views render into #view.
import { h, clear } from "./components/dom.js";
import { segmented, select } from "./components/controls.js";
import { VIEWS, find } from "./router.js";
import { endpoints } from "./api.js";
import { fmt } from "./format.js";

export function createShell(root, store, health) {
  const demo = Boolean(health && health.demo);
  const market = (health && health.market_asset) || "SPY";
  const app = h("div", { class: `app${demo ? " is-demo" : ""}` });
  const nav = h("nav", { class: "nav", "aria-label": "Views" });
  const sidebar = h(
    "aside",
    { class: "sidebar", id: "sidebar" },
    h("div", { class: "brand" },
      h("div", { class: "brand-name", text: "volengine" }),
      h("div", { class: "brand-sub", text: demo ? "Synthetic demonstration" : "Volatility research workstation" })),
    nav,
    h("div", { class: "sidebar-foot" },
      h("div", { id: "foot-snapshot" }),
      h("div", { text: demo ? "Read-only · simulated demonstration data" : "Read-only · stored research artifacts" }),
      h("div", {}, h("a", { href: "/docs", text: "API reference" }))),
  );
  const menu = h("button", {
    class: "menu-btn", type: "button", "aria-controls": "sidebar", "aria-expanded": "true",
    "data-testid": "menu-toggle", text: "Views",
    onClick: () => toggleNav(),
  });
  const title = h("h1", { id: "page-title" });
  const crumb = h("span", { class: "crumb", id: "page-crumb" });
  const controls = h("div", { class: "controls", id: "controls" });
  const strip = h("div", { class: "period-strip", id: "period-strip", role: "note" });
  const banner = demo
    ? h("div", { class: "demo-banner", role: "note", "data-testid": "demo-banner" },
        h("strong", { text: "Synthetic demonstration" }),
        h("span", { text: "Every number on this page comes from simulated prices for fictitious instruments. It describes no real market and is not a research result." }))
    : null;
  const header = h("header", { class: "header" },
    banner,
    h("div", { class: "header-row" }, menu, h("div", { class: "header-title" }, title, crumb), controls),
    strip);
  const view = h("div", { id: "view" });
  const main = h("main", { class: "content", id: "main", tabindex: "-1" }, view);
  app.append(sidebar, h("div", { class: "workspace" }, header, main));
  root.append(h("a", { class: "skip-link", href: "#main", text: "Skip to content" }), app);

  const narrow = () => window.matchMedia("(max-width: 1099px)").matches;
  function toggleNav(force) {
    if (narrow()) {
      const open = force ?? !app.classList.contains("nav-open");
      app.classList.toggle("nav-open", open);
      menu.setAttribute("aria-expanded", String(open));
    } else {
      const collapsed = force === undefined ? !app.classList.contains("nav-collapsed") : !force;
      app.classList.toggle("nav-collapsed", collapsed);
      menu.setAttribute("aria-expanded", String(!collapsed));
    }
  }
  const syncMenu = () => menu.setAttribute("aria-expanded", String(narrow() ? app.classList.contains("nav-open") : !app.classList.contains("nav-collapsed")));
  window.matchMedia("(max-width: 1099px)").addEventListener("change", syncMenu);
  syncMenu();
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && app.classList.contains("nav-open")) { toggleNav(false); menu.focus(); }
  });

  function renderNav(s) {
    clear(nav);
    let group = null;
    for (const v of VIEWS) {
      if (v.group !== group) { group = v.group; nav.append(h("div", { class: "nav-group", text: group })); }
      nav.append(h("a", {
        href: v.id === "overview" ? "/dashboard" : `/dashboard/${v.id}`,
        "data-view": v.id,
        "aria-current": s.view === v.id ? "page" : null,
        onClick: () => narrow() && toggleNav(false),
      }, h("span", { text: v.title })));
    }
  }

  async function renderHeader(s) {
    const v = find(s.view);
    title.textContent = v ? v.title : "Not found";
    document.title = `${demo ? "[Synthetic demo] " : ""}${v ? v.title : "Not found"} · volengine`;
    clear(controls);
    const wants = (c) => v && v.controls.includes(c);
    const holdoutOk = !health || (health.periods_available || []).includes("holdout");
    let exps = null;
    try { exps = await endpoints.experiments(s.period); } catch { /* the view shows errors */ }
    if (store.get() !== s) return; // superseded while waiting
    if (wants("period")) {
      controls.append(h("div", { class: "control" }, h("span", { class: "control-label", text: "Period" }),
        segmented({
          label: "Evaluation period", value: s.period, className: "period", testid: "period",
          options: [
            { value: "development", label: "Development" },
            { value: "holdout", label: "Holdout", disabled: !holdoutOk, title: holdoutOk ? null : "No holdout artifacts are loaded" },
          ],
          onChange: (period) => store.set({ period }),
        })));
    }
    if (wants("experiment")) {
      const since = (e) => {
        const x = exps && exps.find((r) => r.experiment === e);
        return x ? ` · from ${x.first_session.slice(0, 4)}` : "";
      };
      controls.append(h("div", { class: "control" }, h("span", { class: "control-label", text: "Experiment" }),
        segmented({
          label: "Experiment", value: s.experiment, testid: "experiment",
          options: ["A", "B"].map((x) => ({ value: x, label: `${x}${since(x)}`, title: x === "A" ? "Shorter training window" : "Longer training history" })),
          onChange: (experiment) => store.set({ experiment }),
        })));
    }
    if (wants("dates")) {
      const off = s.experiment !== "B";
      controls.append(h("div", { class: "control" }, h("span", { class: "control-label", text: "Origins" }),
        segmented({
          label: "Evaluation origins", value: off ? "own" : s.dates, testid: "dates",
          options: [
            { value: "own", label: "Own", title: "Each experiment on its own forecast origins" },
            { value: "a", label: "A's dates", disabled: off, title: off ? "Applies to experiment B only" : "Experiment B scored on experiment A's origins (view B_on_A)" },
          ],
          onChange: (dates) => store.set({ dates }),
        })));
    }
    if (wants("asset")) {
      try {
        const assets = (await endpoints.assets(s.period)).filter((a) => a.experiment === s.experiment);
        if (store.get() !== s) return;
        controls.append(select({
          label: "Asset", value: s.asset, testid: "asset",
          options: assets.map((a) => ({ value: a.asset, label: a.asset })),
          onChange: (asset) => store.set({ asset }),
        }));
      } catch { /* the view shows the error */ }
    }
    const scope = !v || !v.controls.includes("experiment") ? "" :
      `Experiment ${s.experiment}${wants("dates") && s.experiment === "B" && s.dates === "a" ? " on A's origins" : ""}${wants("asset") ? ` · ${s.asset}` : ""}`;
    crumb.textContent = scope;
    renderStrip(s, v, exps);
  }

  async function renderStrip(s, v, exps) {
    clear(strip);
    const holdout = s.period === "holdout";
    const periodScoped = v && v.controls.includes("period");
    strip.classList.toggle("holdout", holdout && periodScoped);
    strip.dataset.period = periodScoped ? s.period : "none";
    if (health) {
      document.getElementById("foot-snapshot").textContent = `Data to ${health.snapshot_date}`;
    }
    if (!periodScoped) {
      strip.append(h("span", { class: "period-badge", "data-testid": "period-badge", text: "Reference" }),
        h("span", { class: "sep", "aria-hidden": "true" }),
        h("span", { text: demo ? "How the synthetic demonstration is built and evaluated" : "How the research was specified, run and evaluated" }));
      return;
    }
    strip.append(h("span", { class: "period-badge", "data-testid": "period-badge",
      text: holdout ? (demo ? "Holdout period · synthetic" : "Holdout period · single logged run") : "Development period" }));
    try {
      const assets = await endpoints.assets(s.period);
      const e = exps && exps.find((x) => x.experiment === s.experiment);
      if (!e) return;
      const asset = v.controls.includes("asset") ? s.asset : market;
      const a = assets.find((x) => x.experiment === s.experiment && x.asset === asset);
      const origins = a ? `${asset} forecast origins ${fmt.range(a.first_forecast_origin, a.last_forecast_origin)}` : null;
      const parts = holdout
        ? [demo ? `Last two simulated years, from ${fmt.date(e.holdout_start)}` : `Reserved historical holdout from ${fmt.date(e.holdout_start)}`,
           origins,
           demo ? "built with the same period rules as the research run" : "evaluated once with the frozen methodology; not live forecasts"]
        : [`Experiment ${s.experiment} data from ${fmt.date(e.first_session)}`,
           origins,
           demo ? "simulated data" : "historical research results; not live forecasts"];
      if (store.get().period !== s.period) return;
      parts.filter(Boolean).forEach((p) => strip.append(h("span", { class: "sep", "aria-hidden": "true" }), h("span", { text: p })));
    } catch { /* metadata is optional here */ }
  }

  store.subscribe((s, changed) => {
    if (changed.some((k) => ["view", "period", "experiment", "dates", "asset"].includes(k))) {
      renderNav(s);
      renderHeader(s);
    }
  });
  renderNav(store.get());
  renderHeader(store.get());
  return { view, demo, market };
}
