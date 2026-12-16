"use strict";
// Read-only dashboard: every value comes from the JSON API; nothing is computed here
// except formatting and choosing which stored row to highlight.

const $ = (id) => document.getElementById(id);
const PRIMARY = ["rw", "ewma", "har", "garch", "xgb_full"];
const state = { period: "development", experiment: "A", view: "A", asset: "SPY", model: "garch", method: "fhs" };
const AS_OF_DEFAULT = { development: "2020-03-16", holdout: "2025-04-08" };
const PERIOD_TEXT = {
  development: {
    badge: "Development period",
    title: "Development-period findings",
    warn: "Historical research results for 2005/2016 to 2024-11-13 (experiment B/A). Not current market forecasts and not investment advice.",
  },
  holdout: {
    badge: "Holdout period · single logged run",
    title: "Holdout-period findings",
    warn: "Reserved historical holdout, origins 2024-11-14 to 2026-11-06, evaluated once with the frozen methodology (docs/HOLDOUT_LOG.md). Not a prospective test, not current forecasts, not investment advice.",
  },
};
let health = null;

async function api(path, params = {}) {
  params = { period: state.period, ...params };
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    (Array.isArray(v) ? v : [v]).forEach((x) => x != null && q.append(k, x));
  }
  const r = await fetch(path + (q.toString() ? "?" + q : ""));
  const body = await r.json();
  if (!r.ok) throw new Error(body.detail || r.statusText);
  return body;
}

function fmt(v, kind) {
  if (v === null || v === undefined) return { text: "n/a", cls: "null" };
  if (typeof v === "boolean") return { text: v ? "yes" : "no" };
  if (typeof v !== "number") return { text: String(v), cls: "txt" };
  if (kind === "pct") return { text: (100 * v).toFixed(2) + "%" };
  if (kind === "p") return { text: v < 1e-4 ? v.toExponential(1) : v.toFixed(4), cls: v < 0.05 ? "rej" : "" };
  if (kind === "int") return { text: String(Math.round(v)) };
  return { text: Math.abs(v) >= 1000 ? v.toFixed(0) : v.toPrecision(4) };
}

// columns: [key, header, kind]
function table(el, rows, columns, bestKey) {
  if (!rows.length) { $(el).innerHTML = "<p class='unit'>No stored rows for this selection.</p>"; return; }
  const h = columns.map((c) => `<th>${c[1]}</th>`).join("");
  const body = rows.map((r) => {
    const tds = columns.map(([k, , kind]) => {
      const f = fmt(r[k], kind);
      return `<td class="${f.cls || ""}">${f.text}</td>`;
    }).join("");
    return `<tr class="${bestKey && r[bestKey] ? "best" : ""}">${tds}</tr>`;
  }).join("");
  $(el).innerHTML = `<table><thead><tr>${h}</tr></thead><tbody>${body}</tbody></table>`;
}

function fail(el, e) { $(el).innerHTML = `<p class="err">${e.message}</p>`; }

function img(id, name, params) {
  $(id).src = `/charts/${name}.svg?` + new URLSearchParams({ period: state.period, ...params });
}

function periodText() {
  const t = PERIOD_TEXT[state.period];
  $("badge").textContent = t.badge;
  $("findings-title").textContent = t.title;
  $("period-warn").textContent = t.warn;
  const end = state.period === "holdout" ? health.snapshot_date : health.development_end.A;
  $("prov").textContent = `Snapshot ${health.snapshot_id}; ${state.period} data to ${end}.`;
  $("asof").value = AS_OF_DEFAULT[state.period];
}

async function provenanceTable() {
  try {
    const prov = await api("/provenance");
    table("t-prov", prov.artifacts.filter((a) => a.group !== "predictions"),
      [["group", "Group"], ["id", "Artifact"], ["created_utc", "Created (UTC)"], ["includes_holdout", "Holdout"]]);
  } catch (e) { fail("t-prov", e); }
}

async function init() {
  let assets, models;
  [health, assets, models] = await Promise.all([api("/health"), api("/assets"), api("/models")]);
  const hold = $("period").querySelector("option[value=holdout]");
  hold.disabled = !health.periods_available.includes("holdout");
  if (hold.disabled) hold.textContent = "Holdout (not available)";
  // ?period=holdout opens the holdout view directly (linkable); anything else is development.
  const asked = new URLSearchParams(location.search).get("period");
  if (asked && health.periods_available.includes(asked)) state.period = asked;
  $("period").value = state.period;
  if (state.period !== "development") health = await api("/health");
  periodText();
  const tickers = [...new Set(assets.map((a) => a.asset))];
  $("asset").innerHTML = tickers.map((t) => `<option>${t}</option>`).join("");
  $("model").innerHTML = PRIMARY.map((m) => `<option ${m === state.model ? "selected" : ""}>${m}</option>`).join("");
  table("t-models", models, [["model", "Model"], ["role", "Role"], ["experiments", "Stored for"], ["used_in_strategy_and_var", "Strategy & VaR"]]);
  $("period").addEventListener("change", async () => {
    state.period = $("period").value;
    periodText();
    await Promise.all([narrative(), headline(), provenanceTable()]);
    refresh();
  });
  for (const id of ["experiment", "view", "asset", "model", "method"]) {
    $(id).addEventListener("change", () => { state[id] = $(id).value; refresh(); });
  }
  $("asof-go").addEventListener("click", asOf);
  await Promise.all([narrative(), headline(), provenanceTable()]);
  await refresh();
}

async function narrative() {
  try {
    const f = await api("/findings");
    if (f.status !== "current") {
      $("findings-list").innerHTML = "";
      $("findings-prov").innerHTML = `<span class="err">${f.note}</span>`;
      return;
    }
    $("findings-list").innerHTML = f.items.map((x) => `<li><b>${x.headline}</b> ${x.detail}</li>`).join("");
    $("findings-prov").textContent = `Checked on ${f.checked} against ${Object.values(f.artifacts).join(", ")}.`;
  } catch (e) { fail("findings-prov", e); }
}

async function headline() {
  try {
    const rows = [];
    for (const view of ["A", "B_on_A", "B"]) {
      const m = await api("/models/metrics", { view, asset: "all" });
      const agg = m.metrics.filter((r) => r.ticker === "all");
      const best = Math.min(...agg.map((r) => r.qlike));
      agg.forEach((r) => rows.push({ view, ...r, best: r.qlike === best }));
    }
    table("t-qlike", rows, [["view", "View"], ["model", "Model"], ["n", "Obs", "int"], ["qlike", "QLIKE"], ["qlike_rank", "Rank (all 10)", "int"]], "best");
  } catch (e) { fail("t-qlike", e); }
  try {
    const rows = [];
    for (const view of ["A", "B"]) {
      const s = await api("/backtest/summary", { view });
      const boot = Object.fromEntries(s.bootstrap.map((b) => [b.series, b]));
      s.stats.filter((r) => !r.series.startsWith("const_")).forEach((r) =>
        rows.push({ view, ...r, diff_lo: boot[r.series]?.diff_lo, diff_hi: boot[r.series]?.diff_hi }));
    }
    table("t-head", rows, [["view", "View"], ["series", "Series"], ["volatility_ann", "Vol", "pct"], ["max_drawdown", "Max DD", "pct"],
      ["cagr", "CAGR", "pct"], ["sharpe", "Sharpe"], ["diff_lo", "ΔSharpe 2.5%"], ["diff_hi", "ΔSharpe 97.5%"]]);
  } catch (e) { fail("t-head", e); }
}

async function refresh() {
  const { experiment, view, asset, model, method } = state;
  document.querySelectorAll(".v-view").forEach((e) => (e.textContent = view));
  document.querySelectorAll(".v-asset").forEach((e) => (e.textContent = asset));
  img("c-forecast", "forecast", { experiment, asset, model });
  for (const n of ["nav", "drawdown", "rolling_vol"]) img("c-" + n, n, { view });
  img("c-exposure", "exposure", { view, model });
  img("c-var", "var", { view, asset, model, method });

  api("/models/metrics", { view, asset }).then((m) =>
    table("t-metrics", m.metrics, [["model", "Model"], ["n", "Obs", "int"], ["qlike", "QLIKE"], ["mse_var", "MSE (var)"],
      ["rmse_vol", "RMSE (vol)"], ["mae_vol", "MAE (vol)"], ["qlike_rank", "Rank", "int"]])).catch((e) => fail("t-metrics", e));

  api("/backtest/summary", { view }).then((s) => {
    const boot = Object.fromEntries(s.bootstrap.map((b) => [b.series, b]));
    table("t-stats", s.stats.map((r) => ({ ...r, ...(boot[r.series] || {}) })),
      [["series", "Series"], ["cagr", "CAGR", "pct"], ["volatility_ann", "Vol", "pct"], ["sharpe", "Sharpe"], ["sharpe_lo", "2.5%"], ["sharpe_hi", "97.5%"],
       ["max_drawdown", "Max DD", "pct"], ["weight_mean", "Mean weight"], ["turnover_ann", "Turnover/yr"], ["cost_ann", "Cost/yr", "pct"],
       ["diff_lo", "ΔSharpe 2.5%"], ["diff_hi", "ΔSharpe 97.5%"]]);
    if (!s.windows.length) {
      $("t-windows").innerHTML = "<p class='unit'>Crisis-window diagnostics are development-period only.</p>";
      return;
    }
    table("t-windows", s.windows.filter((w) => PRIMARY.includes(w.series) || w.series === "buy_hold"),
      [["window", "Window"], ["series", "Series"], ["sessions", "Sessions", "int"], ["cumulative_return", "Return", "pct"],
       ["max_drawdown", "Max DD", "pct"], ["weight_mean", "Mean weight"], ["minus_buy_hold", "Minus B&H", "pct"]]);
  }).catch((e) => { fail("t-stats", e); fail("t-windows", e); });

  const cov = [["model", "Model"], ["method", "Method"], ["T", "T", "int"], ["breaches", "Breaches", "int"], ["rate", "Rate", "pct"],
    ["p_pof", "Kupiec p", "p"], ["p_ind", "Indep. p", "p"], ["status_ind", "Indep. status"], ["p_cc", "Cond. cov. p", "p"],
    ["longest_run", "Longest run", "int"], ["pinball", "Pinball"]];
  api("/risk/var/coverage", { view, asset, method }).then((c) => table("t-coverage", c.items, cov)).catch((e) => fail("t-coverage", e));
  api("/risk/var/cuts", { view, asset, method }).then((c) =>
    table("t-cuts", c.items, [["cut", "Period"], ["model", "Model"], ["T", "T", "int"], ["breaches", "Breaches", "int"], ["rate", "Rate", "pct"],
      ["p_pof", "Kupiec p", "p"], ["p_ind", "Indep. p", "p"], ["status_ind", "Status"]])).catch((e) => fail("t-cuts", e));

  api("/models/metrics", { view, role: "robustness", asset: "all" }).then((m) =>
    table("t-robust", m.metrics.filter((r) => r.ticker === "all"),
      [["evaluation", "Evaluation artifact"], ["model", "Model"], ["role", "Role"], ["is_reference", "Reference"], ["n", "Obs", "int"], ["qlike", "QLIKE"]]))
    .catch((e) => fail("t-robust", e));
  asOf();
}

async function asOf() {
  try {
    const r = await api(`/forecasts/${state.asset}/as_of`, { date: $("asof").value, experiment: state.experiment });
    table("t-asof", r.items, [["model", "Model"], ["requested_date", "Requested"], ["origin", "Origin used"],
      ["sessions_since_origin", "Sessions since", "int"], ["available_after", "Available after"], ["target_window_end", "Window end"],
      ["volatility_annualised", "Forecast vol", "pct"]]);
  } catch (e) { fail("t-asof", e); }
}

init().catch((e) => { document.querySelector("main").insertAdjacentHTML("afterbegin", `<p class="err">${e.message}</p>`); });
