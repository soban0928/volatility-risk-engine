// Model comparison (Concept B statistical-analysis layout): accuracy tables for all assets
// and the market asset, per-asset QLIKE, Diebold–Mariano tests with Holm adjustment,
// development against holdout, forecast coverage and the secondary comparisons. Every value
// is a stored evaluation row; the page only selects, orders and formats them.
import { h } from "../components/dom.js";
import { section, context, claim } from "../components/panels.js";
import { dataTable } from "../components/table.js";
import { segmented, select } from "../components/controls.js";
import { empty, fill } from "../components/states.js";
import { pGlyph, decision, rankShade } from "../components/glyphs.js";
import { endpoints } from "../api.js";
import { fmt } from "../format.js";
import { PRIMARY, label, modelCell } from "../models.js";
import { viewKey } from "../state.js";

const LOSSES = [{ value: "qlike", label: "QLIKE" }, { value: "se_var", label: "Variance squared error" }];
const METHODS = [{ value: "ewc", label: "EWC (primary)" }, { value: "bartlett_hln", label: "Bartlett–HLN (legacy)" }];

const accuracyColumns = (best) => [
  { key: "model", label: "Model", render: (r) => modelCell(r.model) },
  { key: "n", label: "Common origins", numeric: true, format: fmt.count, title: "Asset-origins where every compared model has a forecast and the target is observed" },
  { key: "qlike", label: "QLIKE", numeric: true, format: fmt.loss },
  { key: "qlike_rank", label: "Rank", numeric: true, title: "Stored QLIKE rank among the ten evaluated models (1 = lowest)" },
  { key: "mse_var", label: "Variance MSE", numeric: true, format: fmt.loss },
  { key: "rmse_vol", label: "Vol RMSE", numeric: true, format: (v) => fmt.pct(v, 2), title: "On annualised volatility; reported, not ranked" },
  { key: "mae_vol", label: "Vol MAE", numeric: true, format: (v) => fmt.pct(v, 2), title: "On annualised volatility; reported, not ranked" },
  { key: "p", label: "Holm p vs XGBoost", numeric: true, sortValue: (r) => r.p, render: (r) => (r.model === "xgb_full" ? h("span", { class: "muted", text: "reference" }) : pGlyph(r.p)), title: "EWC Diebold–Mariano on QLIKE, Holm-adjusted within the primary family" },
].map((c) => ({ ...c, best }));

export function create(root, { market, store, health }) {
  const holdoutServed = health.periods_available.includes("holdout");
  let last = null;
  let seq = 0;
  let dmState = { loss: "qlike", method: "ewc", scope: "pooled" };

  function render(s) {
    const my = ++seq;
    const isCurrent = () => my === seq;
    const view = viewKey(s);
    const other = s.period === "holdout" ? "development" : "holdout";
    const metrics = () => endpoints.metrics(s.period, view, null);
    const secondary = () => endpoints.metrics(s.period, view, null, undefined, "secondary");
    const coverage = () => endpoints.coverage(s.period, view);

    const leadEl = h("div");
    const aggEl = h("div", { class: "panel" });
    const mktEl = h("div", { class: "panel" });
    const heatEl = h("div", { class: "panel" });
    const dmEl = h("div", { class: "panel" });
    const periodsEl = h("div", { class: "panel" });
    const covEl = h("div", { class: "panel" });
    const secEl = h("div");
    const scopeText = view === "B_on_A" ? "experiment B on A's origins" : `experiment ${view}`;

    root.replaceChildren(h("div", { class: "grid", "data-testid": "comparison" },
      h("div", { class: "span-12" }, leadEl),
      section({ title: "All assets", sub: `primary models · ${scopeText} · mean over asset-origins`, span: 12, testid: "cmp-aggregate" }, aggEl),
      section({ title: market, sub: `the headline asset of the primary hypothesis · ${scopeText}`, span: 12, testid: "cmp-market" }, mktEl),
      h("div", { class: "span-6 side" },
        context("Reading the tests",
          h("p", {}, "QLIKE and variance MSE rank the models; lower is better. Volatility RMSE and MAE are reported for reference only."),
          h("p", {}, "Each Diebold–Mariano test compares two models on the same origins. p-values are Holm-adjusted within the frozen family of four comparisons against XGBoost."),
          h("p", {}, "A test that does not reject means the sample cannot distinguish the two models. It is not evidence that they are equally accurate."))),
      h("div", { class: "span-6 side" },
        context("Aggregate and single asset",
          h("p", {}, `The aggregate rows average over every asset and origin; the pooled test uses the equal-weight cross-sectional mean of the loss differences on each date.`),
          h("p", {}, `${market} rows use that asset alone. An aggregate result does not say anything about a particular asset.`))),
      section({ title: "QLIKE by asset", sub: "primary models · shading is the stored rank among the ten models (stronger = lower QLIKE)", span: 12, testid: "cmp-heat" }, heatEl),
      section({ title: "Diebold–Mariano tests", sub: "primary family · loss difference = other model − XGBoost; positive favours XGBoost", span: 12, testid: "cmp-dm" }, dmEl),
      section({ title: "Development and holdout", sub: "the same stored metrics for both periods; different samples, so this is a comparison, not a test", span: 12, testid: "cmp-periods" }, periodsEl),
      section({ title: "Forecast coverage and common origins", sub: `${market} · stored forecasts and why some origins have none`, span: 8, testid: "cmp-coverage" }, covEl),
      h("div", { class: "span-4 side" },
        context("Common origins",
          h("p", {}, "Every comparison uses only origins where all compared models have a forecast and the five-session target is observed."),
          h("p", {}, "Origins without a forecast are counted by cause: before the first refit, asset not yet eligible, failed fit or missing inputs."))),
      section({ title: "Secondary comparisons", sub: "feature ablation and pooling decomposition · reported separately from the primary family", span: 12, testid: "cmp-secondary" }, secEl),
    ));

    // Lead: a descriptive sentence built from the stored rows.
    fill(leadEl, metrics, (m) => {
      const agg = PRIMARY.map((x) => m.metrics.find((r) => r.ticker === "all" && r.model === x)).filter(Boolean);
      if (!agg.length) return null;
      const best = agg.reduce((a, b) => (b.qlike < a.qlike ? b : a));
      const pooled = m.dm.filter((r) => r.family === "primary" && r.loss === "qlike" && r.method === "ewc" && r.scope === "pooled");
      const rej = pooled.filter((r) => r.p_holm !== null && r.p_holm < 0.05).map((r) => label(r.model_a));
      return claim({
        eyebrow: `${s.period === "holdout" ? "Holdout" : "Development"} period · ${scopeText}`,
        lead: `${label(best.model)} has the lowest aggregate QLIKE of the primary models (${fmt.loss(best.qlike)}).`,
        detail: rej.length
          ? `Pooled tests against XGBoost reject equal accuracy at 5% (Holm) for: ${rej.join(", ")}. The other comparisons do not reject, which does not make those models equally accurate.`
          : "No pooled test against XGBoost rejects equal accuracy at 5% after Holm adjustment. This does not show that the models are equally accurate; the sample may be too short to tell.",
      });
    }, { lines: 2, isCurrent });

    const dmFor = (m, scope) => (x) => m.dm.find((r) => r.family === "primary" && r.loss === "qlike" && r.method === "ewc" && r.scope === scope && r.model_a === x && r.model_b === "xgb_full");
    const accTable = (m, ticker, scope, testid) => {
      const find = dmFor(m, scope);
      const rows = PRIMARY.map((x) => {
        const r = m.metrics.find((y) => y.ticker === ticker && y.model === x);
        const d = x === "xgb_full" ? null : find(x);
        return r ? { ...r, p: d ? d.p_holm : null } : null;
      }).filter(Boolean);
      if (!rows.length) return empty("No rows", "The evaluation artifact has no primary metrics for this selection.");
      const best = Math.min(...rows.map((r) => r.qlike));
      return dataTable(accuracyColumns(best), { rows, sort: { key: "qlike", dir: "asc" }, caption: `Accuracy, ${ticker}`, rowClass: (r) => (r.qlike === best ? "emph" : null), testid });
    };
    fill(aggEl, metrics, (m) => accTable(m, "all", "pooled", "table-cmp-all"), { isCurrent });
    fill(mktEl, metrics, (m) => accTable(m, market, market, "table-cmp-market"), { isCurrent });

    fill(heatEl, metrics, (m) => {
      const tickers = [...new Set(m.metrics.filter((r) => r.ticker !== "all").map((r) => r.ticker))];
      if (!tickers.length) return empty("No per-asset rows", "");
      const rows = tickers.map((t) => ({ ticker: t, ...Object.fromEntries(PRIMARY.map((x) => [x, m.metrics.find((r) => r.ticker === t && r.model === x)])) }));
      return [dataTable([
        { key: "ticker", label: "Asset" },
        ...PRIMARY.map((x) => ({
          key: x, label: label(x), title: x, numeric: true, sortValue: (r) => (r[x] ? r[x].qlike : null),
          render: (r) => (r[x] ? h("span", { class: "heat", style: rankShade(r[x].qlike_rank, 10), title: `${label(x)} on ${r.ticker}: QLIKE ${fmt.loss(r[x].qlike)}, rank ${r[x].qlike_rank} of 10, ${fmt.count(r[x].n)} origins` }, fmt.loss(r[x].qlike)) : "–"),
        })),
      ], { rows, caption: "QLIKE by asset and model", testid: "table-cmp-heat" }),
      h("div", { class: "panel-foot", text: "Rank is among all ten evaluated models on that asset's common origins, as stored. Per-asset tests are in the Diebold–Mariano table (choose the asset as scope)." })];
    }, { isCurrent });

    // Diebold–Mariano table with local filters (loss, method, scope).
    const drawDm = (m) => {
      const scopes = [...new Set(m.dm.filter((r) => r.family === "primary").map((r) => r.scope))];
      if (!scopes.includes(dmState.scope)) dmState.scope = "pooled";
      const rows = m.dm.filter((r) => r.family === "primary" && r.loss === dmState.loss && r.method === dmState.method && r.scope === dmState.scope);
      const bar = h("div", { class: "toolbar" },
        h("div", { class: "control" }, h("span", { class: "control-label", text: "Loss" }),
          segmented({ label: "Loss", value: dmState.loss, options: LOSSES, testid: "dm-loss", onChange: (v) => { dmState = { ...dmState, loss: v }; dmEl.replaceChildren(...drawDm(m)); } })),
        h("div", { class: "control" }, h("span", { class: "control-label", text: "Inference" }),
          segmented({ label: "Inference", value: dmState.method, options: METHODS, testid: "dm-method", onChange: (v) => { dmState = { ...dmState, method: v }; dmEl.replaceChildren(...drawDm(m)); } })),
        select({ label: "Scope", value: dmState.scope, testid: "dm-scope",
          options: scopes.map((x) => ({ value: x, label: x === "pooled" ? "Pooled (all assets)" : x })),
          onChange: (v) => { dmState = { ...dmState, scope: v }; dmEl.replaceChildren(...drawDm(m)); } }));
      const table = rows.length ? dataTable([
        { key: "model_a", label: "Comparison", render: (r) => h("span", { class: "pair" }, modelCell(r.model_a), h("span", { class: "muted", text: " vs " }), modelCell(r.model_b)) },
        { key: "n", label: "Origins", numeric: true, format: fmt.count },
        { key: "mean_diff", label: "Mean loss difference", numeric: true, format: (v) => fmt.num(v, 4), title: "Mean of L(other) − L(XGBoost); positive favours XGBoost" },
        { key: "statistic", label: "Statistic", numeric: true, format: (v) => fmt.num(v, 2) },
        { key: "df", label: "d.f.", numeric: true, format: (v) => (v === null ? "–" : String(Math.round(v))), title: "Reference t distribution degrees of freedom (EWC); normal reference for the legacy test" },
        { key: "p_value", label: "p", numeric: true, format: fmt.p },
        { key: "p_holm", label: "Holm p", numeric: true, render: (r) => pGlyph(r.p_holm) },
        { key: "decision", label: "At 5%", sortable: false, render: (r) => (r.status !== "ok" ? h("span", { class: "muted", text: r.status }) : decision(r.p_holm)) },
      ], { rows, caption: "Diebold–Mariano tests", testid: "table-cmp-dm" }) : empty("No tests", "No stored test for this combination.");
      return [bar, table, h("div", { class: "panel-foot", text: "EWC: equal-weighted cosine long-run variance with a fixed-b t reference (primary inference). Bartlett–HLN: the legacy comparison, Holm-adjusted separately. Holm adjusts within one family, scope, loss and method." })];
    };
    fill(dmEl, metrics, drawDm, { isCurrent });

    // Development against holdout: the stored aggregate and market rows for both periods.
    fill(periodsEl, () => Promise.all([
      endpoints.metrics("development", view, null),
      holdoutServed ? endpoints.metrics("holdout", view, null) : Promise.resolve(null),
    ]), ([dev, hold]) => {
      if (!hold) return empty("Holdout not loaded", "No holdout artifacts are served, so there is nothing to compare.");
      const row = (m, t, x) => m.metrics.find((r) => r.ticker === t && r.model === x) || {};
      const rows = PRIMARY.map((x) => ({
        model: x,
        devAll: row(dev, "all", x).qlike, devAllRank: row(dev, "all", x).qlike_rank,
        holdAll: row(hold, "all", x).qlike, holdAllRank: row(hold, "all", x).qlike_rank,
        devM: row(dev, market, x).qlike, holdM: row(hold, market, x).qlike,
        devN: row(dev, "all", x).n, holdN: row(hold, "all", x).n,
      }));
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model) },
        { key: "devAll", label: "Development QLIKE · all", numeric: true, format: fmt.loss },
        { key: "devAllRank", label: "Rank", numeric: true },
        { key: "holdAll", label: "Holdout QLIKE · all", numeric: true, format: fmt.loss },
        { key: "holdAllRank", label: "Rank", numeric: true },
        { key: "devM", label: `Development · ${market}`, numeric: true, format: fmt.loss },
        { key: "holdM", label: `Holdout · ${market}`, numeric: true, format: fmt.loss },
      ], { rows, caption: "Development and holdout QLIKE", testid: "table-cmp-periods" }),
      h("div", { class: "panel-foot", text: `Asset-origins: development ${fmt.count(rows[0].devN)}, holdout ${fmt.count(rows[0].holdN)}. QLIKE levels depend on the period's volatility regime, so compare ranks within a period rather than levels across periods.` })];
    }, { isCurrent });

    fill(covEl, () => Promise.all([coverage(), metrics()]), ([c, m]) => {
      if (!c.coverage.length) return empty("Coverage is stored per experiment", c.notes[c.notes.length - 1]);
      const causes = ["none_before_first_refit", "none_asset_not_eligible", "none_fit_failed", "none_inputs_missing"];
      const names = { none_before_first_refit: "before first refit", none_asset_not_eligible: "asset not eligible", none_fit_failed: "fit failed", none_inputs_missing: "inputs missing" };
      const rows = PRIMARY.map((x) => {
        const r = c.coverage.find((y) => y.model === x && y.ticker === market);
        const n = m.metrics.find((y) => y.model === x && y.ticker === market);
        return r ? { ...r, common: n ? n.n : null } : null;
      }).filter(Boolean);
      return [dataTable([
        { key: "model", label: "Model", render: (r) => modelCell(r.model) },
        { key: "forecasts", label: "Forecasts", numeric: true, format: fmt.count },
        { key: "evaluable", label: "With target", numeric: true, format: fmt.count },
        { key: "common", label: "Common origins", numeric: true, format: fmt.count },
        { key: "floored", label: "Floored", numeric: true, format: fmt.count, title: "Forecasts raised to the variance floor" },
        { key: "first", label: "First", numeric: true, format: fmt.date },
        { key: "last", label: "Last", numeric: true, format: fmt.date },
        { key: "gaps", label: "Origins without forecast", sortable: false, render: (r) => {
          const parts = causes.filter((k) => r[k]).map((k) => `${fmt.count(r[k])} ${names[k]}`);
          return parts.length ? parts.join(" · ") : h("span", { class: "muted", text: "none" });
        } },
      ], { rows, caption: "Forecast coverage", testid: "table-cmp-coverage" }),
      h("div", { class: "panel-foot" }, "Target rows excluded from scoring: ",
        c.exclusions.length ? c.exclusions.map((e) => `${fmt.count(e.rows)} (${e.cause.length > 80 ? `${e.cause.slice(0, 80)}…` : e.cause})`).join("; ") : "none", ".")];
    }, { isCurrent });

    fill(secEl, secondary, (m) => {
      const fam = (name) => m.dm.filter((r) => r.family === name && r.loss === "qlike" && r.method === "ewc" && (r.scope === "pooled" || r.scope === market));
      const models = [...new Set(m.metrics.map((r) => r.model))];
      const agg = models.map((x) => m.metrics.find((r) => r.model === x && r.ticker === "all")).filter(Boolean);
      const dmTable = (rows, testid) => dataTable([
        { key: "model_a", label: "Comparison", render: (r) => h("span", { class: "pair" }, modelCell(r.model_a, { keyed: false }), h("span", { class: "muted", text: " vs " }), modelCell(r.model_b, { keyed: false })) },
        { key: "scope", label: "Scope", format: (v) => (v === "pooled" ? "Pooled" : v) },
        { key: "mean_diff", label: "Mean loss difference", numeric: true, format: (v) => fmt.num(v, 4), title: "L(first) − L(second); positive favours the second" },
        { key: "p_holm", label: "Holm p", numeric: true, render: (r) => pGlyph(r.p_holm) },
        { key: "d", label: "At 5%", sortable: false, render: (r) => decision(r.p_holm) },
      ], { rows, caption: testid, testid });
      return h("div", { class: "grid" },
        h("div", { class: "span-6" }, h("h3", { class: "eyebrow-h", text: "Aggregate QLIKE" }), h("div", { class: "panel" },
          dataTable([
            { key: "model", label: "Model", render: (r) => modelCell(r.model, { keyed: false }) },
            { key: "qlike", label: "QLIKE", numeric: true, format: fmt.loss },
            { key: "qlike_rank", label: "Rank", numeric: true },
          ], { rows: agg, sort: { key: "qlike", dir: "asc" }, caption: "Secondary models, aggregate QLIKE", testid: "table-cmp-sec-agg" }))),
        h("div", { class: "span-12" }, h("h3", { class: "eyebrow-h", text: "Feature ablation · close ⊂ OHLC ⊂ full" }), h("div", { class: "panel" }, dmTable(fam("ablation"), "table-cmp-ablation")),
          h("h3", { class: "eyebrow-h", style: { marginTop: "20px" }, text: "Pooling decomposition · pooled against per-asset" }), h("div", { class: "panel" }, dmTable(fam("pooling"), "table-cmp-pooling"))));
    }, { isCurrent });
  }

  return {
    update(s, changed) {
      const k = `${s.period}|${viewKey(s)}`;
      if (k === last && !changed.includes("view")) return;
      last = k;
      render(s);
    },
  };
}
