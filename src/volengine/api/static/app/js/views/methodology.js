// Methodology: a readable reference to the frozen design, condensed from docs/SPECIFICATION.md,
// docs/XGBOOST.md, docs/BACKTESTING.md and docs/VAR.md. It states rules and definitions only;
// it contains no result. The full documents in the repository are authoritative.
import { h } from "../components/dom.js";

const code = (t) => h("pre", { class: "formula" }, h("code", { text: t }));
const p = (...c) => h("p", {}, ...c);
const ul = (items) => h("ul", { class: "plain-list" }, items.map((i) => h("li", {}, i)));

function sections(market, demo) {
  const universe = demo
    ? `Synthetic instruments (${market} plays the market role), a synthetic volatility index and a synthetic short rate. No market data is used.`
    : `${market} and the eleven Select Sector SPDR ETFs, daily, with VIX and the three-month T-bill rate as inputs.`;
  return [
    { id: "m-question", title: "Research question", body: [
      p("Does a gradient-boosted tree model (XGBoost) forecast five-day realised volatility better than four standard benchmarks, under strictly chronological validation? And does any difference matter for a volatility-targeted strategy and for one-day Value at Risk?"),
      p("A null or negative result for XGBoost was declared a valid outcome before any result existed. The single confirmatory comparison is fixed: the market asset, experiment A, holdout period, QLIKE loss, XGBoost against GARCH and against HAR. Everything else is secondary."),
      p(h("strong", { text: "Data. " }), universe),
    ] },
    { id: "m-target", title: "Target", body: [
      p("Annualised five-day realised variance at origin t, from log returns, with no mean subtraction:"),
      code("RVar_t = (252/5) · Σ_{i=1..5} r_{t+i}²        RV_t = sqrt(RVar_t)"),
      ul([
        "The label for origin t is known only at the close of t+5.",
        "Every model produces a five-day annualised variance forecast V_t; the volatility forecast is sqrt(V_t) for every model, with no model-specific adjustment. The resulting Jensen bias is common to all models and disclosed, not corrected.",
      ]),
    ] },
    { id: "m-models", title: "Models", body: [
      h("table", { class: "data compact" },
        h("thead", {}, h("tr", {}, h("th", { text: "Model" }), h("th", { text: "Specification" }))),
        h("tbody", {},
          [["Random Walk", "Last five sessions' realised variance, annualised."],
           ["EWMA", "σ²_{t+1} = 0.94·σ²_t + 0.06·r_t², flat over five days."],
           ["HAR", "OLS per asset on 1-, 5- and 22-session realised variance; floored at the smallest in-train value."],
           ["GARCH", "GARCH(1,1) per asset, zero mean, normal QMLE; five-day sum of the variance path. Parameters fixed between refits, filter updated daily."],
           ["XGBoost", "One model pooled across assets, 17 features of market information. Target ln(RV_t / RV22_t), back-transformed with a smearing factor estimated on the validation tail."]]
            .map(([m, s]) => h("tr", {}, h("td", { text: m }), h("td", { text: s }))))),
      p("Every feature at t uses data up to and including the close of t, with at most 66 sessions of lookback. Secondary models (feature tiers and per-asset variants) separate the effect of the feature set from the effect of pooling."),
    ] },
    { id: "m-validation", title: "Walk-forward validation and leakage prevention", body: [
      ul([
        h("span", {}, h("strong", { text: "One refit schedule. " }), "Every model and asset refits every 21 sessions on the same global calendar. The model fitted at refit date R forecasts origins R to R+20."),
        h("span", {}, h("strong", { text: "Purge. " }), "At refit R a training row t is usable only if t + 5 ≤ R, so no training label overlaps the future."),
        h("span", {}, h("strong", { text: "Nested tuning. " }), "Early stopping, the XGBoost grid and the smearing factor use the last 252 usable rows; the fitting portion ends five sessions before that tail."),
        h("span", {}, h("strong", { text: "Expanding window. " }), "Primary; a rolling 1,260-session window is a robustness check."),
        h("span", {}, h("strong", { text: "Identical origins. " }), "For each asset and experiment every model is scored on the same set of origins: those where all models have a forecast and a realised target. Dropped origins are counted by cause."),
        h("span", {}, h("strong", { text: "Holdout. " }), "The final two years were never loaded during development. They were run once, after the specification was frozen and tagged."),
      ]),
      p(`Two experiments differ only in the history the models see: A uses a shorter window, B ${demo ? "starts at the beginning of the synthetic sample" : "starts in 2005"}. The only valid comparison of A and B is B evaluated on A's origins.`),
    ] },
    { id: "m-evaluation", title: "Forecast evaluation", body: [
      code("QLIKE = mean(RVar/V − ln(RVar/V) − 1)        variance MSE = mean((RVar − V)²)"),
      ul([
        "QLIKE and variance MSE rank models: both are robust to noise in the realised-variance proxy. Volatility RMSE and MAE are reported but not used to rank.",
        "Diebold–Mariano tests compare losses with an equal-weighted cosine long-run variance and Student-t critical values. A Bartlett/HLN version is kept as a legacy sensitivity.",
        "p-values are Holm-adjusted within each family of comparisons and each loss.",
        "A test that does not reject means the data cannot distinguish the models at that sample size. It is not evidence that they are equivalent.",
      ]),
    ] },
    { id: "m-execution", title: "Volatility targeting", body: [
      code("w*_t = min(0.10 / sqrt(V_t), 1.5)        held weight h_s = w*_{s−2}"),
      ul([
        `A forecast is available after 16:15 ET on t (${demo ? "the volatility-index close" : "the VIX close"}). The trade executes at the close of t+1 and first earns session t+2: one session of execution lag.`,
        `Simple returns, compounded by product. Cash earns ${demo ? "the short rate" : "the T-bill rate"}; borrowing above 100% pays the rate plus a 50 bp spread. Actual/360 day count, so weekends accrue.`,
        "Transaction cost: 1 bp per unit of turnover, measured against the drifted weight at the close.",
        "Benchmarks: buy & hold, and for each strategy a constant exposure at its own mean weight. That mean is known only afterwards, so it is an attribution benchmark, not an investable rule.",
        "Sharpe intervals use a paired stationary bootstrap (mean block 21 sessions), so strategies and buy & hold share resamples.",
      ]),
    ] },
    { id: "m-var", title: "Value at Risk", body: [
      code("VaR_{t+1} = −σ̂_{t+1} · q_t        breach if R_{t+1} < −VaR_{t+1}"),
      ul([
        "One-day 95% VaR for each asset's simple return, formed at the close of t for session t+1. No execution lag applies.",
        "GARCH and EWMA use their native one-day variance; the others scale their five-day forecast to one day, an approximation whose limits are disclosed.",
        "Filtered historical simulation: q_t is the empirical 5% quantile of past out-of-sample standardised returns, with at least 250 required. Evaluation therefore starts 250 sessions after an asset's first forecast.",
        "Baselines: the normal quantile (−1.645) on the same volatility, and plain historical simulation over 250 sessions.",
        "Kupiec tests the breach rate; Christoffersen tests whether breaches cluster; conditional coverage combines both. Equality is not a breach.",
      ]),
    ] },
    { id: "m-limits", title: "Statistical limitations", body: [
      ul([
        "Five squared returns are a noisy estimate of latent variance; this caps achievable accuracy for every model.",
        "Overlapping targets give roughly one independent observation per five sessions.",
        "A few stress episodes dominate squared-error losses.",
        "Two holdout years give about 100 independent five-day windows and about 25 expected VaR breaches per asset: tests will often fail to separate models.",
        "Sharpe ratios are imprecise: a standard error of roughly 0.4 over seven years and 0.75 over two.",
        "Many comparisons are reported; only the pre-specified one is confirmatory.",
        "Design choices made during development were influenced by development results, even with nested tuning.",
      ]),
    ] },
  ];
}

export function create(root, { market, demo }) {
  const secs = sections(market, demo);
  root.replaceChildren(h("div", { class: "grid", "data-testid": "methodology" },
    h("nav", { class: "span-3 toc", "aria-label": "On this page" },
      h("div", { class: "eyebrow", text: "On this page" }),
      h("ol", {}, secs.map((s) => h("li", {}, h("a", { href: `#${s.id}`, text: s.title,
        onClick: (e) => { e.preventDefault(); document.getElementById(s.id)?.scrollIntoView({ behavior: "smooth", block: "start" }); } }))))),
    h("article", { class: "span-9 prose" },
      h("p", { class: "lede muted", text: "A condensed reference to the frozen design. The repository documents are authoritative: docs/SPECIFICATION.md, docs/XGBOOST.md, docs/BACKTESTING.md and docs/VAR.md." }),
      secs.map((s) => h("section", { id: s.id, class: "prose-section", "aria-labelledby": `${s.id}-h` },
        h("h2", { id: `${s.id}-h`, text: s.title }), ...s.body)))));
  const hash = location.hash && location.hash.slice(1);
  if (hash) requestAnimationFrame(() => document.getElementById(hash)?.scrollIntoView({ block: "start" }));
  return { update() {} };
}
