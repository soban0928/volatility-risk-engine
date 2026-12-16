"""Holdout backtest and VaR results (``docs/HOLDOUT_PROTOCOL.md`` sections 7 and 8).

Everything is computed by the frozen development functions of
``backtest.run``, ``risk.run`` and ``risk.var``; this module only selects the
holdout period, applies the pre-declared boundary conventions and labels the
output. Nothing is refitted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volengine.backtest import run as R
from volengine.config import Config
from volengine.data.quality import md_table
from volengine.reporting import backtest as RB
from volengine.reporting import var as RV
from volengine.risk import run as VR

HOLDOUT_NOTE = (
    "**Holdout period**, single logged run (`docs/HOLDOUT_PROTOCOL.md`, `docs/HOLDOUT_LOG.md`). "
    "Reserved historical holdout, not a prospective experiment: the period had largely "
    "happened when the project was designed. Secondary results (only the forecast "
    "comparison of protocol section 6 is confirmatory)."
)


# --------------------------------------------------------------------------- backtest


def build_holdout_backtest(cfg_a: Config, cfg_b: Config) -> RB.BacktestResults:
    """Fresh holdout portfolios per view (S4 at the holdout boundary) and the continuous slice."""
    hold = {e: R.load_experiment(c, period="holdout") for e, c in (("A", cfg_a), ("B", cfg_b))}
    full = {e: R.load_experiment(c, period="full") for e, c in (("A", cfg_a), ("B", cfg_b))}
    asset = cfg_a.strategy.asset
    a_origins = R.common_spy(hold["A"], asset)
    views = {
        "A": R.make_view("A", hold["A"], a_origins, asset),
        "B_on_A": R.make_view("B_on_A", hold["B"], a_origins, asset),
        "B": R.make_view("B", hold["B"], R.common_spy(hold["B"], asset), asset),
    }
    cfg_of = {"A": cfg_a, "B_on_A": cfg_b, "B": cfg_b}
    keys = ("stats", "sessions", "bootstrap", "rf_lag_stats", "spikes", "top_forecasts")
    t: dict[str, list[pd.DataFrame]] = {k: [] for k in (*keys, "qlike", "origins", "slice")}
    charts: dict[str, str] = {}
    for name, view in views.items():
        cfg = cfg_of[name]
        sim = R.simulate(view, R.Params.frozen(cfg))
        t["stats"].append(R.stats_table(sim, view))
        t["sessions"].append(R.sessions_table(sim))
        t["bootstrap"].append(R.bootstrap_table(sim, cfg))
        lagged = R.simulate(view, R.Params.frozen(cfg, rf_extra_lag=1))
        t["rf_lag_stats"].append(R.stats_table(lagged, view))
        t["spikes"].append(R.spike_table(sim, view))
        t["top_forecasts"].append(R.top_forecasts(view, sim))
        t["qlike"].append(R.qlike_by_model(view))
        t["origins"].append(
            pd.DataFrame(
                [
                    {
                        "view": name,
                        "forecast_experiment": view.experiment,
                        "origins": len(view.origins),
                        "first_origin": view.origins[0],
                        "last_origin": view.origins[-1],
                        "accounting_sessions": len(sim.sched.sessions),
                        "first_session": sim.sched.sessions[0],
                        "last_session": sim.sched.sessions[-1],
                        "origin_gaps": int(
                            (~sim.sched.initial_cash & (sim.sched.source < 0)).sum()
                        ),
                    }
                ]
            )
        )
        # Continuous slice: the same view simulated from its first development origin.
        exp_full = full["A" if name == "A" else "B"]
        origins = R.common_spy(full["A"] if name != "B" else exp_full, asset)
        full_sim = R.simulate(R.make_view(name, exp_full, origins, asset), R.Params.frozen(cfg))
        t["slice"].append(RB.slice_stats(full_sim, sim, f"{name}_continuous_slice"))
        charts.update({f"holdout_{k}": v for k, v in RB._charts(sim, cfg).items()})
    tables = {k: pd.concat(v, ignore_index=True) for k, v in t.items()}
    tables["spy_exclusions"] = pd.concat(
        [RB._spy_exclusions(hold["A"]), RB._spy_exclusions(hold["B"])], ignore_index=True
    )
    tables["garch_reuse"] = pd.concat(
        [R.garch_reuse(hold["A"]), R.garch_reuse(hold["B"])], ignore_index=True
    )
    diag, wtab, wdiff = [], [], []
    for exp, ticker in ((hold["A"], "XLE"), (hold["B"], "XLF")):  # milestone 6 assets
        summary, _ = R.single_asset_diagnostic(exp, ticker, ("garch", "garch_tol"), None, exp.cfg)
        diag.append(summary)
        table, diff = RB.reuse_weight_diff(exp, ticker, exp.cfg)
        wtab.append(table)
        wdiff.append(diff)
    tables["reuse_diagnostic"] = pd.concat(diag, ignore_index=True)
    tables["reuse_weights"] = pd.concat(wtab, ignore_index=True)
    tables["reuse_weight_difference"] = pd.DataFrame(wdiff)
    provenance = RB._provenance(cfg_a, cfg_b, hold["A"], hold["B"], holdout=True)
    provenance["period"] = "holdout"
    provenance["holdout_start"] = {
        "A": str(hold["A"].holdout_start.date()),
        "B": str(hold["B"].holdout_start.date()),
    }
    provenance["initialisation"] = (
        "fresh portfolio per view: all cash with NAV 1 at the close of the first holdout "
        "common origin (S4); continuous slice reported separately"
    )
    return RB.BacktestResults((cfg_a, cfg_b), tables, charts, provenance, views)


def _pct(x, d=2) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def holdout_backtest_report(res: RB.BacktestResults) -> str:
    s = res.tables["stats"]
    b = res.tables["bootstrap"]
    o = res.tables["origins"]
    cols = ["view", "series", "cagr", "volatility_ann", "sharpe", "max_drawdown", "weight_mean"]
    shown = s[[*cols, "turnover_ann", "cost_ann", "vol_minus_target"]].copy()
    for c in ("cagr", "volatility_ann", "max_drawdown", "cost_ann", "vol_minus_target"):
        shown[c] = shown[c].map(_pct)
    sl = res.tables["slice"][["view", "series", "cagr", "volatility_ann", "sharpe", "max_drawdown"]]
    sl = sl.assign(**{c: sl[c].map(_pct) for c in ("cagr", "volatility_ann", "max_drawdown")})
    boot = b.copy()
    lines = [
        "# Holdout backtest: volatility-targeted SPY strategies",
        "",
        HOLDOUT_NOTE,
        "",
        "Frozen parameters (7.1): 10% target, cap 1.5, one-session lag, 1 bp cost, 50 bp "
        "borrowing spread, ACT/360 on DTB3. **Initialisation:** each view is a fresh "
        "portfolio, all cash with NAV 1 at the close of its first holdout common origin; the "
        "first trade is at the next close and is charged (S4). Power: about two years of "
        "sessions; a Sharpe ratio's standard error is roughly 0.75 (9.5).",
        "",
        "## Sessions",
        "",
        md_table(o),
        "",
        "## Net statistics (fresh holdout portfolios)",
        "",
        md_table(shown),
        "",
        "## Bootstrap 95% intervals (S6: stationary, mean block 21, 10,000 draws, seed fixed)",
        "",
        md_table(boot.round(4)),
        "",
        "## Continuous slice (secondary; already invested on the first holdout session)",
        "",
        md_table(sl),
        "",
        "## Robustness: publication-lagged financing (DTB3 of s-2)",
        "",
        md_table(res.tables["rf_lag_stats"][["view", "series", "cagr", "sharpe"]].round(4)),
        "",
        "Not run on the holdout, as frozen: the sensitivity grid (7.6, development only).",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- VaR


def build_holdout_var(cfg_a: Config, cfg_b: Config) -> RV.VarResults:
    """VaR on the continuous full-calendar run (residual history not reset at H), evaluated on
    holdout origins ``t >= H``; 'combined' is every evaluated session of that run."""
    exps = {
        "A": R.load_experiment(cfg_a, extra_models=(), period="full"),
        "B": R.load_experiment(cfg_b, extra_models=(), period="full"),
    }
    starts = {}
    frames, origins, verification = {}, [], []
    for key, exp in exps.items():
        parts = []
        start = exp.holdout_start
        starts[key] = start
        tickers = [t for t in exp.cfg.data.tickers if (exp.common["ticker"] == t).any()]
        for ticker in tickers:
            verification.append(VR.verify_variances(exp, ticker))
            res = VR.asset_var(exp, ticker)
            parts.append(res.frame)
            n = res.residual_counts
            held = res.frame[(res.frame["origin"] >= start) & (res.frame["method"] == "hs")]
            origins.append(
                {
                    "experiment": key,
                    "ticker": ticker,
                    "holdout_v6_origins": int((n.index >= start).sum()),
                    "holdout_evaluated": len(held),
                    "first_holdout_eval_origin": held["origin"].min() if len(held) else pd.NaT,
                    "last_holdout_eval_origin": held["origin"].max() if len(held) else pd.NaT,
                    "residuals_at_first_holdout_origin": (
                        int(held["n_residuals"].iloc[0]) if len(held) else 0
                    ),
                    "full_run_first_eval_origin": res.origins["first_eval_origin"],
                    "full_run_excluded_invalid_variance": res.origins["excluded_invalid_variance"],
                }
            )
        frames[key] = pd.concat(parts, ignore_index=True)
    combined, _ = VR.make_views(frames)
    hold_frames = {k: f[f["origin"] >= starts[k]] for k, f in frames.items()}
    forecasts, b_on_a_excl = VR.make_views(hold_frames)
    tables = {
        "forecasts": forecasts,
        "coverage": VR.coverage_table(forecasts),
        "combined_coverage": VR.coverage_table(combined),
        "cuts": VR.cut_table(forecasts),
        "origins": pd.DataFrame(origins),
        "b_on_a_exclusions": b_on_a_excl,
        "verification": pd.DataFrame(verification),
        "spikes": VR.spike_table(forecasts, exps),
    }
    provenance = RV._provenance(cfg_a, cfg_b, exps, None, holdout=True)
    provenance["period"] = "holdout"
    provenance["holdout_start"] = {k: str(v.date()) for k, v in starts.items()}
    provenance["residual_history"] = "continuous full-calendar run; not reset at the holdout start"
    return RV.VarResults((cfg_a, cfg_b), tables, RV._charts(forecasts), provenance)


def holdout_var_report(res: RV.VarResults) -> str:
    cov = res.tables["coverage"]
    cols = [
        "view", "ticker", "model", "method", "T", "expected", "breaches", "rate",
        "p_pof", "p_ind", "status_ind", "p_cc", "longest_run", "pinball",
    ]  # fmt: skip
    spy = cov[cov["ticker"] == "SPY"][cols].copy()
    spy["rate"] = spy["rate"].map(_pct)
    comb = res.tables["combined_coverage"]
    comb = comb[comb["ticker"] == "SPY"][cols].copy()
    comb["rate"] = comb["rate"].map(_pct)
    lines = [
        "# Holdout VaR: one-day 95%",
        "",
        HOLDOUT_NOTE,
        "",
        "Residual history continues across the holdout start (filtered historical simulation "
        "over all past out-of-sample residuals). Breach if R_{t+1} < -VaR. About 25 breaches "
        "are expected per asset over two years: failure to reject is **not** evidence of "
        "correct calibration.",
        "",
        "## Eligibility",
        "",
        md_table(res.tables["origins"]),
        "",
        "## SPY coverage (holdout)",
        "",
        md_table(spy.round(4)),
        "",
        "## SPY coverage, combined (every evaluated session of the continuous run)",
        "",
        md_table(comb.round(4)),
        "",
        "All assets: `coverage.parquet`; cuts by year: `cuts.parquet`.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "build_holdout_backtest",
    "build_holdout_var",
    "holdout_backtest_report",
    "holdout_var_report",
]
