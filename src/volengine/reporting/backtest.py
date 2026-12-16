"""Milestone 6 development backtest: results, report, charts and write-once storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from volengine.backtest import performance as perf
from volengine.backtest import run as R
from volengine.backtest.strategy import PRIMARY_MODELS, target_weights
from volengine.config import Config
from volengine.data.quality import md_table
from volengine.data.store import _parquet_bytes, _write_new, file_sha256, frame_content_sha256
from volengine.features.build import _git_state
from volengine.reporting import svg
from volengine.reporting.tables import MODEL_ORDER, _fmt
from volengine.validation import metrics
from volengine.validation.walkforward import read_model_manifest

VIEW_LABELS = {
    "A": "View 1: experiment A",
    "B_on_A": "View 2: experiment B forecasts on A's dates (fresh simulation)",
    "B": "View 3: experiment B",
}
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "xgboost", "arch")


@dataclass
class BacktestResults:
    cfgs: tuple[Config, Config]
    tables: dict[str, pd.DataFrame]
    charts: dict[str, str]
    provenance: dict
    views: dict[str, R.View] = field(default_factory=dict)


def _spy_exclusions(exp: R.Experiment) -> pd.DataFrame:
    ticker = exp.cfg.strategy.asset
    runs = [exp.runs[m] for m in MODEL_ORDER]
    sub = [
        type(r)(
            r.model,
            r.role,
            r.predictions[r.predictions["ticker"] == ticker],
            r.no_forecast[r.no_forecast["ticker"] == ticker],
            r.fits,
            r.seconds,
        )
        for r in runs
    ]
    _, excl = metrics.common_origins(sub, exp.targets[exp.targets["ticker"] == ticker])
    excl.insert(0, "experiment", exp.cfg.experiment)
    return excl


def _charts(sim: R.Simulation, cfg: Config) -> dict[str, str]:
    acc, dates = sim.accounts, sim.sched.sessions
    shown = [*PRIMARY_MODELS, R.BUY_HOLD]
    idx = {n: sim.column(n) for n in shown}
    nav = {n: pd.Series(acc.nav[:, j], index=dates) for n, j in idx.items()}
    dd = {
        n: pd.Series(
            1 - s.to_numpy() / np.maximum.accumulate(np.r_[1.0, s.to_numpy()])[1:], index=dates
        )
        for n, s in nav.items()
    }
    roll = {
        n: pd.Series(acc.n_ret[:, j], index=dates).rolling(perf.ROLLING).std(ddof=1)
        * np.sqrt(perf.ANNUAL)
        for n, j in idx.items()
    }
    weights = {n: pd.Series(acc.h[:, j], index=dates) for n, j in idx.items() if n != R.BUY_HOLD}
    turnover = {
        n: pd.Series(np.cumsum(acc.tau[:, j]), index=dates)
        for n, j in idx.items()
        if n != R.BUY_HOLD
    }
    label = VIEW_LABELS[sim.view]
    tv = cfg.strategy.target_vol
    return {
        f"{sim.view}_nav.svg": svg.line_chart(f"{label}: net NAV (log scale)", nav, log_y=True),
        f"{sim.view}_drawdown.svg": svg.line_chart(f"{label}: drawdown", dd),
        f"{sim.view}_rolling_vol.svg": svg.line_chart(
            f"{label}: rolling 66-session realised volatility (target {tv:.0%})", roll, hlines=(tv,)
        ),
        f"{sim.view}_weights.svg": svg.line_chart(
            f"{label}: held SPY weight", weights, hlines=(1.0,)
        ),
        f"{sim.view}_turnover.svg": svg.line_chart(
            f"{label}: cumulative turnover", turnover, y_format="{:.0f}"
        ),
    }


def slice_stats(full: R.Simulation, part: R.Simulation, view: str) -> pd.DataFrame:
    """Continuous slice: ``full``'s returns on ``part``'s sessions, rebased to 1."""
    mask = full.sched.sessions.isin(part.sched.sessions)
    rows = []
    for j, name in enumerate(full.names):
        st = perf.return_stats(
            full.accounts.n_ret[mask, j], full.rf[mask], target_vol=full.params.target_vol
        )
        rows.append(
            {
                "view": view,
                "series": name,
                **st,
                "weight_mean": float(np.mean(full.accounts.h[mask, j])),
                "turnover_ann": float(perf.ANNUAL * np.mean(full.accounts.tau[mask, j])),
                "cost_ann": float(perf.ANNUAL * np.mean(full.accounts.cost[mask, j])),
            }
        )
    return pd.DataFrame(rows)


def reuse_weight_diff(exp: R.Experiment, ticker: str, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Reuse counts and target weights by model, and the garch / garch_tol weight difference."""
    origins = R.common_spy(exp, ticker)
    v = R.forecasts(exp, ticker, origins, ("garch", "garch_tol"))
    w = {
        m: target_weights(v[m].to_numpy(), cfg.strategy.target_vol, cfg.strategy.max_leverage)
        for m in v
    }
    rows = []
    for m in ("garch", "garch_tol"):
        p = exp.runs[m].predictions
        p = p[p["ticker"] == ticker].set_index("date").reindex(origins)
        reused = p["params_reused"].to_numpy(bool)
        rows.append(
            {
                "experiment": exp.cfg.experiment,
                "asset": ticker,
                "model": m,
                "origins": len(origins),
                "reused_origins": int(reused.sum()),
                "max_param_age": int(p["param_age"].max()),
                "weight_mean_on_reused": float(np.mean(w[m][reused])) if reused.any() else np.nan,
                "weight_mean_on_fresh": float(np.mean(w[m][~reused])),
            }
        )
    diff = np.abs(w["garch"] - w["garch_tol"])
    differ = diff > 0
    summary = {
        "experiment": exp.cfg.experiment,
        "asset": ticker,
        "origins_where_weights_differ": int(differ.sum()),
        "max_abs_weight_difference": float(diff.max()),
        "mean_abs_difference_where_differ": float(diff[differ].mean()) if differ.any() else 0.0,
    }
    return pd.DataFrame(rows), summary


def build_results(cfg_a: Config, cfg_b: Config) -> BacktestResults:
    exp_a, exp_b = R.load_experiment(cfg_a), R.load_experiment(cfg_b)
    asset = cfg_a.strategy.asset
    views = {
        "A": R.make_view("A", exp_a, R.common_spy(exp_a, asset), asset),
        "B_on_A": R.make_view("B_on_A", exp_b, R.common_spy(exp_a, asset), asset),
        "B": R.make_view("B", exp_b, R.common_spy(exp_b, asset), asset),
    }
    cfg_of = {"A": cfg_a, "B_on_A": cfg_b, "B": cfg_b}
    t: dict[str, list[pd.DataFrame]] = {
        k: []
        for k in (
            "stats",
            "sessions",
            "bootstrap",
            "sensitivity",
            "rf_lag_stats",
            "windows",
            "spikes",
            "top_forecasts",
            "qlike",
            "origins",
        )
    }
    charts: dict[str, str] = {}
    sims = {}
    for name, view in views.items():
        cfg = cfg_of[name]
        sim = R.simulate(view, R.Params.frozen(cfg))
        sims[name] = sim
        t["stats"].append(R.stats_table(sim, view))
        t["sessions"].append(R.sessions_table(sim))
        t["bootstrap"].append(R.bootstrap_table(sim, cfg))
        t["sensitivity"].append(R.sensitivity(view, cfg))
        lagged = R.simulate(view, R.Params.frozen(cfg, rf_extra_lag=1))
        t["rf_lag_stats"].append(R.stats_table(lagged, view))
        t["windows"].append(R.window_table(sim, R.CRISIS_WINDOWS | R.RECOVERY_WINDOWS))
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
        charts.update(_charts(sim, cfg))
    tables = {k: pd.concat(v, ignore_index=True) for k, v in t.items()}
    tables["slice_stats"] = slice_stats(sims["B"], sims["B_on_A"], "B_slice_on_A")
    tables["spy_exclusions"] = pd.concat(
        [_spy_exclusions(exp_a), _spy_exclusions(exp_b)], ignore_index=True
    )
    # Diagnostics on single assets (not strategies).
    xle, xle_path = R.single_asset_diagnostic(
        exp_a, "XLE", ("xgb_full", "garch"), ("2020-03-01", "2020-06-30"), cfg_a
    )
    tables["xle_diagnostic"] = xle
    tables["xle_path"] = xle_path
    tables["garch_reuse"] = pd.concat(
        [R.garch_reuse(exp_a), R.garch_reuse(exp_b)], ignore_index=True
    )
    reuse_assets = {"A": "XLE", "B": "XLF"}
    diag, wtab, wdiff = [], [], []
    for exp, ticker in ((exp_a, reuse_assets["A"]), (exp_b, reuse_assets["B"])):
        summary, _ = R.single_asset_diagnostic(exp, ticker, ("garch", "garch_tol"), None, exp.cfg)
        diag.append(summary)
        table, diff = reuse_weight_diff(exp, ticker, exp.cfg)
        wtab.append(table)
        wdiff.append(diff)
    tables["reuse_diagnostic"] = pd.concat(diag, ignore_index=True)
    tables["reuse_weights"] = pd.concat(wtab, ignore_index=True)
    tables["reuse_weight_difference"] = pd.DataFrame(wdiff)
    provenance = _provenance(cfg_a, cfg_b, exp_a, exp_b)
    return BacktestResults((cfg_a, cfg_b), tables, charts, provenance, views)


def _provenance(
    cfg_a: Config, cfg_b: Config, exp_a: R.Experiment, exp_b: R.Experiment, holdout: bool = False
) -> dict:
    preds = {}
    for cfg in (cfg_a, cfg_b):
        for m in (*MODEL_ORDER, "garch_tol"):
            man = read_model_manifest(cfg, m, holdout)
            preds[f"{cfg.experiment}/{m}"] = {
                "feature_set_id": man["feature_set_id"],
                "role": man["role"],
                "commit": man["code"]["commit"],
                "dirty": man["code"]["dirty"],
                "content_sha256": man["content_sha256"],
            }
    return {
        "config_hash": {"A": cfg_a.config_hash(), "B": cfg_b.config_hash()},
        "snapshot_id": {"A": exp_a.snapshot_id, "B": exp_b.snapshot_id},
        "strategy": {"A": cfg_a.strategy.model_dump(), "B": cfg_b.strategy.model_dump()},
        "bootstrap": cfg_a.bootstrap.model_dump(),
        "seed": cfg_a.seed,
        "conventions": "docs/BACKTESTING.md",
        "sensitivity_grid": {k: list(v) for k, v in R.SENSITIVITY.items()},
        "diagnostic_constants": {
            "low_weights": list(R.LOW_WEIGHTS),
            "spike_ratio": R.SPIKE_RATIO,
            "capture_min": R.CAPTURE_MIN,
            "crisis_windows": R.CRISIS_WINDOWS,
            "recovery_windows": R.RECOVERY_WINDOWS,
        },
        "predictions": preds,
        "includes_holdout": holdout,
    }


# --------------------------------------------------------------------------- report


def _reuse_wide(reuse: pd.DataFrame) -> pd.DataFrame:
    """Assets with any reused-parameter forecast, garch and garch_tol side by side."""
    wide = reuse.pivot_table(
        index=["experiment", "ticker"], columns="model", values=["reused", "max_param_age"]
    )
    wide.columns = [f"{v}_{m}" for v, m in wide.columns]
    wide = wide.reset_index().astype(
        {c: "int64" for c in wide.columns if c.startswith(("reused", "max_param_age"))}
    )
    return wide[
        (wide["reused_garch"] > 0) | (wide["reused_garch_tol"] > 0) | (wide["ticker"] == "SPY")
    ]


def _pct(x: float, d: int = 2) -> str:
    return "" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _table(frame: pd.DataFrame, pct: tuple[str, ...] = (), digits: int = 4) -> str:
    f = frame.copy()
    for c in pct:
        if c in f:
            f[c] = f[c].map(_pct)
    return md_table(_fmt(f, digits))


SERIES_ORDER = [*PRIMARY_MODELS, R.BUY_HOLD, *[f"const_{m}" for m in PRIMARY_MODELS]]


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["_o"] = f["series"].map({s: i for i, s in enumerate(SERIES_ORDER)})
    return f.sort_values(["_o"]).drop(columns="_o")


def build_report(res: BacktestResults) -> str:
    tb = res.tables
    cfg = res.cfgs[0]
    s = cfg.strategy
    lines = [
        "# Development-period backtest: volatility-targeted SPY (milestone 6)",
        "",
        "Development data only; no holdout row was loaded. Forecasts are the stored "
        "out-of-sample predictions; no model is refitted. Accounting and every convention: "
        "`docs/BACKTESTING.md`. A historical backtest does not demonstrate future profitability.",
        "",
        f"Frozen parameters (7.1): target volatility {s.target_vol:.0%}, maximum weight "
        f"{s.max_leverage}, execution lag {s.execution_lag} session (weight `w*_t` held only in "
        f"session `t+2`), cost {s.cost_bps:g} bp per unit of turnover, borrowing spread "
        f"{s.borrow_spread_bps:g} bp a year over DTB3, day count {s.day_count}. Strategies: the "
        "five primary models; benchmarks: buy-and-hold SPY and one constant-exposure benchmark "
        "per strategy (ex post, attribution only). Secondary and robustness models are not "
        "traded.",
        "",
        "## 1. Evaluation periods and exclusions",
        "",
        "Every strategy and benchmark in a view uses the same accounting sessions, the same "
        "initial state (cash, NAV 1) and the same first trade date. SPY's V6 common origins are "
        "consecutive sessions in every view (no gaps, so no no-signal session).",
        "",
        _table(tb["origins"]),
        "",
        "Origins excluded from SPY's V6 set, by cause (all ten frozen models; the targets of the "
        "last five sessions do not exist yet):",
        "",
        _table(tb["spy_exclusions"]),
        "",
    ]
    stats = tb["stats"]
    perf_cols = [
        "series",
        "cumulative_return",
        "cagr",
        "arithmetic_mean_ann",
        "volatility_ann",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "skewness",
        "excess_kurtosis",
        "worst_session",
    ]
    pct_cols = (
        "cumulative_return",
        "cagr",
        "arithmetic_mean_ann",
        "volatility_ann",
        "max_drawdown",
        "worst_session",
    )
    lines += ["## 2. Primary strategy comparison (net of all costs)", ""]
    for view in ("A", "B_on_A", "B"):
        v = _ordered(stats[stats["view"] == view])
        lines += [f"### {VIEW_LABELS[view]}", "", _table(v[perf_cols], pct_cols), ""]
    lines += [
        "CAGR is geometric; the arithmetic mean is `252·mean(N)`. Sharpe and Sortino use returns "
        "in excess of the same T-bill accrual the cash earns.",
        "",
        "## 3. Risk targeting: realised volatility against the 10% target",
        "",
        "Rolling statistics use complete 66-session windows of net returns. RMSE is against 10%; "
        "'outside band' is the share of windows outside 8-12%.",
        "",
    ]
    rv_cols = [
        "series",
        "volatility_ann",
        "vol_minus_target",
        "rolling_vol_mean",
        "rolling_vol_sd",
        "rolling_vol_q05",
        "rolling_vol_q95",
        "rolling_vol_rmse",
        "rolling_outside_band",
    ]
    for view in ("A", "B_on_A", "B"):
        v = _ordered(stats[(stats["view"] == view) & ~stats["series"].str.startswith("const_")])
        lines += [f"**{VIEW_LABELS[view]}**", "", _table(v[rv_cols], tuple(rv_cols[1:])), ""]
    lines += ["## 4. Exposure, turnover, costs and financing", ""]
    ex_cols = [
        "series",
        "weight_mean",
        "weight_q01",
        "weight_q05",
        "weight_q50",
        "weight_q95",
        "weight_max",
        "cap_binding_share",
        "target_below_0.25",
        "target_below_0.10",
        "turnover_ann",
    ]
    cost_cols = [
        "series",
        "gross_cagr",
        "cagr",
        "gross_sharpe",
        "sharpe",
        "cost_total",
        "cost_ann",
        "cash_interest_ann",
        "borrow_interest_ann",
        "spread_ann",
    ]
    for view in ("A", "B_on_A", "B"):
        v = _ordered(stats[stats["view"] == view])
        lines += [
            f"**{VIEW_LABELS[view]}**: held weights over forecast-driven sessions; cap binding and "
            "very low target weights over origins; annualised turnover.",
            "",
            _table(
                v[v["series"].isin([*PRIMARY_MODELS, R.BUY_HOLD])][ex_cols],
                ("cap_binding_share", "target_below_0.25", "target_below_0.10"),
            ),
            "",
            "Gross (before transaction costs) against net; cost and financing as annualised "
            "fractions of NAV (`cost_total` is the sum over the period).",
            "",
            _table(
                v[cost_cols], tuple(c for c in cost_cols[1:] if c not in ("gross_sharpe", "sharpe"))
            ),
            "",
        ]
    boot = tb["bootstrap"]
    lines += [
        "## 5. Sharpe ratio intervals (S6)",
        "",
        f"Stationary bootstrap, mean block {cfg.bootstrap.mean_block}, "
        f"{cfg.bootstrap.n_resamples:,} resamples, seed {cfg.seed}; paired with buy-and-hold. "
        "95% percentile intervals. No other test is added.",
        "",
        _table(boot),
        "",
    ]
    ql = tb["qlike"].merge(
        stats[["view", "series", "sharpe", "rolling_vol_rmse", "max_drawdown", "volatility_ann"]],
        on=["view", "series"],
    )
    rank_rows = []
    for _view, grp in ql.groupby("view", sort=False):
        g = grp.copy()
        g["rank_qlike"] = g["qlike"].rank()
        g["rank_vol_rmse"] = g["rolling_vol_rmse"].rank()
        g["rank_sharpe"] = g["sharpe"].rank(ascending=False)
        rank_rows.append(g)
        corr_r = g["rank_qlike"].corr(g["rank_vol_rmse"])
        corr_s = g["rank_qlike"].corr(g["rank_sharpe"])
        g.attrs["corr"] = (corr_r, corr_s)
    ranks = pd.concat(rank_rows, ignore_index=True)
    lines += [
        "## 6. Do QLIKE improvements translate into economic risk management?",
        "",
        "SPY QLIKE of each model on the view's origins (forecast evaluation, section 6) next to "
        "the strategy's tracking of the volatility target and its Sharpe ratio. Five models only: "
        "rank agreement is descriptive and carries no inference.",
        "",
        _table(
            ranks[
                [
                    "view",
                    "series",
                    "qlike",
                    "rank_qlike",
                    "rolling_vol_rmse",
                    "rank_vol_rmse",
                    "sharpe",
                    "rank_sharpe",
                    "max_drawdown",
                ]
            ],
            ("rolling_vol_rmse", "max_drawdown"),
        ),
        "",
    ]
    for view, g in zip(ranks["view"].unique(), rank_rows, strict=True):
        c1, c2 = g.attrs["corr"]
        lines.append(
            f"- {VIEW_LABELS[view]}: Spearman rank correlation QLIKE vs target-tracking RMSE "
            f"{c1:.2f}; QLIKE vs Sharpe {c2:.2f}."
        )
    lines += [""]
    sl = tb["slice_stats"]
    comp = []
    for view, frame in (("A", stats), ("B_on_A", stats), ("B_slice_on_A", sl)):
        f = frame[(frame["view"] == view) & frame["series"].isin([*PRIMARY_MODELS, R.BUY_HOLD])]
        comp.append(
            f[
                [
                    "view",
                    "series",
                    "cagr",
                    "volatility_ann",
                    "sharpe",
                    "max_drawdown",
                    "rolling_vol_rmse",
                    "weight_mean",
                    "turnover_ann",
                ]
            ]
        )
    lines += [
        "## 7. Experiment A against B on identical dates",
        "",
        "Views 1 and 2 have identical sessions and initial state and differ only in the "
        "forecasts (ten-year against full-history training). The continuous slice takes view "
        "3's returns on the same sessions (already invested on the first session, no initial "
        "purchase).",
        "",
        _table(
            _ordered(pd.concat(comp, ignore_index=True)).sort_values(["view"], kind="stable"),
            ("cagr", "volatility_ann", "max_drawdown", "rolling_vol_rmse"),
        ),
        "",
    ]
    win = tb["windows"]
    lines += [
        "## 8. Crisis and recovery windows",
        "",
        "E4 crisis windows and the six calendar months after each (fixed before results), "
        "restricted to accounting sessions. A's first held session is 2020-03-02, so its crisis "
        "window starts after the first days of the sell-off. Capture is shown only when "
        "buy-and-hold moved by at least 5%.",
        "",
    ]
    for (view, window), grp in win.groupby(["view", "window"], sort=False):
        g = _ordered(grp)
        lines += [
            f"**{VIEW_LABELS[view]}, {window}** ({g['first'].iloc[0].date()} to "
            f"{g['last'].iloc[0].date()}, {g['sessions'].iloc[0]} sessions)",
            "",
            _table(
                g[
                    [
                        "series",
                        "cumulative_return",
                        "minus_buy_hold",
                        "capture_vs_buy_hold",
                        "volatility_ann",
                        "max_drawdown",
                        "weight_mean",
                        "turnover",
                        "cost",
                    ]
                ],
                ("cumulative_return", "minus_buy_hold", "volatility_ann", "max_drawdown"),
            ),
            "",
        ]
    sp = tb["spikes"]
    lines += [
        "## 9. XGBoost forecast-spike diagnostics",
        "",
        f"Spike: `sqrt(V_t) ≥ {R.SPIKE_RATIO} x rv_22_t`. Defined for every primary model so that "
        "`xgb_full` is compared with the others. `turnover_5_after_spike` is the mean turnover in "
        "the five sessions from the spike origin (the spike's weight trades at the first); "
        "`turnover_5_any_origin` is the same for an average origin. Forecasts are not capped "
        "(milestone 5 approval).",
        "",
        _table(sp, ("spike_share",)),
        "",
        "Largest five forecasts per model:",
        "",
    ]
    top = tb["top_forecasts"].groupby(["view", "series"], sort=False).head(5)
    lines += [_table(top, ("vol_forecast", "rv_22", "realised_vol")), ""]
    lines += [
        "**XLE example (experiment A, single-asset diagnostic, not a strategy).** The documented "
        "spike (XLE, origin 2020-04-02, forecast volatility 229%) under the same rules on XLE's "
        "V6 origins, 2020-03-01 to 2020-06-30:",
        "",
        _table(tb["xle_diagnostic"], ("cumulative_return", "volatility_ann", "max_drawdown")),
        "",
    ]
    path = tb["xle_path"]
    pick = path[
        path["date"].isin(
            pd.to_datetime(
                [
                    "2020-03-02",
                    "2020-03-16",
                    "2020-03-31",
                    "2020-04-02",
                    "2020-04-06",
                    "2020-04-15",
                    "2020-04-30",
                    "2020-05-15",
                    "2020-06-01",
                    "2020-06-30",
                ]
            )
        )
    ]
    lines += [
        "Held weights and NAV (rebased at 2020-03-02) on selected sessions:",
        "",
        _table(pick),
        "",
    ]
    reuse = tb["garch_reuse"]
    spy_reuse = reuse[(reuse["ticker"] == "SPY") & (reuse["model"] == "garch")]
    lines += [
        "## 10. GARCH parameter reuse",
        "",
        f"SPY `garch` forecasts on reused parameters: {int(spy_reuse['reused'].sum())} "
        f"(maximum parameter age {int(spy_reuse['max_param_age'].max())} sessions, i.e. the "
        "ordinary 21-session refit cycle). Reuse therefore has no effect on the primary SPY "
        "strategy in either experiment. Reuse by asset on the V6 origins:",
        "",
        _table(_reuse_wide(reuse)),
        "",
        "Single-asset diagnostics where reuse is longest (XLE in A, XLF in B), `garch` against "
        "the milestone 4 sensitivity variant `garch_tol` (more and longer reuse). Mean target "
        "weights on origins with reused and with freshly estimated parameters:",
        "",
        _table(tb["reuse_weights"]),
        "",
        "Target-weight difference between `garch` and `garch_tol` (non-zero only where their "
        "parameters differ):",
        "",
        _table(tb["reuse_weight_difference"]),
        "",
        "Hypothetical single-asset volatility targeting over the whole period (diagnostic only):",
        "",
        _table(tb["reuse_diagnostic"], ("cumulative_return", "volatility_ann", "max_drawdown")),
        "",
    ]
    rl = tb["rf_lag_stats"]
    base = stats.set_index(["view", "series"])
    lag = rl.set_index(["view", "series"])
    delta = pd.DataFrame(
        {
            "cagr_frozen": base["cagr"],
            "cagr_rf_lagged": lag["cagr"],
            "sharpe_frozen": base["sharpe"],
            "sharpe_rf_lagged": lag["sharpe"],
        }
    ).reset_index()
    delta = delta[delta["series"].isin([*PRIMARY_MODELS, R.BUY_HOLD])]
    lines += [
        "## 11. Robustness (reported separately from the primary results)",
        "",
        "**Publication-lagged financing** (approved 2026-12-10): `rf_s` uses `DTB3_{s-2}` for "
        "cash interest and borrowing; everything else frozen.",
        "",
        _table(delta, ("cagr_frozen", "cagr_rf_lagged")),
        "",
    ]
    sens = tb["sensitivity"]
    summ = (
        sens[sens["series"] != R.BUY_HOLD]
        .groupby(["view", "series"], sort=False)
        .agg(
            sharpe_min=("sharpe", "min"),
            sharpe_frozen=("sharpe", lambda x: x[sens.loc[x.index, "frozen"]].iloc[0]),
            sharpe_max=("sharpe", "max"),
            mdd_min=("max_drawdown", "min"),
            mdd_max=("max_drawdown", "max"),
            vol_rmse_min=("rolling_vol_rmse", "min"),
            vol_rmse_max=("rolling_vol_rmse", "max"),
        )
        .reset_index()
    )
    lines += [
        "**7.6 sensitivity grid** (target volatility {8, 10, 12, 15}%, cap {1.0, 1.5, 2.0}, cost "
        "{0, 1, 5, 10} bp, lag {0, 1}: 96 cells per strategy and view). Reported to show "
        "fragility; never used to choose parameters. Lag 0 is not executable (the forecast "
        "exists only after 16:15). Range across all 96 cells:",
        "",
        _table(summ, ("mdd_min", "mdd_max", "vol_rmse_min", "vol_rmse_max")),
        "",
    ]
    one = sens[(sens["target_vol"] == s.target_vol) & (sens["cap"] == s.max_leverage)]
    piv = one.pivot_table(
        index=["view", "series"], columns=["lag", "cost_bps"], values="sharpe"
    ).reset_index()
    piv.columns = ["view", "series", *[f"lag{lag_}_{c:g}bp" for lag_, c in piv.columns[2:]]]
    lines += ["Sharpe ratio by cost and lag at the frozen target and cap:", "", _table(piv), ""]
    bh = sens[sens["series"] == R.BUY_HOLD][["view", "lag", "cost_bps", "sharpe"]]
    lines += ["Buy-and-hold (one purchase, so cost barely matters):", "", _table(bh), ""]
    lines += [
        "## 12. Charts",
        "",
        *[f"- [{name}]({name})" for name in sorted(res.charts)],
        "",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- storage


def _tables_hash(res: BacktestResults) -> dict[str, str]:
    out = {f"{k}.parquet": frame_content_sha256(v) for k, v in res.tables.items()}
    return out


def write_backtest(
    res: BacktestResults, root: Path, report: str, prefix: str = "dev"
) -> tuple[Path, bool]:
    """Write once to ``root/backtest/dev-<A>-<B>-<predictions>``; a rerun must match."""
    a, b = res.cfgs
    pred_hash = frame_content_sha256(
        pd.DataFrame(
            [
                {"key": k, "hash": json.dumps(v["content_sha256"], sort_keys=True)}
                for k, v in sorted(res.provenance["predictions"].items())
            ]
        )
    )[:10]
    directory = (
        root / "backtest" / f"{prefix}-A{a.config_hash()[:8]}-B{b.config_hash()[:8]}-{pred_hash}"
    )
    content = {
        **_tables_hash(res),
        "report.md": _sha(report.encode()),
        **{k: _sha(v.encode()) for k, v in res.charts.items()},
    }
    if directory.exists():
        stored = json.loads((directory / "manifest.json").read_text())["content_sha256"]
        if stored != content:
            raise FileExistsError(f"{directory} exists with different content; remove it by hand")
        return directory, False
    directory.mkdir(parents=True)
    files = {}
    for k, v in res.tables.items():
        path = directory / f"{k}.parquet"
        _write_new(path, _parquet_bytes(v, index=False))
        files[path.name] = file_sha256(path)
    for name, text in {"report.md": report, **res.charts}.items():
        path = directory / name
        _write_new(path, text.encode())
        files[name] = file_sha256(path)
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "code": _git_state(),
        "environment": {
            "python": __import__("platform").python_version(),
            **{p: version(p) for p in PACKAGES},
        },
        "content_sha256": content,
        "files": files,
        **res.provenance,
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n").encode(),
    )
    return directory, True


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()
