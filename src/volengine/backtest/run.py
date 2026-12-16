"""Backtest: views, benchmarks, sensitivity, robustness and diagnostics.

Implements ``docs/BACKTESTING.md``. Forecasts come only from the stored
prediction artifacts (verified on load); nothing is refitted. Development data
by default (:func:`load_dataset` truncates before the holdout); the holdout
periods of :func:`load_experiment` follow ``docs/HOLDOUT_PROTOCOL.md``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from volengine.backtest import performance as perf
from volengine.backtest.engine import Accounts, BacktestError, run_accounts
from volengine.backtest.strategy import (
    PRIMARY_MODELS,
    Schedule,
    constant_targets,
    held_targets,
    schedule,
    target_weights,
    uncapped_weights,
)
from volengine.config import Config
from volengine.data.store import load_dataset
from volengine.features.build import load_feature_set
from volengine.holdout import restrict_run
from volengine.reporting.tables import MODEL_ORDER
from volengine.validation import metrics
from volengine.validation.walkforward import ModelRun, load_model_run

BUY_HOLD = "buy_hold"
CRISIS_WINDOWS = {  # specification E4
    "crisis 2008-09 to 2009-03": ("2008-09-01", "2009-03-31"),
    "crisis 2020-02-20 to 2020-04-30": ("2020-02-20", "2020-04-30"),
}
RECOVERY_WINDOWS = {  # six calendar months after each E4 window (fixed before results)
    "recovery 2009-04 to 2009-09": ("2009-04-01", "2009-09-30"),
    "recovery 2020-05 to 2020-10": ("2020-05-01", "2020-10-31"),
}
LOW_WEIGHTS = (0.25, 0.10)  # "very low target exposure" thresholds, fixed before results
CAPTURE_MIN = 0.05  # return capture is reported only if |buy-and-hold return| >= 5%
SPIKE_RATIO = 1.5  # spike: sqrt(V) >= 1.5 x rv_22 at the origin
SENSITIVITY = {
    "target_vol": (0.08, 0.10, 0.12, 0.15),
    "cap": (1.0, 1.5, 2.0),
    "cost_bps": (0.0, 1.0, 5.0, 10.0),
    "lag": (0, 1),
}


@dataclass(frozen=True)
class Params:
    target_vol: float
    cap: float
    cost: float  # proportional, e.g. 1e-4
    lag: int
    spread_bps: float
    day_count: int
    rf_extra_lag: int = 0  # 1 = publication-lagged financing (DTB3_{s-2})

    @classmethod
    def frozen(cls, cfg: Config, **overrides) -> Params:
        s = cfg.strategy
        base = cls(
            target_vol=s.target_vol,
            cap=s.max_leverage,
            cost=s.cost_bps / 1e4,
            lag=s.execution_lag,
            spread_bps=s.borrow_spread_bps,
            day_count=s.day_count,
        )
        return base if not overrides else cls(**{**base.__dict__, **overrides})


@dataclass
class Market:
    """One asset's returns and the cash-rate series of one experiment."""

    calendar: pd.DatetimeIndex
    simple_return: pd.Series  # indexed by date
    dtb3_carried: pd.Series  # indexed by date, percent
    rf_simple: pd.Series  # stored S1 cash return, for verification

    def returns(self, sessions: pd.DatetimeIndex) -> np.ndarray:
        r = self.simple_return.reindex(sessions).to_numpy("float64")
        if not np.isfinite(r).all():
            raise BacktestError("missing asset return on an accounting session")
        return r

    def rates(self, sessions: pd.DatetimeIndex, p: Params) -> tuple[np.ndarray, np.ndarray]:
        """``rf_s`` (S1, optionally publication-lagged) and the spread ``b_s`` (S2)."""
        pos = self.calendar.get_indexer(sessions)
        if (pos - 1 - p.rf_extra_lag < 0).any():
            raise BacktestError("no cash rate before the first accounting session")
        days = (self.calendar[pos] - self.calendar[pos - 1]).days.to_numpy("float64")
        rate = self.dtb3_carried.reindex(self.calendar[pos - 1 - p.rf_extra_lag]).to_numpy(
            "float64"
        )
        if not np.isfinite(rate).all():
            raise BacktestError("missing cash rate on an accounting session")
        rf = rate / 100.0 / p.day_count * days
        if p.rf_extra_lag == 0:
            stored = self.rf_simple.reindex(sessions).to_numpy("float64")
            if not np.allclose(rf, stored, rtol=0, atol=1e-15):
                raise BacktestError("cash rate differs from the stored rf_simple (S1)")
        b = p.spread_bps / 1e4 / p.day_count * days
        return rf, b


@dataclass
class View:
    name: str  # "A", "B_on_A", "B"
    experiment: str
    market: Market
    origins: pd.DatetimeIndex  # SPY common origins of the view
    v: pd.DataFrame  # origins x primary models, the stored V
    rvar: pd.Series  # realised target at each origin (for QLIKE)
    rv22: pd.Series  # feature rv_22 at each origin (spike definition)
    exclusions: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class Experiment:
    cfg: Config
    runs: dict[str, ModelRun]
    common: pd.DataFrame
    exclusions: pd.DataFrame
    features: pd.DataFrame
    targets: pd.DataFrame
    dataset_prices: pd.DataFrame
    market: Market
    snapshot_id: str
    holdout_start: pd.Timestamp | None = None  # H, set for the holdout periods only


PERIODS = ("development", "holdout", "full")


def load_experiment(
    cfg: Config, extra_models: tuple[str, ...] = ("garch_tol",), period: str = "development"
) -> Experiment:
    """Stored forecasts and data of one experiment.

    - ``development``: the development artifacts; no holdout row is loaded (H2).
    - ``holdout``: the full-calendar run, restricted to holdout origins ``t >= H``.
    - ``full``: the full-calendar run, every origin (continuous VaR residual history
      and the continuous strategy slice, ``docs/HOLDOUT_PROTOCOL.md`` 7-8).
    """
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}")
    holdout = period != "development"
    ds = load_dataset(cfg, include_holdout=holdout)
    fs = load_feature_set(cfg, include_holdout=holdout)
    runs = {m: load_model_run(cfg, m, holdout) for m in (*MODEL_ORDER, *extra_models)}
    for m in PRIMARY_MODELS:
        if runs[m].role != "primary":
            raise BacktestError(f"{m} is stored with role {runs[m].role!r}, not primary")
    targets = fs.targets
    if period == "holdout":
        start = ds.dates.holdout_start
        runs = {m: restrict_run(r, start) for m, r in runs.items()}
        targets = targets[targets["date"] >= start].reset_index(drop=True)
    fs = replace(fs, targets=targets)
    common, exclusions = metrics.common_origins([runs[m] for m in MODEL_ORDER], fs.targets)
    return Experiment(
        cfg=cfg,
        runs=runs,
        common=common,
        exclusions=exclusions,
        features=fs.features,
        targets=fs.targets,
        dataset_prices=ds.prices,
        market=market_for(ds, cfg.strategy.asset),
        snapshot_id=ds.snapshot_id,
        holdout_start=ds.dates.holdout_start if holdout else None,
    )


def market_for(ds, ticker: str) -> Market:
    prices = ds.prices[ds.prices["ticker"] == ticker].set_index("date")
    tbill = ds.tbill.set_index("date")
    return Market(
        calendar=ds.calendar,
        simple_return=prices["simple_return"],
        dtb3_carried=tbill["dtb3_carried"],
        rf_simple=tbill["rf_simple"],
    )


def _asset_market(exp: Experiment, ticker: str) -> Market:
    prices = exp.dataset_prices[exp.dataset_prices["ticker"] == ticker].set_index("date")
    return Market(
        exp.market.calendar, prices["simple_return"], exp.market.dtb3_carried, exp.market.rf_simple
    )


def forecasts(exp: Experiment, ticker: str, origins, models=PRIMARY_MODELS) -> pd.DataFrame:
    """Stored ``V`` for ``models`` on ``origins``; every origin must have a forecast."""
    out = {}
    for m in models:
        p = exp.runs[m].predictions
        p = p[p["ticker"] == ticker].set_index("date")["V"]
        v = p.reindex(origins)
        if v.isna().any():
            raise BacktestError(f"{m} has no stored forecast at {int(v.isna().sum())} origins")
        out[m] = v.to_numpy("float64")
    return pd.DataFrame(out, index=origins)


def make_view(name: str, exp: Experiment, origins: pd.DatetimeIndex, ticker: str = "SPY") -> View:
    feats = exp.features[exp.features["ticker"] == ticker].set_index("date")
    rvar = exp.common[exp.common["ticker"] == ticker].set_index("date")["rvar"].reindex(origins)
    if rvar.isna().any():
        raise BacktestError(f"view {name}: an origin is not in {exp.cfg.experiment}'s V6 set")
    return View(
        name=name,
        experiment=exp.cfg.experiment,
        market=exp.market if ticker == exp.cfg.strategy.asset else _asset_market(exp, ticker),
        origins=origins,
        v=forecasts(exp, ticker, origins),
        rvar=rvar,
        rv22=feats["rv_22"].reindex(origins),
        exclusions=exp.exclusions,
    )


def common_spy(exp: Experiment, ticker: str = "SPY") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        np.sort(exp.common.loc[exp.common["ticker"] == ticker, "date"].unique())
    )


# --------------------------------------------------------------------------- simulation


@dataclass
class Simulation:
    view: str
    params: Params
    sched: Schedule
    names: list[str]
    accounts: Accounts
    rf: np.ndarray
    wstar: pd.DataFrame  # origins x strategies (capped)

    def column(self, name: str) -> int:
        return self.names.index(name)


def simulate(view: View, p: Params, models=PRIMARY_MODELS, benchmarks: bool = True) -> Simulation:
    """Strategies, buy-and-hold and constant-exposure benchmarks on one view."""
    sched = schedule(view.market.calendar, view.origins, p.lag)
    r = view.market.returns(sched.sessions)
    rf, b = view.market.rates(sched.sessions, p)
    wstar = pd.DataFrame(
        {m: target_weights(view.v[m].to_numpy(), p.target_vol, p.cap) for m in models},
        index=view.origins,
    )
    cols = [held_targets(sched, wstar[m].to_numpy()) for m in models]
    names = list(models)
    if benchmarks:
        cols.append(constant_targets(sched, 1.0))
        names.append(BUY_HOLD)
    acc = run_accounts(np.column_stack(cols), r, rf, b, p.cost)
    if benchmarks:
        driven = ~sched.initial_cash
        wbar = [float(np.nanmean(acc.h[driven, j])) for j in range(len(models))]
        const = run_accounts(
            np.column_stack([constant_targets(sched, w) for w in wbar]), r, rf, b, p.cost
        )
        acc = _concat(acc, const)
        names += [f"const_{m}" for m in models]
    return Simulation(view.name, p, sched, names, acc, rf, wstar)


def _concat(a: Accounts, b: Accounts) -> Accounts:
    return Accounts(
        **{
            f: np.concatenate([getattr(a, f), getattr(b, f)], axis=-1)
            for f in Accounts.__dataclass_fields__
        }
    )


def series_stats(sim: Simulation, j: int) -> dict:
    acc = sim.accounts
    alive = np.isfinite(acc.n_ret[:, j])
    n_ret, g, rf = acc.n_ret[alive, j], acc.g[alive, j], sim.rf[alive]
    out = perf.return_stats(
        n_ret, rf, start_nav=float(acc.nav0[j]), target_vol=sim.params.target_vol
    )
    gross = perf.return_stats(g, rf)
    out.update(
        {f"gross_{k}": gross[k] for k in ("cumulative_return", "cagr", "volatility_ann", "sharpe")}
    )
    driven = ~sim.sched.initial_cash & alive
    out.update(perf.weight_stats(acc.h[driven, j]))
    out.update(
        {
            "turnover_ann": float(perf.ANNUAL * np.mean(acc.tau[alive, j])),
            "cost_total": float(np.sum(acc.cost[alive, j])),
            "cost_ann": float(perf.ANNUAL * np.mean(acc.cost[alive, j])),
            "cash_interest_ann": float(perf.ANNUAL * np.mean(acc.cash_interest[alive, j])),
            "borrow_interest_ann": float(perf.ANNUAL * np.mean(acc.borrow_interest[alive, j])),
            "spread_ann": float(perf.ANNUAL * np.mean(acc.spread[alive, j])),
            "spread_total": float(np.sum(acc.spread[alive, j])),
            "no_signal_sessions": int(acc.no_signal[:, j].sum()),
            "ruined": bool(acc.ruined[j]),
            "first_session": sim.sched.sessions[0],
            "last_session": sim.sched.sessions[-1],
        }
    )
    return out


def stats_table(sim: Simulation, view: View) -> pd.DataFrame:
    rows = []
    for j, name in enumerate(sim.names):
        row = {"view": sim.view, "series": name, **series_stats(sim, j)}
        if name in sim.wstar:
            raw = uncapped_weights(view.v[name].to_numpy(), sim.params.target_vol)
            w = sim.wstar[name].to_numpy()
            row["cap_binding_share"] = float(np.mean(raw > sim.params.cap))
            for lim in LOW_WEIGHTS:
                row[f"target_below_{lim:.2f}"] = float(np.mean(w < lim))
        rows.append(row)
    return pd.DataFrame(rows)


def sessions_table(sim: Simulation) -> pd.DataFrame:
    acc = sim.accounts
    frames = []
    for j, name in enumerate(sim.names):
        frames.append(
            pd.DataFrame(
                {
                    "view": sim.view,
                    "series": name,
                    "date": sim.sched.sessions,
                    "h": acc.h[:, j],
                    "g": acc.g[:, j],
                    "d": acc.d[:, j],
                    "tau": acc.tau[:, j],
                    "cost": acc.cost[:, j],
                    "n_ret": acc.n_ret[:, j],
                    "nav": acc.nav[:, j],
                    "gross_nav": acc.gross_nav[:, j],
                    "rf": sim.rf,
                    "cash_interest": acc.cash_interest[:, j],
                    "borrow_interest": acc.borrow_interest[:, j],
                    "spread": acc.spread[:, j],
                    "no_signal": acc.no_signal[:, j],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def bootstrap_table(sim: Simulation, cfg: Config) -> pd.DataFrame:
    names = [*PRIMARY_MODELS, BUY_HOLD]
    idx = [sim.column(n) for n in names]
    excess = sim.accounts.n_ret[:, idx] - sim.rf[:, None]
    out = perf.bootstrap_sharpe(
        excess, names, BUY_HOLD, cfg.bootstrap.n_resamples, cfg.bootstrap.mean_block, cfg.seed
    )
    out.insert(0, "view", sim.view)
    return out


# --------------------------------------------------------------------------- sensitivity


def sensitivity(view: View, cfg: Config) -> pd.DataFrame:
    """7.6 grid: every cell for every strategy plus buy-and-hold per cost and lag."""
    rows = []
    base = Params.frozen(cfg)
    for lag in SENSITIVITY["lag"]:
        p = Params(**{**base.__dict__, "lag": lag})
        sched = schedule(view.market.calendar, view.origins, lag)
        r = view.market.returns(sched.sessions)
        rf, b = view.market.rates(sched.sessions, p)
        cols, costs, labels = [], [], []
        for m, tv, cap, cb in itertools.product(
            PRIMARY_MODELS, SENSITIVITY["target_vol"], SENSITIVITY["cap"], SENSITIVITY["cost_bps"]
        ):
            w = target_weights(view.v[m].to_numpy(), tv, cap)
            cols.append(held_targets(sched, w))
            costs.append(cb / 1e4)
            labels.append((m, tv, cap, cb))
        for cb in SENSITIVITY["cost_bps"]:
            cols.append(constant_targets(sched, 1.0))
            costs.append(cb / 1e4)
            labels.append((BUY_HOLD, np.nan, np.nan, cb))
        acc = run_accounts(np.column_stack(cols), r, rf, b, np.array(costs))
        for j, (m, tv, cap, cb) in enumerate(labels):
            st = perf.return_stats(
                acc.n_ret[:, j],
                rf,
                start_nav=float(acc.nav0[j]),
                target_vol=tv if tv == tv else None,
            )
            driven = ~sched.initial_cash
            rows.append(
                {
                    "view": view.name,
                    "series": m,
                    "target_vol": tv,
                    "cap": cap,
                    "cost_bps": cb,
                    "lag": lag,
                    "frozen": bool(
                        tv == base.target_vol
                        and cap == base.cap
                        and cb == base.cost * 1e4
                        and lag == base.lag
                    ),
                    **{
                        k: st[k]
                        for k in (
                            "cumulative_return",
                            "cagr",
                            "volatility_ann",
                            "sharpe",
                            "max_drawdown",
                        )
                    },
                    "rolling_vol_rmse": st.get("rolling_vol_rmse", np.nan),
                    "vol_minus_target": st.get("vol_minus_target", np.nan),
                    "weight_mean": float(np.mean(acc.h[driven, j])),
                    "turnover_ann": float(perf.ANNUAL * np.mean(acc.tau[:, j])),
                    "cost_ann": float(perf.ANNUAL * np.mean(acc.cost[:, j])),
                    "ruined": bool(acc.ruined[j]),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- diagnostics


def window_table(sim: Simulation, windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Per window and series: performance restricted to the accounting sessions in it."""
    acc, dates = sim.accounts, sim.sched.sessions
    rows = []
    for label, (lo, hi) in windows.items():
        mask = (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi))
        if not mask.any():
            continue
        bh = acc.n_ret[mask, sim.column(BUY_HOLD)]
        bh_cum = float(np.prod(1 + bh) - 1)
        for j, name in enumerate(sim.names):
            n_ret = acc.n_ret[mask, j]
            nav = np.cumprod(1 + n_ret)
            cum = float(nav[-1] - 1)
            rows.append(
                {
                    "view": sim.view,
                    "window": label,
                    "series": name,
                    "first": dates[mask][0],
                    "last": dates[mask][-1],
                    "sessions": int(mask.sum()),
                    "cumulative_return": cum,
                    "volatility_ann": float(np.sqrt(perf.ANNUAL) * n_ret.std(ddof=1)),
                    "max_drawdown": perf.max_drawdown(nav),
                    "weight_mean": float(np.mean(acc.h[mask, j])),
                    "turnover": float(np.sum(acc.tau[mask, j])),
                    "cost": float(np.sum(acc.cost[mask, j])),
                    "minus_buy_hold": cum - bh_cum,
                    # ratio only where buy-and-hold moved by at least 5% (unstable near zero)
                    "capture_vs_buy_hold": cum / bh_cum if abs(bh_cum) >= CAPTURE_MIN else np.nan,
                }
            )
    return pd.DataFrame(rows)


def spike_table(sim: Simulation, view: View) -> pd.DataFrame:
    """Spike frequency, exposure changes and the turnover and cost that follow."""
    acc = sim.accounts
    ratio = np.sqrt(view.v).div(view.rv22, axis=0)
    rows = []
    for m in PRIMARY_MODELS:
        j = sim.column(m)
        w = sim.wstar[m].to_numpy()
        spikes = np.flatnonzero(ratio[m].to_numpy() >= SPIKE_RATIO)
        dw = np.diff(w, prepend=np.nan)
        # weight of origin t trades at the close of t+1 (lag 1): turnover rows t+1 ... t+5
        pos = {d: i for i, d in enumerate(sim.sched.sessions)}
        tau_after, cost_after = [], []
        for i in spikes:
            t = view.origins[i]
            cal = view.market.calendar
            k = cal.get_loc(t)
            rows_after = [
                pos[cal[k + q]] for q in range(1, 6) if k + q < len(cal) and cal[k + q] in pos
            ]
            tau_after.append(float(np.sum(acc.tau[rows_after, j])))
            cost_after.append(float(np.sum(acc.cost[rows_after, j])))
        rows.append(
            {
                "view": sim.view,
                "series": m,
                "origins": len(w),
                "spikes": len(spikes),
                "spike_share": len(spikes) / len(w),
                "max_vol_forecast": float(np.sqrt(view.v[m].max())),
                "max_ratio_to_rv22": float(ratio[m].max()),
                "min_target_weight": float(w.min()),
                **{f"target_below_{lim:.2f}": int(np.sum(w < lim)) for lim in LOW_WEIGHTS},
                "mean_dw_at_spike": float(np.nanmean(dw[spikes])) if len(spikes) else np.nan,
                "mean_abs_dw_all": float(np.nanmean(np.abs(dw))),
                "turnover_5_after_spike": float(np.mean(tau_after)) if tau_after else np.nan,
                "cost_5_after_spike": float(np.mean(cost_after)) if cost_after else np.nan,
                "turnover_5_any_origin": float(5 * np.mean(acc.tau[:, j])),
            }
        )
    return pd.DataFrame(rows)


def top_forecasts(view: View, sim: Simulation, n: int = 10) -> pd.DataFrame:
    rows = []
    for m in PRIMARY_MODELS:
        top = view.v[m].nlargest(n)
        for t, v in top.items():
            rows.append(
                {
                    "view": view.name,
                    "series": m,
                    "origin": t,
                    "vol_forecast": float(np.sqrt(v)),
                    "rv_22": float(view.rv22[t]),
                    "realised_vol": float(np.sqrt(view.rvar[t])),
                    "target_weight": float(sim.wstar.loc[t, m]),
                }
            )
    return pd.DataFrame(rows)


def single_asset_diagnostic(
    exp: Experiment,
    ticker: str,
    models: tuple[str, ...],
    window: tuple[str, str] | None,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hypothetical single-asset volatility targeting (diagnostic only, not a strategy)."""
    origins = common_spy(exp, ticker)
    feats_view = make_view(f"{exp.cfg.experiment}:{ticker}", exp, origins, ticker)
    v = forecasts(exp, ticker, origins, models)
    feats_view.v = v
    p = Params.frozen(cfg)
    sched = schedule(feats_view.market.calendar, origins, p.lag)
    r = feats_view.market.returns(sched.sessions)
    rf, b = feats_view.market.rates(sched.sessions, p)
    cols = [
        held_targets(sched, target_weights(v[m].to_numpy(), p.target_vol, p.cap)) for m in models
    ]
    cols.append(constant_targets(sched, 1.0))
    names = [*models, BUY_HOLD]
    acc = run_accounts(np.column_stack(cols), r, rf, b, p.cost)
    dates = sched.sessions
    mask = np.ones(len(dates), dtype=bool)
    if window is not None:
        mask = (dates >= pd.Timestamp(window[0])) & (dates <= pd.Timestamp(window[1]))
    path = pd.DataFrame({"date": dates[mask]})
    for j, name in enumerate(names):
        path[f"h_{name}"] = acc.h[mask, j]
        path[f"nav_{name}"] = np.cumprod(1 + acc.n_ret[mask, j])
    summary = []
    held = mask & ~sched.initial_cash  # weights over forecast-driven sessions only
    for j, name in enumerate(names):
        n_ret = acc.n_ret[mask, j]
        summary.append(
            {
                "asset": ticker,
                "experiment": exp.cfg.experiment,
                "series": name,
                "window": f"{dates[mask][0].date()} to {dates[mask][-1].date()}",
                "cumulative_return": float(np.prod(1 + n_ret) - 1),
                "volatility_ann": float(np.sqrt(perf.ANNUAL) * n_ret.std(ddof=1)),
                "max_drawdown": perf.max_drawdown(np.cumprod(1 + n_ret)),
                "weight_mean": float(np.mean(acc.h[held, j])),
                "weight_min": float(np.min(acc.h[held, j])),
                "turnover": float(np.sum(acc.tau[mask, j])),
                "cost": float(np.sum(acc.cost[mask, j])),
            }
        )
    return pd.DataFrame(summary), path


def garch_reuse(exp: Experiment) -> pd.DataFrame:
    """Reused-parameter forecasts of ``garch`` and ``garch_tol`` by asset (V6 origins)."""
    rows = []
    for m in ("garch", "garch_tol"):
        p = exp.runs[m].predictions.merge(exp.common[["ticker", "date"]], on=["ticker", "date"])
        for ticker, grp in p.groupby("ticker"):
            rows.append(
                {
                    "experiment": exp.cfg.experiment,
                    "model": m,
                    "ticker": ticker,
                    "origins": len(grp),
                    "reused": int(grp["params_reused"].sum()),
                    "max_param_age": int(grp["param_age"].max()),
                }
            )
    return pd.DataFrame(rows)


def qlike_by_model(view: View) -> pd.DataFrame:
    rows = []
    for m in PRIMARY_MODELS:
        loss = metrics.point_losses(view.rvar.to_numpy(), view.v[m].to_numpy())["qlike"]
        rows.append({"view": view.name, "series": m, "qlike": float(loss.mean())})
    return pd.DataFrame(rows)
