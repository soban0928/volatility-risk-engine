"""Milestone 6 backtest: accounting, timing, leakage, metrics and storage (offline).

Expected values come from independent hand computations (plain-float loops of
the frozen section 7.3 formulas, or numbers worked by hand), never from the
engine itself. No test uses profitability as an acceptance criterion.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from volengine.backtest import performance as perf
from volengine.backtest import run as R
from volengine.backtest.engine import BacktestError, run_accounts
from volengine.backtest.strategy import (
    PRIMARY_MODELS,
    constant_targets,
    held_targets,
    schedule,
    target_weights,
)
from volengine.cli import EXIT_CONFIG_ERROR, EXIT_FAILURE, main
from volengine.reporting import svg

# --------------------------------------------------------------------------- reference


def reference(targets, r, rf, b, c):
    """Plain-float loop of section 7.3 (independent of the engine)."""
    d_prev, out = 0.0, []
    h = targets[0]
    nav = 1.0 - c * abs(h - d_prev)
    for s in range(len(r)):
        g = h * r[s] + (1 - h) * rf[s] - max(h - 1, 0) * b[s]
        d = h * (1 + r[s]) / (1 + g)
        nxt = targets[s + 1] if s + 1 < len(r) else None
        tau = abs(nxt - d) if nxt is not None else 0.0
        n = (1 + g) * (1 - c * tau) - 1
        nav *= 1 + n
        out.append({"h": h, "g": g, "d": d, "tau": tau, "n": n, "nav": nav})
        h = nxt
    return out


# Worked example of docs/BACKTESTING.md section 10 (values from an independent script).
DAYS = [1, 3, 1, 1, 1, 1]
RET = [0.01, -0.02, 0.015, 0.005, -0.01, 0.02]
V = [0.015625, 0.0064, 0.0025, 0.04, 0.01]
DOC_N = [0.0000588778, -0.0159612771, 0.0186858738, 0.0073232323, -0.0049805625, 0.0200000000]
DOC_NAV = [1.0000588778, 0.9840966609, 1.0024853669, 1.0098268001, 1.0047972946, 1.0248932405]
DOC_TAU = [0.8, 0.4533195021, 0.2545545334, 0.9963913724, 0.5025472817, 0.0]
DOC_D = [0.0, 0.7966804979, 1.2454454666, 1.4963913724, 0.4974527183, 1.0]


def worked():
    rf = np.array([0.05 / 360 * d for d in DAYS])
    b = np.array([0.005 / 360 * d for d in DAYS])
    w = target_weights(np.array(V), 0.10, 1.5)
    targets = np.r_[0.0, w]  # h_1 = 0 (cash), h_s = w*_{s-2}
    return targets, np.array(RET), rf, b


def test_worked_example_every_cell():
    targets, r, rf, b = worked()
    assert np.allclose(targets, [0, 0.8, 1.25, 1.5, 0.5, 1.0], atol=1e-15)  # 2.0 capped at 1.5
    acc = run_accounts(targets, r, rf, b, 1e-4)
    ref = reference(list(targets), list(r), list(rf), list(b), 1e-4)
    for name, col in (
        ("h", acc.h),
        ("g", acc.g),
        ("d", acc.d),
        ("tau", acc.tau),
        ("n", acc.n_ret),
        ("nav", acc.nav),
    ):
        assert np.allclose(col[:, 0], [row[name] for row in ref], rtol=0, atol=1e-12), name
    assert np.allclose(acc.n_ret[:, 0], DOC_N, atol=1e-10)
    assert np.allclose(acc.nav[:, 0], DOC_NAV, atol=1e-10)
    assert np.allclose(acc.tau[:, 0], DOC_TAU, atol=1e-10)
    assert np.allclose(acc.d[:, 0], DOC_D, atol=1e-10)
    assert acc.gross_nav[-1, 0] == pytest.approx(1.0252014641248113, abs=1e-12)
    # Leverage session by hand: 1.5·0.005 - 0.5·rf - 0.5·b.
    assert acc.g[3, 0] == pytest.approx(0.0075 - 0.5 * 0.05 / 360 - 0.5 * 0.005 / 360, abs=1e-15)


def test_nav_identities_and_cost_charged_once():
    targets, r, rf, b = worked()
    acc = run_accounts(np.column_stack([targets, targets]), r, rf, b, np.array([1e-4, 0.0]))
    n, g, tau = acc.n_ret[:, 0], acc.g[:, 0], acc.tau[:, 0]
    assert np.allclose(n, (1 + g) * (1 - 1e-4 * tau) - 1, atol=1e-15)
    assert np.allclose(acc.nav[:, 0], acc.nav0[0] * np.cumprod(1 + n), atol=1e-14)
    assert np.allclose(acc.gross_nav[:, 0], np.cumprod(1 + g), atol=1e-14)
    assert np.allclose(acc.cost[:, 0], 1e-4 * tau * (1 + g), atol=1e-18)
    # Same gross path with and without costs: costs enter N only, never g.
    assert np.array_equal(acc.g[:, 0], acc.g[:, 1])
    assert np.allclose(acc.nav[:, 0] / acc.nav[:, 1], np.cumprod(1 - 1e-4 * tau), atol=1e-14)


def test_simple_not_log_returns():
    r = np.array([0.05, -0.04, 0.03])
    acc = run_accounts(np.array([1.0, 1.0, 1.0]), r, 0.0, 0.0, 0.0)
    assert np.allclose(acc.n_ret[:, 0], r, atol=1e-15)  # h = 1 reproduces simple returns
    assert acc.nav[-1, 0] == pytest.approx(np.prod(1 + r), abs=1e-15)
    half = run_accounts(np.array([0.5, 0.5, 0.5]), r, 0.0, 0.0, 0.0)
    assert half.g[0, 0] == pytest.approx(0.025, abs=1e-15)
    assert half.g[0, 0] != pytest.approx(0.5 * math.log(1.05))  # a weighted log return is not it


def test_drifted_weight_and_turnover_against_drift():
    acc = run_accounts(np.array([0.6, 0.6]), np.array([0.10, 0.0]), 0.0, 0.0, 0.0)
    d = 0.6 * 1.1 / (1 + 0.06)
    assert acc.d[0, 0] == pytest.approx(d, abs=1e-15)
    assert acc.tau[0, 0] == pytest.approx(abs(0.6 - d), abs=1e-15)  # not |0.6 - 0.6| = 0


def test_zero_turnover_cases():
    r = np.array([0.01, -0.02, 0.03, 0.0])
    bh = run_accounts(np.array([0.0, 1.0, 1.0, 1.0]), r, 0.0001, 0.00001, 1e-4)
    assert bh.tau[0, 0] == 1.0 and np.all(bh.tau[1:, 0] == 0)  # one purchase, then none
    assert np.allclose(bh.d[1:, 0], 1.0, atol=1e-15)
    cash = run_accounts(np.zeros(4), r, 0.0001, 0.00001, 1e-4)
    assert np.all(cash.tau == 0) and np.allclose(cash.g[:, 0], 0.0001, atol=1e-18)


def test_cash_and_financing_without_costs():
    r, rf, b = np.array([0.02]), np.array([0.0003]), np.array([0.00002])
    low = run_accounts(np.array([0.4]), r, rf, b, 0.0)
    assert low.g[0, 0] == pytest.approx(0.4 * 0.02 + 0.6 * 0.0003, abs=1e-16)  # spread unused
    assert low.spread[0, 0] == 0 and low.cash_interest[0, 0] == pytest.approx(0.6 * 0.0003)
    high = run_accounts(np.array([1.3]), r, rf, b, 0.0)
    assert high.g[0, 0] == pytest.approx(1.3 * 0.02 - 0.3 * 0.0003 - 0.3 * 0.00002, abs=1e-16)
    assert high.borrow_interest[0, 0] == pytest.approx(0.3 * 0.0003)
    assert high.spread[0, 0] == pytest.approx(0.3 * 0.00002)
    one = run_accounts(np.array([1.0]), r, rf, b, 0.0)
    assert one.g[0, 0] == pytest.approx(0.02, abs=1e-16)  # no cash, no borrowing


def test_nonpositive_nav_marks_ruin():
    r = np.array([0.01, -0.80, 0.05, 0.02])
    acc = run_accounts(np.column_stack([np.full(4, 1.5), np.full(4, 0.5)]), r, 0.0, 0.0, 0.0)
    assert acc.ruined.tolist() == [True, False] and acc.ruin_index[0] == 1
    assert np.all(acc.nav[1:, 0] == 0) and np.isnan(acc.n_ret[2:, 0]).all()
    assert np.isfinite(acc.n_ret[:, 1]).all()


def test_invalid_inputs_raise():
    with pytest.raises(BacktestError):
        target_weights(np.array([0.04, 0.0]), 0.1, 1.5)
    with pytest.raises(BacktestError):
        target_weights(np.array([np.nan]), 0.1, 1.5)
    with pytest.raises(BacktestError):
        run_accounts(np.array([0.5, 0.5]), np.array([0.01, np.nan]), 0.0, 0.0, 0.0)
    with pytest.raises(BacktestError):
        run_accounts(np.array([-0.5]), np.array([0.01]), 0.0, 0.0, 0.0)


def test_leverage_cap():
    w = target_weights(np.array([1e-6, 0.04, 100.0]), 0.10, 1.5)
    assert w.max() == 1.5 and w[1] == pytest.approx(0.5) and np.all(w <= 1.5)


# --------------------------------------------------------------------------- timing


def calendar(n=40, holiday=None):
    cal = pd.bdate_range("2024-01-01", periods=n)  # Mondays follow 2-day weekends
    if holiday is not None:
        cal = cal.delete(holiday)
    return cal


def test_signal_from_origin_t_is_held_only_in_session_t_plus_2():
    cal = calendar()
    origins = cal[5:20]
    w = np.linspace(0.1, 1.5, len(origins))
    sched = schedule(cal, origins, lag=1)
    h = held_targets(sched, w)
    assert sched.sessions[0] == cal[6] and sched.sessions[-1] == cal[21]
    assert h[0] == 0.0  # session t0 + 1 is held in cash (no executable weight yet)
    for i, t in enumerate(origins):
        k = cal.get_loc(t)
        held_in = [s for s, v in zip(sched.sessions, h, strict=True) if v == w[i]]
        assert held_in == [cal[k + 2]]  # never R_{t+1}; only R_{t+2}
    lag0 = schedule(cal, origins, lag=0)
    h0 = held_targets(lag0, w)
    assert lag0.sessions[-1] == cal[20] and h0[0] == w[0]


def test_forecast_scored_on_t1_to_t5_but_traded_on_t2():
    """The 7.2 offset: V_t covers sessions t+1...t+5; its weight earns only t+2."""
    cal = calendar()
    t = cal[10]
    window = cal[11:16]
    sched = schedule(cal, cal[10:11], lag=1)
    h = held_targets(sched, np.array([0.7]))
    assert list(sched.sessions) == [cal[11], cal[12]]
    assert h.tolist() == [0.0, 0.7]
    assert sched.sessions[1] == window[1] and t < window[0]


def test_missing_origin_keeps_drifted_weight_and_never_compresses_calendar():
    cal = calendar()
    origins = cal[5:20].delete(4)  # gap at cal[9]
    sched = schedule(cal, origins, lag=1)
    assert len(sched.sessions) == 21 - 6 + 1  # every session t0+1 ... tL+2, none dropped
    targets = held_targets(sched, np.full(len(origins), 0.8))
    gap = list(sched.sessions).index(cal[11])
    assert np.isnan(targets[gap]) and not sched.initial_cash[gap]
    r = np.full(len(targets), 0.01)
    acc = run_accounts(targets, r, 0.0, 0.0, 1e-4)
    assert acc.no_signal[gap, 0] and acc.h[gap, 0] == pytest.approx(acc.d[gap - 1, 0])
    assert acc.tau[gap - 1, 0] == 0.0  # no trade at that close


def test_future_data_perturbation_and_truncation():
    rng = np.random.default_rng(1)
    n = 60
    targets = rng.uniform(0.2, 1.4, n)
    r = rng.normal(0, 0.01, n)
    rf = np.full(n, 0.0001)
    base = run_accounts(targets, r, rf, 0.00001, 1e-4)
    k = 30
    t2, r2 = targets.copy(), r.copy()
    t2[k + 2 :] = rng.uniform(0.2, 1.4, n - k - 2)  # targets decided after close k+1
    r2[k + 1 :] = rng.normal(0, 0.05, n - k - 1)  # returns after session k
    pert = run_accounts(t2, r2, rf, 0.00001, 1e-4)
    for f in ("h", "g", "d", "tau", "n_ret", "nav"):
        assert np.array_equal(getattr(base, f)[: k + 1], getattr(pert, f)[: k + 1]), f
    trunc = run_accounts(targets[:k], r[:k], rf[:k], 0.00001, 1e-4)
    for f in ("h", "g", "d"):
        assert np.array_equal(getattr(base, f)[:k], getattr(trunc, f)), f
    assert np.array_equal(base.tau[: k - 1], trunc.tau[: k - 1]) and trunc.tau[-1, 0] == 0.0


def test_weight_unchanged_by_data_after_s_minus_2():
    """Perturbation on forecasts: h_s depends on V only through origins <= s-2."""
    cal = calendar()
    origins = cal[5:30]
    v = np.linspace(0.01, 0.05, len(origins))
    sched = schedule(cal, origins, lag=1)
    h = held_targets(sched, target_weights(v, 0.1, 1.5))
    s = cal[20]
    v2 = v.copy()
    v2[origins > cal[18]] *= 7.0
    h2 = held_targets(sched, target_weights(v2, 0.1, 1.5))
    upto = sched.sessions <= s
    assert np.array_equal(h[upto], h2[upto]) and not np.array_equal(h, h2)


# --------------------------------------------------------------------------- cash rate


def market(cal, rates):
    rates = pd.Series(rates, index=cal)
    days = pd.Series(cal, index=cal).diff().dt.days
    rf = rates.shift(1) / 100 / 360 * days
    r = pd.Series(np.random.default_rng(0).normal(0.0003, 0.01, len(cal)), index=cal)
    return R.Market(cal, r, rates, rf)


def params(**kw):
    base = {
        "target_vol": 0.10,
        "cap": 1.5,
        "cost": 1e-4,
        "lag": 1,
        "spread_bps": 50.0,
        "day_count": 360,
    }
    return R.Params(**{**base, **kw})


def test_weekend_and_holiday_accrual_and_publication_lag():
    cal = calendar(20, holiday=7)  # removes a Wednesday: Tuesday to Thursday spans 2 days
    rates = np.linspace(1.0, 2.9, len(cal))
    m = market(cal, rates)
    sessions = cal[2:]
    rf, b = m.rates(sessions, params())
    days = np.array([(cal[i] - cal[i - 1]).days for i in range(2, len(cal))])
    assert set(days) == {1, 2, 3}
    assert np.allclose(rf, rates[1:-1] / 100 / 360 * days, atol=1e-18)
    assert np.allclose(b, 0.005 / 360 * days, atol=1e-18)
    lag, _ = m.rates(sessions, params(rf_extra_lag=1))
    assert np.allclose(lag, rates[:-2] / 100 / 360 * days, atol=1e-18)  # DTB3_{s-2}


# --------------------------------------------------------------------------- views


def synthetic_view(n=320, seed=3):
    cal = calendar(n)
    m = market(cal, np.linspace(0.5, 5.0, n))
    rng = np.random.default_rng(seed)
    origins = cal[30 : n - 8]
    v = pd.DataFrame(
        {mdl: np.exp(rng.normal(np.log(0.03), 0.4, len(origins))) for mdl in PRIMARY_MODELS},
        index=origins,
    )
    v.loc[origins[100], "xgb_full"] = 9.0  # one spike
    rvar = pd.Series(np.exp(rng.normal(np.log(0.03), 0.5, len(origins))), index=origins)
    rv22 = pd.Series(np.sqrt(0.03) * np.ones(len(origins)), index=origins)
    return R.View("T", "T", m, origins, v, rvar, rv22)


def test_common_period_and_benchmarks():
    view = synthetic_view()
    sim = R.simulate(view, params())
    acc = sim.accounts
    assert sim.names[:6] == [*PRIMARY_MODELS, R.BUY_HOLD]
    assert np.all(acc.nav0 == 1.0) and np.all(acc.h[0] == 0.0)  # same start, all cash
    assert np.isfinite(acc.n_ret).all()  # identical sessions for every series
    bh = sim.column(R.BUY_HOLD)
    assert acc.tau[0, bh] == 1.0 and np.all(acc.tau[1:, bh] == 0.0)
    for m in PRIMARY_MODELS:
        c = sim.column(f"const_{m}")
        wbar = acc.h[1:, sim.column(m)].mean()
        assert np.allclose(acc.h[1:, c], wbar, atol=1e-12)
    assert acc.h[1:, : len(PRIMARY_MODELS)].max() <= 1.5


def test_stats_sensitivity_windows_spikes(cfg_a):
    view = synthetic_view()
    sim = R.simulate(view, R.Params.frozen(cfg_a))
    st = R.stats_table(sim, view)
    assert set(st["series"]) == set(sim.names)
    sens = R.sensitivity(view, cfg_a)
    assert len(sens) == 2 * (5 * 4 * 3 * 4 + 4)
    frozen = sens[sens["frozen"]].set_index("series")
    prim = st.set_index("series")
    for m in PRIMARY_MODELS:
        assert frozen.loc[m, "sharpe"] == pytest.approx(prim.loc[m, "sharpe"], abs=1e-12)
    windows = {"w": (str(view.origins[50].date()), str(view.origins[120].date()))}
    wt = R.window_table(sim, windows)
    assert set(wt["series"]) == set(sim.names)
    bh = wt.set_index("series").loc[R.BUY_HOLD]
    assert (abs(bh["cumulative_return"]) < R.CAPTURE_MIN) == np.isnan(bh["capture_vs_buy_hold"])
    sp = R.spike_table(sim, view).set_index("series")
    assert sp.loc["xgb_full", "spikes"] >= 1 and sp.loc["xgb_full", "target_below_0.10"] >= 1
    boot = R.bootstrap_table(sim, cfg_a)
    assert boot.loc[boot["series"] == R.BUY_HOLD, "diff_lo"].isna().all()


def test_simulation_is_deterministic(cfg_a):
    view = synthetic_view()
    a = R.simulate(view, R.Params.frozen(cfg_a))
    b = R.simulate(view, R.Params.frozen(cfg_a))
    assert np.array_equal(a.accounts.nav, b.accounts.nav)
    assert R.bootstrap_table(a, cfg_a).equals(R.bootstrap_table(b, cfg_a))


# --------------------------------------------------------------------------- statistics


def test_statistics_by_hand():
    n = np.array([0.01, -0.02, 0.03, 0.0])
    rf = np.zeros(4)
    st = perf.return_stats(n, rf)
    nav = np.cumprod(1 + n)
    assert st["cumulative_return"] == pytest.approx(nav[-1] - 1, abs=1e-15)
    assert st["cagr"] == pytest.approx(nav[-1] ** (252 / 4) - 1, rel=1e-12)
    assert st["arithmetic_mean_ann"] == pytest.approx(252 * 0.005, abs=1e-15)
    sd = math.sqrt(sum((x - 0.005) ** 2 for x in n) / 3)
    assert st["volatility_ann"] == pytest.approx(math.sqrt(252) * sd, rel=1e-12)
    assert st["sharpe"] == pytest.approx(math.sqrt(252) * 0.005 / sd, rel=1e-12)
    down = math.sqrt(0.02**2 / 4)
    assert st["sortino"] == pytest.approx(252 * 0.005 / (math.sqrt(252) * down), rel=1e-12)
    # 1.01 → 0.9898 → 1.019494 → 1.019494: peak 1.01, trough 0.9898
    assert st["max_drawdown"] == pytest.approx(1 - 0.9898 / 1.01, abs=1e-12)
    z = n - n.mean()
    m2 = np.mean(z**2)
    assert st["skewness"] == pytest.approx(np.mean(z**3) / m2**1.5, rel=1e-12)
    assert st["excess_kurtosis"] == pytest.approx(np.mean(z**4) / m2**2 - 3, rel=1e-12)
    assert st["worst_session"] == -0.02


def test_drawdown_counts_the_starting_nav():
    assert perf.max_drawdown(np.array([0.9, 1.2, 0.9])) == pytest.approx(0.25)
    assert perf.max_drawdown(np.array([0.8, 0.9])) == pytest.approx(0.2)  # from the start of 1
    assert perf.max_drawdown(np.array([1.0, 1.1, 1.2])) == 0.0


def test_stationary_bootstrap_properties():
    rng = np.random.default_rng(0)
    idx = perf.stationary_indices(500, 200, 21, rng)
    assert idx.min() >= 0 and idx.max() < 500
    starts = (np.diff(idx, axis=1) != 1) & (np.diff(idx, axis=1) != -499)
    mean_block = idx.shape[1] / (1 + starts.sum(axis=1).mean())
    assert 15 < mean_block < 30
    x = np.random.default_rng(1).normal(0.0005, 0.01, (300, 2))
    x[:, 1] = x[:, 0]
    a = perf.bootstrap_sharpe(x, ["s", "b"], "b", 500, 21, 7)
    b = perf.bootstrap_sharpe(x, ["s", "b"], "b", 500, 21, 7)
    assert a.equals(b)  # reproducible from the seed
    assert a.loc[0, "diff_lo"] == 0.0 and a.loc[0, "diff_hi"] == 0.0  # paired resampling


def test_primary_set_is_the_frozen_one():
    assert PRIMARY_MODELS == ("rw", "ewma", "har", "garch", "xgb_full")
    sched = schedule(calendar(), calendar()[3:8], lag=1)
    assert constant_targets(sched, 0.7).tolist() == [0.0, 0.7, 0.7, 0.7, 0.7, 0.7]


# --------------------------------------------------------------------------- output


def test_svg_is_valid_and_deterministic():
    s = pd.Series([1.0, 1.1, 0.9], index=pd.bdate_range("2020-01-01", periods=3))
    a = svg.line_chart("t", {"x": s, "y": s * 2}, log_y=True, hlines=(1.0,))
    assert a == svg.line_chart("t", {"x": s, "y": s * 2}, log_y=True, hlines=(1.0,))
    ET.fromstring(a)


def test_write_backtest_is_write_once(cfg_a, cfg_b, tmp_path):
    from volengine.reporting import backtest

    res = backtest.BacktestResults(
        (cfg_a, cfg_b),
        {"stats": pd.DataFrame({"x": [1.0, 2.0]})},
        {"a.svg": "<svg/>"},
        {"predictions": {"A/rw": {"content_sha256": {"p": "1"}}}, "includes_holdout": False},
    )
    directory, written = backtest.write_backtest(res, tmp_path, "# report\n")
    assert written and (directory / "manifest.json").is_file()
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    again, written = backtest.write_backtest(res, tmp_path, "# report\n")
    assert again == directory and not written
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == files
    with pytest.raises(FileExistsError):
        backtest.write_backtest(res, tmp_path, "# different\n")


def test_cli_backtest_needs_two_configs_and_stored_predictions(tmp_configs):
    assert main(["backtest", "--config", str(tmp_configs["A"])]) == EXIT_CONFIG_ERROR
    args = ["backtest", "--config", str(tmp_configs["A"]), "--config", str(tmp_configs["B"])]
    assert main(args) == EXIT_FAILURE  # no snapshot pinned, nothing loaded


# --------------------------------------------------------------------------- end to end

ROLES = {
    **dict.fromkeys(PRIMARY_MODELS, "primary"),
    **dict.fromkeys(
        ("xgb_close", "xgb_ohlc", "har_pooled", "xgb_close_asset", "xgb_full_asset"), "secondary"
    ),
    "garch_tol": "robustness",
}
GARCH_EXTRAS = ("var_1d", "param_date", "params_reused", "param_age", "est_rows")


def _fake_predictions(cfg, first, exact_ewma=False, holdout=False):
    """Store synthetic forecasts for the ten frozen models and garch_tol (no fitting).

    With ``exact_ewma`` the ewma forecasts follow the frozen recursion (as stored
    by the real pipeline), which the VaR verification checks.
    """
    from volengine.features.build import feature_set_id, load_feature_set, read_feature_manifest
    from volengine.validation.walkforward import ModelRun, write_model_run

    fs = load_feature_set(cfg, include_holdout=holdout)
    manifest = read_feature_manifest(cfg, feature_set_id(cfg, includes_holdout=holdout))
    rows = fs.features[["ticker", "date", "rv_22", "cumret_1"]].dropna(subset=["rv_22"])
    if exact_ewma:
        from volengine.models.baselines import ewma_state

        m = cfg.models
        state = pd.Series(np.nan, index=rows.index)
        for _, grp in fs.features.groupby("ticker", sort=False):
            grp = grp.sort_values("date")
            st = ewma_state(
                grp["cumret_1"].to_numpy(), m.ewma_lambda, m.ewma_init_rows, m.ewma_burn_in
            )
            state.loc[grp.index.intersection(rows.index)] = pd.Series(st, grp.index)
        rows = rows.assign(ewma_s=state).dropna(subset=["ewma_s"])
    for i, model in enumerate(ROLES):
        keep = rows[rows["date"] >= first].reset_index(drop=True)
        wiggle = 1.0 + 0.1 * np.sin(np.arange(len(keep)) / (7.0 + i))
        p = pd.DataFrame(
            {
                "experiment": cfg.experiment,
                "model": model,
                "role": ROLES[model],
                "ticker": keep["ticker"],
                "date": keep["date"],
                "refit_date": keep["date"],
                "V": keep["rv_22"].to_numpy() ** 2 * wiggle,
                "floored": False,
                "train_rows": 1000,
                "train_last_target_end": keep["date"],
                "feature_set_id": manifest["feature_set_id"],
                "config_hash": cfg.config_hash(),
            }
        )
        if exact_ewma and model == "ewma":
            p["V"] = cfg.target.annualisation * keep["ewma_s"].to_numpy()
        if model in ("garch", "garch_tol"):
            reused = keep["ticker"].isin(["XLE", "XLF"]) & (np.arange(len(keep)) % 3 == 0)
            if model == "garch_tol":
                reused |= keep["ticker"].isin(["XLE", "XLF"]) & (np.arange(len(keep)) % 3 == 1)
                p["V"] = np.where(reused, p["V"] * 1.05, p["V"])
            p["var_1d"] = p["V"] / 252
            p["param_date"] = keep["date"]
            p["params_reused"] = reused.to_numpy()
            p["param_age"] = np.where(reused, 40, 5)
            p["est_rows"] = 1000
        before = rows[rows["date"] < first]
        no_fc = pd.DataFrame(
            {
                "ticker": before["ticker"],
                "date": before["date"],
                "refit_date": pd.NaT,
                "reason": "before_first_refit",
            }
        )
        run = ModelRun(model, ROLES[model], p, no_fc, pd.DataFrame({"unit": ["*"]}), 0.0)
        write_model_run(cfg, manifest, run, holdout=holdout)


def test_backtest_end_to_end_on_stored_predictions(tmp_configs, cfg_a, cfg_b, capsys):
    from pathlib import Path

    from tests.conftest import make_raw_set, pin_snapshot
    from volengine.cli import EXIT_OK
    from volengine.data.store import create_snapshot, snapshots_root
    from volengine.features.build import load_feature_set

    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    pinned = {k: pin_snapshot(tmp_configs[k], snapshot) for k in ("A", "B")}
    for k in ("A", "B"):
        assert main(["features", "build", "--config", str(tmp_configs[k])]) == EXIT_OK
    first = np.sort(load_feature_set(pinned["A"]).features["date"].unique())[300]
    for k in ("A", "B"):
        _fake_predictions(pinned[k], first)
    capsys.readouterr()
    args = ["backtest", "--config", str(tmp_configs["A"]), "--config", str(tmp_configs["B"])]
    assert main(args) == EXIT_OK
    directory = Path(capsys.readouterr().out.strip())
    report = (directory / "report.md").read_text()
    for heading in ("## 2. Primary strategy", "## 5. Sharpe ratio intervals", "## 9. XGBoost"):
        assert heading in report
    stats = pd.read_parquet(directory / "stats.parquet")
    assert set(stats["view"]) == {"A", "B_on_A", "B"}
    traded = set(stats["series"])
    assert not traded & {"xgb_close", "xgb_ohlc", "har_pooled", "garch_tol", "xgb_full_enc"}
    origins = pd.read_parquet(directory / "origins.parquet").set_index("view")
    assert origins.loc["A", "first_origin"] == origins.loc["B_on_A", "first_origin"]
    assert origins.loc["A", "accounting_sessions"] == origins.loc["B_on_A", "accounting_sessions"]
    sessions = pd.read_parquet(directory / "sessions.parquet")
    per = sessions.groupby(["view", "series"])["date"].agg(["min", "max", "count"])
    assert per.groupby("view").nunique().max().max() == 1  # same sessions for every series
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert main(args) == EXIT_OK  # identical rerun: nothing written
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == files
    import json

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["includes_holdout"] is False and "A/xgb_full" in manifest["predictions"]
