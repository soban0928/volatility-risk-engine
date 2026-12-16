"""Milestone 7: one-day VaR, filtered historical simulation and coverage tests.

Expected values are computed independently (by hand in ``docs/VAR.md`` section
10, or with plain-Python formulas here), never by calling the code under test.
No test requires any model to pass a coverage test or beat another model.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from volengine.backtest import run as BR
from volengine.backtest.strategy import PRIMARY_MODELS
from volengine.cli import EXIT_CONFIG_ERROR, EXIT_FAILURE, main
from volengine.models.baselines import Ewma, ewma_state
from volengine.models.garch import GarchParams, five_day_variance
from volengine.risk import run as VR
from volengine.risk import var as V

# --------------------------------------------------------------------------- variance


def test_annualised_to_daily_variance():
    assert V.daily_variance_from_annual(np.array([0.036288]))[0] == pytest.approx(0.000144, 1e-15)
    assert VR.sigma2_for("har", np.array([0.0252]), None, 252)[0] == pytest.approx(1e-4, 1e-15)


def test_garch_one_step_units():
    # var_1d is passed through unchanged; with alpha = beta = 0 the variance is
    # flat at omega, so the five-day annualised V equals 252 * var_1d exactly.
    h_pct2 = 1.44  # %^2, returns scaled by 100
    var_1d = h_pct2 / 100.0**2
    assert var_1d == pytest.approx(0.000144, rel=1e-15)
    p = GarchParams(omega=h_pct2, alpha=0.0, beta=0.0)
    v = five_day_variance(h_pct2, p, 100.0, 252)
    assert v == pytest.approx(252 * var_1d, rel=1e-14)
    assert VR.sigma2_for("garch", np.array([v]), np.array([var_1d]), 252)[0] == var_1d
    with pytest.raises(V.VarError):
        VR.sigma2_for("garch", np.array([v]), None, 252)


def test_ewma_flat_horizon_conversion_by_hand():
    r = np.array([0.01, -0.02, 0.015, 0.0, -0.01])
    s = ewma_state(r, 0.94, 3, 3)
    s2 = (0.01**2 + 0.02**2 + 0.015**2) / 3  # initialisation at the third return
    s3 = 0.94 * s2 + 0.06 * 0.0
    s4 = 0.94 * s3 + 0.06 * 0.01**2
    np.testing.assert_allclose(s[2:], [s2, s3, s4], rtol=0, atol=1e-18)
    model = Ewma(0.94, 3, 3, 252)
    model._state = pd.Series(s)
    v = model.predict(pd.DataFrame(index=pd.RangeIndex(5)))["V"].to_numpy()
    np.testing.assert_allclose(V.daily_variance_from_annual(v)[2:], [s2, s3, s4], atol=1e-18)


# --------------------------------------------------------------------------- quantile, VaR


def test_quantile_interpolation_by_hand():
    z = np.array([2.0, -2.5, 0.2, -1.2, 0.9, -0.1, 1.3, -0.6, 0.5, -1.9])
    assert V.empirical_quantile(z) == pytest.approx(-2.23, abs=1e-12)  # VAR.md 10(c)
    assert V.empirical_quantile(np.array([0.7])) == 0.7
    s = np.arange(21, dtype=float)  # h = 20 * 0.05 = 1 exactly
    assert V.empirical_quantile(s) == 1.0
    rng = np.random.default_rng(0)
    x = rng.standard_normal(250)
    o = np.sort(x)
    assert V.empirical_quantile(x) == pytest.approx(o[12] + 0.45 * (o[13] - o[12]), abs=1e-15)
    assert o[0] <= V.empirical_quantile(x) <= o[-1]
    assert V.empirical_quantile(np.array([-1.0, 1.0]), 0.0) == -1.0
    assert V.empirical_quantile(np.array([-1.0, 1.0]), 1.0) == 1.0


def test_var_sign_breach_equality_and_pinball():
    var = V.var_from_quantile(np.array([0.012**2]), np.array([-2.23]))[0]
    assert var == pytest.approx(0.02676, abs=1e-15) and var > 0
    r = np.array([-0.03, -var, -0.02])
    b = V.breaches(r, np.full(3, var))
    assert b.tolist() == [True, False, False]  # equality is not a breach
    loss = V.pinball_loss(r, np.full(3, var))
    np.testing.assert_allclose(loss, [0.95 * (var - 0.03) * -1, 0.0, 0.05 * (0.02676 - 0.02)])
    assert loss[0] == pytest.approx(0.003078, abs=1e-12)
    assert (loss >= 0).all()
    normal_var = -V.NORMAL_Q * 0.012
    assert normal_var == pytest.approx(0.0197382435, abs=1e-10)
    with pytest.raises(V.VarError):
        V.breaches(np.array([np.nan]), np.array([0.01]))


def test_residual_construction_and_timing():
    # origin u at calendar position pos[u]; its residual is observed at pos[u] + 1
    pos = np.array([0, 1, 2, 3, 4])
    r_next = np.array([-0.023, 0.01, np.nan, 0.004, -0.002])
    s2 = np.full(5, 1e-4)
    z = V.residuals(r_next, s2)
    assert z[0] == pytest.approx(-2.3, abs=1e-12) and np.isnan(z[2])
    path = V.fhs_quantiles(z, pos + 1, pos, min_history=1)
    # at origin 0 nothing has been observed; at origin 1 only z0; origin 3: z0, z1 (z2 missing)
    assert path.n.tolist() == [0, 1, 2, 2, 3]
    assert np.isnan(path.q[0]) and path.q[1] == pytest.approx(-2.3)
    # the residual of the current origin (observed only at t+1) never enters q_t
    z2 = z.copy()
    z2[3] = -50.0
    p2 = V.fhs_quantiles(z2, pos + 1, pos, min_history=1)
    np.testing.assert_array_equal(p2.q[:4], path.q[:4])
    with pytest.raises(V.VarError):
        V.residuals(r_next, np.array([1e-4, 0.0, 1e-4, 1e-4, 1e-4]))


def test_minimum_residual_history():
    n = 300
    pos = np.arange(n)
    z = np.random.default_rng(1).standard_normal(n)
    path = V.fhs_quantiles(z, pos + 1, pos, min_history=250)
    first = int(np.flatnonzero(np.isfinite(path.q))[0])
    assert first == 250 and path.n[first] == 250 and path.n[first - 1] == 249
    assert path.q[first] == pytest.approx(np.quantile(z[:250], 0.05))


def test_historical_simulation_baseline():
    r = np.linspace(-0.05, 0.05, 300)
    out = V.historical_var(r, np.array([10, 249, 299]), 250)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(-np.quantile(r[:250], 0.05))
    r2 = r.copy()
    r2[100] = np.nan
    assert np.isnan(V.historical_var(r2, np.array([299]), 250)[0])


# --------------------------------------------------------------------------- coverage tests


def kupiec_reference(t, n, p=0.05):
    def xl(a, b):
        return 0.0 if a == 0 else a * math.log(b)

    return -2 * (xl(t - n, 1 - p) + xl(n, p) - xl(t - n, 1 - n / t) - xl(n, n / t))


def test_kupiec_acceptance_values():
    assert V.kupiec(1000, 50)["lr_pof"] == pytest.approx(0.0, abs=1e-12)
    assert round(V.kupiec(250, 0)["lr_pof"], 2) == 25.65
    assert V.kupiec(250, 0)["lr_pof"] == pytest.approx(-2 * 250 * math.log(0.95), rel=1e-14)
    full = V.kupiec(250, 250)
    assert math.isfinite(full["lr_pof"])
    assert full["lr_pof"] == pytest.approx(-2 * 250 * math.log(0.05), rel=1e-14)
    zero = V.kupiec(0, 0)
    assert math.isnan(zero["lr_pof"]) and zero["status_pof"] == "no_observations"
    for t, n in ((10, 4), (20, 3), (933, 61)):
        assert V.kupiec(t, n)["lr_pof"] == pytest.approx(kupiec_reference(t, n), rel=1e-12)
    assert V.kupiec(10, 4)["lr_pof"] == pytest.approx(11.121144380897404, rel=1e-12)
    assert V.kupiec(20, 3)["p_pof"] == pytest.approx(0.09367825085191418, rel=1e-9)
    with pytest.raises(V.VarError):
        V.kupiec(5, 6)


def test_christoffersen_counts_and_value_by_hand():
    i = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1], bool)
    c = V.transition_counts(i, np.arange(10))
    assert c == {"n00": 4, "n01": 2, "n10": 1, "n11": 2}
    ind = V.christoffersen(**c)
    p01, p11, pi = 1 / 3, 2 / 3, 4 / 9
    lr_r = 5 * math.log(1 - pi) + 4 * math.log(pi)
    lr_u = 4 * math.log(1 - p01) + 2 * math.log(p01) + 1 * math.log(1 - p11) + 2 * math.log(p11)
    assert ind["lr_ind"] == pytest.approx(-2 * (lr_r - lr_u), rel=1e-12)
    assert ind["lr_ind"] == pytest.approx(0.9080533494451899, rel=1e-12)
    cc = V.conditional_coverage(V.kupiec(10, 4), ind)
    assert cc["lr_cc"] == pytest.approx(12.029197730342593, rel=1e-12)
    assert cc["p_cc"] == pytest.approx(0.0024428280714606874, rel=1e-9)


def test_transitions_skip_missing_sessions():
    i = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1], bool)
    pos = np.array([0, 1, 2, 3, 4, 6, 7, 8, 9, 10])  # session 5 missing: (I5, I6) not adjacent
    c = V.transition_counts(i, pos)
    assert c == {"n00": 4, "n01": 2, "n10": 0, "n11": 2}
    ind = V.christoffersen(**c)  # pi11 = 1: degenerate but defined with 0 ln 0 = 0
    pi01, pi = 1 / 3, 4 / 8
    lr_r = 4 * math.log(1 - pi) + 4 * math.log(pi)
    lr_u = 4 * math.log(1 - pi01) + 2 * math.log(pi01) + 0.0 + 2 * math.log(1.0)
    assert ind["status_ind"] == "ok"
    assert ind["lr_ind"] == pytest.approx(-2 * (lr_r - lr_u), rel=1e-12)
    assert V.longest_run(i, pos) == 3
    assert V.longest_run(np.array([1, 1], bool), np.array([0, 2])) == 1


def test_degenerate_sequences_and_statuses():
    none = V.coverage(np.full(20, 0.01), np.full(20, 0.02), np.arange(20))
    assert none["breaches"] == 0 and none["status_ind"] == "no_breaches"
    assert math.isnan(none["lr_cc"]) and none["status_cc"] == "no_breaches"
    assert none["lr_pof"] == pytest.approx(-2 * 20 * math.log(0.95))
    every = V.coverage(np.full(20, -0.05), np.full(20, 0.02), np.arange(20))
    assert every["breaches"] == 20 and math.isfinite(every["lr_pof"])
    assert every["status_ind"] == "no_session_after_non_breach"
    assert V.christoffersen(0, 0, 0, 0)["status_ind"] == "insufficient_transitions"
    assert V.christoffersen(5, 1, 0, 0)["status_ind"] == "no_session_after_breach"
    single = V.coverage(np.array([0.01]), np.array([0.02]), np.array([0]))
    assert single["status_ind"] == "insufficient_transitions" and single["T"] == 1
    # pi01 = 0 and pi11 = 1 are degenerate likelihoods, finite through xlogy
    d = V.christoffersen(5, 0, 0, 3)  # pi01 = 0, pi11 = 1
    pi = 3 / 8
    expected = -2 * (5 * math.log(1 - pi) + 3 * math.log(pi))  # unrestricted log L = 0
    assert d["status_ind"] == "ok" and d["lr_ind"] == pytest.approx(expected, rel=1e-12)
    d = V.christoffersen(4, 1, 0, 3)
    assert d["status_ind"] == "ok" and math.isfinite(d["lr_ind"])


def test_simulated_coverage_acceptance():
    """M7 acceptance: known volatility does not reject; understated volatility does."""
    rng = np.random.default_rng(20261116)
    n = 3000
    sigma = 0.01 * np.exp(0.5 * np.sin(np.arange(n + 1) / 60.0))
    r = sigma[1:] * rng.standard_normal(n)
    pos = np.arange(n)
    var_true = -sigma[1:] * V.NORMAL_Q
    cov = V.coverage(r, var_true, pos)
    lo, hi = (n * 0.05 + k * 1.96 * math.sqrt(n * 0.05 * 0.95) for k in (-1, 1))
    assert lo <= cov["breaches"] <= hi
    assert cov["p_pof"] > 0.05
    # FHS with the true volatility: residuals are N(0,1)
    z = V.residuals(r, sigma[1:] ** 2)
    path = V.fhs_quantiles(z, pos + 1, pos, 250)
    ok = np.isfinite(path.q)
    fhs = V.coverage(r[ok], V.var_from_quantile(sigma[1:][ok] ** 2, path.q[ok]), pos[ok])
    assert fhs["p_pof"] > 0.05
    under = V.coverage(r, 0.6 * var_true, pos)
    assert under["p_pof"] < 0.01


# --------------------------------------------------------------------------- asset pipeline


def fake_experiment(n=400, gap=None, seed=7, perturb_after=None, truncate=None, name="A"):
    """A minimal experiment: SPY on a business-day calendar with stored forecasts."""
    cal = pd.bdate_range("2015-01-02", periods=n)
    rng = np.random.default_rng(seed)
    sig = 0.01 * np.exp(0.4 * np.sin(np.arange(n) / 40.0))
    r = sig * rng.standard_normal(n)
    if perturb_after is not None:
        r[perturb_after:] = r[perturb_after:] * 3.0 + 0.01
    if gap is not None:
        r[gap] = np.nan
    if truncate is not None:
        cal, r, sig = cal[:truncate], r[:truncate], sig[:truncate]
    origins = cal[30:-1]
    vv = 252 * sig[30:-1] ** 2
    preds = {}
    for i, m in enumerate(PRIMARY_MODELS):
        f = pd.DataFrame({"ticker": "SPY", "date": origins, "V": vv * (1 + 0.05 * i)})
        if perturb_after is not None:
            later = np.arange(30, len(cal) - 1) >= perturb_after - 1
            f.loc[later, "V"] *= 2.0
        if m == "garch":
            f["var_1d"] = f["V"] / 252 * 1.1
        preds[m] = SimpleNamespace(predictions=f)
    common = pd.DataFrame({"ticker": "SPY", "date": origins, "rvar": vv})
    if gap is not None:
        common = common[common["date"] != cal[gap]]  # V6 drops origins touching the gap
    cfg = SimpleNamespace(
        experiment=name,
        target=SimpleNamespace(annualisation=252),
        var=SimpleNamespace(min_history=250, hist_sim_window=20),
    )
    prices = pd.DataFrame({"ticker": "SPY", "date": cal, "simple_return": r})
    return SimpleNamespace(
        cfg=cfg,
        runs=preds,
        common=common,
        dataset_prices=prices,
        market=SimpleNamespace(calendar=cal),
        features=pd.DataFrame({"ticker": "SPY", "date": cal, "rv_22": np.sqrt(252) * sig}),
    )


def test_asset_pipeline_common_origins_and_independent_recomputation():
    exp = fake_experiment()
    res = VR.asset_var(exp, "SPY")
    f = res.frame
    per = f.groupby(["model", "method"])["origin"].agg(["min", "max", "count"])
    assert per.nunique().max() == 1  # identical evaluation origins for every series
    assert set(f["model"]) == {*PRIMARY_MODELS, "garch_5d", "hs"}
    assert res.origins["first_eval_origin"] == exp.market.calendar[30 + 250]
    assert res.origins["residuals_at_first_eval"] == 250
    # independent recomputation of one VaR for har at the first evaluation origin
    cal = exp.market.calendar
    r = exp.dataset_prices["simple_return"].to_numpy()
    v = exp.runs["har"].predictions["V"].to_numpy()
    z = [r[31 + u] / math.sqrt(v[u] / 252) for u in range(250)]
    q = float(np.quantile(z, 0.05))
    row = f[(f["model"] == "har") & (f["method"] == "fhs")].iloc[0]
    assert row["origin"] == cal[280] and row["target"] == cal[281]
    assert row["var"] == pytest.approx(-math.sqrt(v[250] / 252) * q, rel=1e-12)
    assert row["R"] == r[281]
    g = f[(f["model"] == "garch") & (f["method"] == "fhs")].iloc[0]
    assert g["sigma2"] == pytest.approx(exp.runs["garch"].predictions["var_1d"].iloc[250])
    g5 = f[(f["model"] == "garch_5d") & (f["method"] == "fhs")].iloc[0]
    assert g5["sigma2"] == pytest.approx(exp.runs["garch"].predictions["V"].iloc[250] / 252)


def test_missing_session_handling():
    exp = fake_experiment(gap=200)
    res = VR.asset_var(exp, "SPY")
    cal = exp.market.calendar
    # origin 199's next return is missing: no residual from it, and origin 200 left V6
    assert res.origins["var_origins"] == len(cal) - 31 - 1
    # eligible at origin 260: origins 30..259 (230), minus 199 (no next return), minus 200
    assert res.residual_counts.loc[cal[260]] == 230 - 2
    f = res.frame[(res.frame["model"] == "rw") & (res.frame["method"] == "fhs")]
    assert cal[199] not in set(f["origin"])
    # the hs window touching the gap is undefined, so those origins are excluded
    assert res.origins["excluded_hs_undefined"] == 0 or f["origin"].min() > cal[219]


def test_future_data_perturbation_and_truncation():
    base = VR.asset_var(fake_experiment(), "SPY").frame
    cut = 330
    pert = VR.asset_var(fake_experiment(perturb_after=cut), "SPY").frame
    keep = base["target"] < pd.bdate_range("2015-01-02", periods=400)[cut]
    cols = ["model", "method", "origin", "q", "var", "breach"]
    left = base.loc[keep, cols].reset_index(drop=True)
    right = pert.loc[pert["target"].isin(base.loc[keep, "target"]), cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right)
    assert not base.loc[~keep, "var"].equals(pert.loc[~pert.index.isin(left.index), "var"])
    trunc = VR.asset_var(fake_experiment(truncate=360), "SPY").frame
    common = base[base["target"].isin(trunc["target"])][cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(common, trunc[cols].reset_index(drop=True))


def test_deterministic_repeated_execution():
    a = VR.asset_var(fake_experiment(), "SPY").frame
    b = VR.asset_var(fake_experiment(), "SPY").frame
    pd.testing.assert_frame_equal(a, b)


def test_views_use_continuous_b_history():
    a = VR.asset_var(fake_experiment(n=600, name="A", truncate=None), "SPY").frame
    b = VR.asset_var(fake_experiment(n=700, name="B"), "SPY").frame
    # A starts later than B on the same calendar: shift A's dates forward by 100 sessions
    shift = pd.bdate_range("2015-01-02", periods=700)
    a = a.assign(
        origin=shift[np.searchsorted(shift, a["origin"]) + 100],
        target=shift[np.searchsorted(shift, a["target"]) + 100],
        target_pos=a["target_pos"] + 100,
    )
    views, excl = VR.make_views({"A": a, "B": b})
    sliced = views[views["view"] == "B_on_A"]
    assert set(sliced["target"]) == set(a["target"]) & set(b["target"])
    # B on A's dates keeps B's longer residual history (no reset at the view start)
    first = sliced["n_residuals"].min()
    assert first > a["n_residuals"].min()
    assert excl.empty or excl["A_sessions_not_in_B"].sum() >= 0
    cov = VR.coverage_table(views)
    assert set(cov["view"]) == {"A", "B_on_A", "B"}
    assert (cov.groupby("view")["T"].nunique() == 1).all()


# --------------------------------------------------------------------------- CLI and storage


def test_cli_var_needs_two_configs(tmp_configs):
    assert main(["var", "--config", str(tmp_configs["A"])]) == EXIT_CONFIG_ERROR
    args = ["var", "--config", str(tmp_configs["A"]), "--config", str(tmp_configs["B"])]
    assert main(args) == EXIT_FAILURE  # no snapshot pinned


def test_var_end_to_end_on_stored_predictions(tmp_configs, cfg_a, cfg_b, capsys):
    import json
    from pathlib import Path

    from tests.conftest import make_raw_set, pin_snapshot
    from tests.test_backtest import _fake_predictions
    from volengine.cli import EXIT_OK
    from volengine.data.store import create_snapshot, snapshots_root
    from volengine.features.build import load_feature_set

    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    pinned = {k: pin_snapshot(tmp_configs[k], snapshot) for k in ("A", "B")}
    for k in ("A", "B"):
        assert main(["features", "build", "--config", str(tmp_configs[k])]) == EXIT_OK
    first = np.sort(load_feature_set(pinned["A"]).features["date"].unique())[300]
    for k in ("A", "B"):
        _fake_predictions(pinned[k], first, exact_ewma=True)
    capsys.readouterr()
    args = ["var", "--config", str(tmp_configs["A"]), "--config", str(tmp_configs["B"])]
    assert main(args) == EXIT_OK
    directory = Path(capsys.readouterr().out.strip())
    report = (directory / "report.md").read_text()
    for heading in ("## 1. Evaluation origins", "## 3. SPY coverage", "XGBoost spikes"):
        assert heading in report
    cov = pd.read_parquet(directory / "coverage.parquet")
    assert set(cov["view"]) == {"A", "B_on_A", "B"}
    assert set(cov["model"]) == {*PRIMARY_MODELS, "garch_5d", "hs"}
    assert not set(cov["model"]) & {"xgb_close", "har_pooled", "garch_tol"}
    t = cov.groupby(["view", "ticker"])["T"].nunique()
    assert (t == 1).all()  # identical evaluation sessions per view and asset
    ver = pd.read_parquet(directory / "verification.parquet")
    assert (ver["ewma_max_abs_diff"] <= 1e-12).all()
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert main(args) == EXIT_OK  # identical rerun: nothing written
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == files
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["includes_holdout"] is False
    assert manifest["quantile"].endswith("method='linear')")
    assert "A/xgb_full" in manifest["predictions"]


def test_verify_rejects_inconsistent_ewma(tmp_configs):
    exp = fake_experiment()
    exp.features["cumret_1"] = 0.01
    exp.cfg.models = SimpleNamespace(ewma_lambda=0.94, ewma_init_rows=22, ewma_burn_in=66)
    with pytest.raises(V.VarError):
        VR.verify_variances(exp, "SPY")


def test_backtest_module_constants_reused():
    assert VR.CRISIS_WINDOWS is BR.CRISIS_WINDOWS and VR.SPIKE_RATIO == BR.SPIKE_RATIO
