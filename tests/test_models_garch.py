"""GARCH(1,1): recursion, aggregation, arch agreement, refits, failures, windows, leakage.

Conventions under test are in ``docs/GARCH.md``.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from tests.test_features_build import CALENDAR, panel
from tests.test_validation_walkforward import MIN_ROWS, cfg, feature_set  # noqa: F401
from volengine.models import garch as g
from volengine.validation import walkforward as wf

P = g.GarchParams(0.05, 0.08, 0.90)


def simulate(n, params=P, seed=0, burn=500):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n + burn)
    h = params.omega / (1 - params.persistence)
    y = np.empty(n + burn)
    for t in range(n + burn):
        y[t] = math.sqrt(h) * z[t]
        h = params.omega + params.alpha * y[t] ** 2 + params.beta * h
    return y[burn:]


# --- recursion, aggregation and units ------------------------------------------------


def test_filter_recursion_by_hand():
    y = np.array([1.0, -2.0, 0.5])
    b = 0.8
    h1 = 0.05 + 0.08 * b + 0.90 * b  # arch convention: h_1 = omega + (alpha + beta) * b
    h2 = 0.05 + 0.08 * 1.0 + 0.90 * h1
    h3 = 0.05 + 0.08 * 4.0 + 0.90 * h2
    assert g.filter_variance(y, P, b) == pytest.approx([h1, h2, h3])


def test_multi_step_forecast_by_hand_and_closed_form():
    h1 = 2.0
    steps = g.multi_step(h1, P)
    by_hand = [2.0]
    for _ in range(4):
        by_hand.append(0.05 + 0.98 * by_hand[-1])
    assert steps == pytest.approx(by_hand)
    s2 = 0.05 / 0.02
    assert steps == pytest.approx([s2 + 0.98**k * (h1 - s2) for k in range(5)])


def test_five_day_variance_annualisation_and_scaling():
    """V = (252/5) * sum of five daily variances in decimal units (h in percent^2 / 100^2)."""
    h1 = 1.21  # percent^2: daily volatility 1.1%
    expected = 252 / 5 * sum(g.multi_step(h1, P)) / 1e4
    assert g.five_day_variance(h1, P, 100.0, 252) == pytest.approx(expected)
    # Flat variance of 1 percent^2 a day is an annualised variance of 252 * 1e-4.
    const = g.GarchParams(1.0 * (1 - 0.98), 0.08, 0.90)  # sigma2 = 1 percent^2
    assert g.five_day_variance(1.0, const, 100.0, 252) == pytest.approx(252 * 1e-4)
    # Neither the fifth-day nor the one-step variance is substituted for the average.
    h_steps = g.multi_step(4.0, const)
    assert g.five_day_variance(4.0, const, 100.0, 252) != pytest.approx(252 * h_steps[0] / 1e4)
    assert g.five_day_variance(4.0, const, 100.0, 252) != pytest.approx(252 * h_steps[4] / 1e4)


@pytest.mark.parametrize(
    ("params", "problem"),
    [
        (g.GarchParams(0.05, 0.08, 0.90), ""),
        (g.GarchParams(0.0, 0.08, 0.90), "omega not positive"),
        (g.GarchParams(0.05, -0.01, 0.90), "negative alpha or beta"),
        (g.GarchParams(0.05, 0.10, 0.90), "non-stationary persistence 1.000000"),
        (g.GarchParams(math.nan, 0.1, 0.8), "non-finite parameters"),
    ],
)
def test_validity_checks(params, problem):
    assert g.validity_problem(params) == problem


def test_validity_rejects_non_positive_filtered_variance():
    assert "filtered variance" in g.validity_problem(P, np.array([1.0, 0.0]))


# --- agreement with arch ---------------------------------------------------------------


@pytest.fixture(scope="module")
def fitted():
    y = simulate(5000, seed=1)
    res = arch_model(y, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
    return y, res


def test_estimate_matches_arch_and_recovers_parameters(fitted):
    """Seeded 5,000-observation recovery: each estimate within 4 asymptotic standard errors."""
    y, res = fitted
    params, diag, reason = g.estimate(y)
    assert reason == "" and diag["convergence_flag"] == 0
    np.testing.assert_allclose(
        [params.omega, params.alpha, params.beta], res.params.to_numpy(), rtol=1e-10
    )
    truth = np.array([P.omega, P.alpha, P.beta])
    est = np.array([params.omega, params.alpha, params.beta])
    assert (np.abs(est - truth) <= 4 * res.std_err.to_numpy()).all(), (est, res.std_err)
    assert abs(params.persistence - P.persistence) < 0.02


def test_backcast_and_filter_match_arch(fitted):
    y, res = fitted
    p = g.GarchParams(*res.params.to_numpy())
    b = g.backcast(y)
    assert b == pytest.approx(res.model.volatility.backcast(y))
    np.testing.assert_allclose(
        g.filter_variance(y, p, b), res.conditional_volatility**2, rtol=1e-10
    )


def test_five_step_forecast_matches_arch(fitted):
    y, res = fitted
    p = g.GarchParams(*res.params.to_numpy())
    h = g.filter_variance(y, p, g.backcast(y))
    h_next = p.omega + p.alpha * y[-1] ** 2 + p.beta * h[-1]
    ref = res.forecast(horizon=5, reindex=False).variance.to_numpy()[-1]
    np.testing.assert_allclose(g.multi_step(h_next, p), ref, rtol=1e-10)


# --- model on a single synthetic asset ---------------------------------------------


def frame(y, start="2000-01-03", ticker="AAA"):
    dates = pd.bdate_range(start, periods=len(y))
    return pd.DataFrame({"date": dates, "ticker": ticker, "cumret_1": y / 100})


def train_rows(tickers):
    return pd.DataFrame({"ticker": tickers})


def test_daily_filtering_between_refits_matches_arch_fix():
    """Parameters fixed at R; the state advances with each new return (arch ``fix``)."""
    y = simulate(1300, seed=2)
    f = frame(y)
    model = g.Garch(min_returns=756)
    model.prepare(f)
    refit = f["date"].iloc[999]
    (rec,) = model.fit(train_rows(["AAA"]), refit)
    assert rec["status"] == "ok" and rec["n_rows"] == 1000
    block = f.iloc[999:1020]
    out = model.predict(block)
    info = json.loads(rec["coefficients"])
    p = g.GarchParams(info["omega"], info["alpha"], info["beta"])
    for j, origin in enumerate(range(999, 1020)):
        fixed = arch_model(y[: origin + 1], mean="Zero", vol="GARCH", rescale=False).fix(
            [p.omega, p.alpha, p.beta]
        )
        # arch's backcast uses the first 75 returns, unchanged by extending the sample
        ref = fixed.forecast(horizon=5, reindex=False).variance.to_numpy()[-1]
        assert out["V"].iloc[j] == pytest.approx(252 / 5 * ref.sum() / 1e4, rel=1e-10)
        assert out["var_1d"].iloc[j] == pytest.approx(ref[0] / 1e4, rel=1e-10)
    assert (out["param_date"] == refit).all() and not out["params_reused"].any()
    assert list(out["param_age"]) == list(range(21))
    assert out["V"].nunique() == 21  # the forecast responds to every new return


def test_forecast_at_t_ignores_returns_after_t():
    y = simulate(1100, seed=3)
    f = frame(y)
    model = g.Garch(min_returns=756)
    model.prepare(f)
    model.fit(train_rows(["AAA"]), f["date"].iloc[999])
    base = model.predict(f.iloc[999:1020])
    shocked = y.copy()
    shocked[1010:] *= 5
    model2 = g.Garch(min_returns=756)
    model2.prepare(frame(shocked))
    model2.fit(train_rows(["AAA"]), f["date"].iloc[999])
    moved = model2.predict(f.iloc[999:1020])
    pd.testing.assert_series_equal(base["V"].iloc[:11], moved["V"].iloc[:11])
    assert not np.allclose(base["V"].iloc[11:], moved["V"].iloc[11:])


def failing_after(n_ok):
    calls = {"n": 0}

    def estimator(y):
        calls["n"] += 1
        if calls["n"] > n_ok:
            return None, {"convergence_flag": 1}, "optimiser did not converge (forced)"
        return g.estimate(y)

    return estimator


def test_initial_fit_failure_gives_no_forecast():
    y = simulate(1100, seed=4)
    f = frame(y)
    model = g.Garch(min_returns=756, estimator=failing_after(0))
    model.prepare(f)
    (rec,) = model.fit(train_rows(["AAA"]), f["date"].iloc[999])
    assert rec["status"].startswith("failed") and "no valid parameters" in rec["status"]
    assert model.predict(f.iloc[999:1020])["V"].isna().all()


def test_later_failure_reuses_parameters_and_keeps_filtering():
    y = simulate(1200, seed=5)
    f = frame(y)
    model = g.Garch(min_returns=756, estimator=failing_after(1))
    model.prepare(f)
    r0, r1 = f["date"].iloc[999], f["date"].iloc[1020]
    (first,) = model.fit(train_rows(["AAA"]), r0)
    first_block = model.predict(f.iloc[999:1020])
    (second,) = model.fit(train_rows(["AAA"]), r1)
    assert second["status"].startswith("failed") and "reusing parameters of" in second["status"]
    out = model.predict(f.iloc[1020:1041])
    assert out["params_reused"].all() and (out["param_date"] == r0).all()
    assert list(out["param_age"]) == list(range(21, 42))
    assert out["V"].notna().all()
    # Same parameters, state continued through the new returns: equals filtering
    # the whole series with the first parameters.
    info = json.loads(first["coefficients"])
    p = g.GarchParams(info["omega"], info["alpha"], info["beta"])
    h = g.filter_variance(y[:1041], p, g.backcast(y))
    for j, origin in enumerate(range(1020, 1041)):
        h_next = p.omega + p.alpha * y[origin] ** 2 + p.beta * h[origin]
        assert out["V"].iloc[j] == pytest.approx(g.five_day_variance(h_next, p, 100.0, 252))
    assert json.loads(second["coefficients"])["reused"] is True
    assert first_block["V"].notna().all()


def test_contiguous_sample_never_bridges_a_missing_return():
    y = simulate(1300, seed=6)
    y[200] = np.nan  # a return spanning a gap (rule D4)
    f = frame(y)
    model = g.Garch(min_returns=756)
    model.prepare(f)
    (rec,) = model.fit(train_rows(["AAA"]), f["date"].iloc[1199])
    info = json.loads(rec["coefficients"])
    assert rec["n_rows"] == 999 and info["sample_start"] == str(f["date"].iloc[201].date())
    (short,) = model.fit(train_rows(["AAA"]), f["date"].iloc[900])
    assert "insufficient contiguous returns (700)" in short["status"]


def test_late_listed_asset_and_missing_return_at_refit():
    y = simulate(1300, seed=7)
    late = np.r_[np.full(300, np.nan), y[300:]]  # listing at row 300 (no earlier returns)
    f = pd.concat([frame(y), frame(late, ticker="LATE")])
    model = g.Garch(min_returns=756)
    model.prepare(f)
    recs = model.fit(train_rows(["AAA", "LATE"]), f["date"].iloc[1199])
    by = {r["unit"]: r for r in recs}
    assert by["AAA"]["n_rows"] == 1200 and by["LATE"]["n_rows"] == 900
    gap = y.copy()
    gap[1199] = np.nan
    model.prepare(frame(gap))
    (rec,) = model.fit(train_rows(["AAA"]), frame(gap)["date"].iloc[1199])
    assert "no return at refit date" in rec["status"]


def test_expanding_and_rolling_windows():
    y = simulate(2000, seed=8)
    f = frame(y)
    expanding, rolling = g.Garch(min_returns=756), g.Garch(min_returns=756, rolling_rows=1260)
    assert (expanding.name, expanding.role) == ("garch", "primary")
    assert (rolling.name, rolling.role) == ("garch_rolling", "robustness")
    for m in (expanding, rolling):
        m.prepare(f)
    for pos, n_exp, n_roll in ((999, 1000, 1000), (1499, 1500, 1260), (1999, 2000, 1260)):
        (e,) = expanding.fit(train_rows(["AAA"]), f["date"].iloc[pos])
        (r,) = rolling.fit(train_rows(["AAA"]), f["date"].iloc[pos])
        assert (e["n_rows"], r["n_rows"]) == (n_exp, n_roll)
        assert json.loads(r["coefficients"])["sample_start"] == str(
            f["date"].iloc[pos + 1 - n_roll].date()
        )


# --- harness integration ---------------------------------------------------------------


@pytest.fixture
def inputs(cfg):  # noqa: F811
    return panel(cfg.data.tickers)


def run_garch(cfg, prices, vix, calendar, **kwargs):  # noqa: F811
    model = g.Garch(min_returns=MIN_ROWS, **kwargs)
    (run,) = wf.run_walkforward(cfg, feature_set(cfg, prices, vix, calendar), calendar, [model])
    return run


def test_return_column_is_the_log_return(cfg, inputs):  # noqa: F811
    prices, vix = inputs
    fs = feature_set(cfg, prices, vix, CALENDAR)
    merged = fs.features.merge(prices[["ticker", "date", "log_return"]], on=["ticker", "date"])
    np.testing.assert_array_equal(merged[g.RETURN_COLUMN], merged["log_return"])


def test_harness_run_schema_and_forecasts_without_future_targets(cfg, inputs):  # noqa: F811
    prices, vix = inputs
    run = run_garch(cfg, prices, vix, CALENDAR)
    p = run.predictions
    assert list(p.columns) == [*wf.PREDICTION_COLUMNS, *g.EXTRA_COLUMNS]
    assert len(p) > 0 and (p["V"] > 0).all() and (p["var_1d"] > 0).all()
    assert (p["param_date"] <= p["date"]).all() and (p["refit_date"] == p["param_date"]).all()
    assert p["date"].max() == CALENDAR[-1]  # the last origins have no target yet
    assert len(p) + len(run.no_forecast) == len(prices)
    ratio = p["V"] / (252 * p["var_1d"])
    assert ratio.between(0.2, 5).all()


@pytest.mark.parametrize("cut", [205, 230])
def test_garch_future_perturbation_and_truncation(cfg, inputs, cut):  # noqa: F811
    prices, vix = inputs
    base = run_garch(cfg, prices, vix, CALENDAR).predictions
    end = CALENDAR[cut]
    shocked = prices.copy()
    later = shocked["date"] > end
    shocked.loc[later, "log_return"] *= -3.0
    shocked.loc[later, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.9
    moved = run_garch(cfg, shocked, vix, CALENDAR).predictions
    short = run_garch(
        cfg, prices[prices["date"] <= end], vix[vix["date"] <= end], CALENDAR[: cut + 1]
    ).predictions
    old = base[base["date"] <= end].reset_index(drop=True)
    assert len(old) > 0
    pd.testing.assert_frame_equal(old, moved[moved["date"] <= end].reset_index(drop=True))
    pd.testing.assert_frame_equal(old, short.reset_index(drop=True))


def test_garch_run_is_reproducible_and_stored_with_schema_2(cfg, inputs):  # noqa: F811
    prices, vix = inputs
    a = run_garch(cfg, prices, vix, CALENDAR)
    b = run_garch(cfg, prices, vix, CALENDAR)
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    pd.testing.assert_frame_equal(a.fits, b.fits)
    manifest = {
        "feature_set_id": "x",
        "dataset_sha256": "y",
        "snapshot_id": "z",
    }
    directory, written = wf.write_model_run(cfg, manifest, a)
    stored = json.loads((directory / "manifest.json").read_text())
    assert written and stored["schema_version"] == 2
    assert stored["extra_columns"] == list(g.EXTRA_COLUMNS)
    loaded = wf.load_model_run(cfg, "garch")
    pd.testing.assert_frame_equal(loaded.predictions, a.predictions)


def test_rolling_window_differs_only_after_the_window_fills(cfg, inputs):  # noqa: F811
    prices, vix = inputs
    exp = run_garch(cfg, prices, vix, CALENDAR).predictions
    roll = run_garch(cfg, prices, vix, CALENDAR, rolling_rows=100).predictions
    merged = exp.merge(roll, on=["ticker", "date"], suffixes=("_e", "_r"))
    same = merged["est_rows_e"] <= 100
    np.testing.assert_allclose(merged.loc[same, "V_e"], merged.loc[same, "V_r"], rtol=1e-12)
    assert (merged.loc[~same, "est_rows_r"] == 100).all()


def test_boundary_tolerance_only_in_sensitivity_variant():
    from volengine.models.garch import BOUNDARY_TOL, Garch, GarchParams, validity_problem

    near = GarchParams(0.01, 0.1, 0.9 - 1e-10)  # persistence 1 - 1e-10 < 1
    assert validity_problem(near) == ""  # primary rule: strict alpha + beta < 1
    assert "boundary tolerance" in validity_problem(near, tol=BOUNDARY_TOL)
    assert validity_problem(GarchParams(0.01, 0.1, 0.85), tol=BOUNDARY_TOL) == ""
    primary, sensitivity = Garch(), Garch(persistence_tol=BOUNDARY_TOL)
    assert (primary.name, primary.role) == ("garch", "primary")
    assert (sensitivity.name, sensitivity.role) == ("garch_tol", "robustness")
