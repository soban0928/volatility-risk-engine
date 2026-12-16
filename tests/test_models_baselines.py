"""Baseline models against hand-calculated values and synthetic recovery."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from volengine.models.baselines import Ewma, Har, HarPooled, RandomWalk, ewma_state, ols

A = 252
T = pd.Timestamp


def rows(**columns) -> pd.DataFrame:
    n = len(next(iter(columns.values())))
    base = {"ticker": ["SPY"] * n, "date": pd.bdate_range("2020-01-01", periods=n)}
    return pd.DataFrame({**base, **columns})


def test_random_walk_is_trailing_five_session_variance():
    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    rv5 = math.sqrt(A / 5 * float(np.sum(r**2)))
    out = RandomWalk().predict(rows(rv_5=[rv5]))
    assert out["V"].iloc[0] == pytest.approx(A / 5 * (1 + 4 + 9 + 1 + 4) * 1e-4)


def test_ewma_initialisation_recursion_and_burn_in_by_hand():
    r = np.array([0.01, -0.02, 0.03, 0.04, -0.01])
    out = ewma_state(r, 0.94, init_rows=3, burn_in=4)
    s2 = (1 + 4 + 9) * 1e-4 / 3  # mean of the first three squared returns, at t = 2
    s3 = 0.94 * s2 + 0.06 * 0.0016
    s4 = 0.94 * s3 + 0.06 * 0.0001
    assert np.isnan(out[:3]).all()  # burn-in: four returns needed
    assert out[3] == pytest.approx(s3)
    assert out[4] == pytest.approx(s4)
    # The full burn-in (66) is longer than the initialisation (22): with
    # init_rows = burn_in the first value is the plain initial mean.
    assert ewma_state(r, 0.94, 3, 3)[2] == pytest.approx(s2)


def test_ewma_state_uses_only_past_returns():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 200)
    base = ewma_state(r, 0.94, 22, 66)
    moved = r.copy()
    moved[150:] *= 5
    after = ewma_state(moved, 0.94, 22, 66)
    np.testing.assert_array_equal(base[:150], after[:150])
    assert after[150] != base[150]  # S_t includes r_t


def test_ewma_missing_return_restarts_initialisation_and_burn_in():
    r = np.full(100, 0.01)
    r[70] = np.nan
    out = ewma_state(r, 0.94, 22, 66)
    assert not np.isnan(out[65:70]).any()
    assert np.isnan(out[70 : 70 + 66]).all()  # new run starts at 71; first value at 71 + 65 = 136


def test_ewma_forecast_is_five_flat_conditional_variances():
    """V = (A/5) * sum_{k=1..5} E_t[S_{t+k-1}] with E_t[r^2_{t+k}] = E_t[S_{t+k-1}] = S_t."""
    s = 2.5e-4
    expected = [s]
    for _ in range(4):  # iterate the recursion in expectation: E[r^2] = S
        expected.append(0.94 * expected[-1] + 0.06 * expected[-1])
    assert expected == pytest.approx([s] * 5)
    model = Ewma(0.94, 3, 3, A)
    frame = rows(cumret_1=[0.01, -0.02, 0.03])
    model.prepare(frame)
    v = model.predict(frame)["V"].iloc[2]
    assert v == pytest.approx(A / 5 * 5 * (14e-4 / 3))


def test_ewma_updates_daily_between_refits():
    """Within one 21-session block every origin uses that day's state; nothing is frozen at R."""
    rng = np.random.default_rng(1)
    frame = rows(cumret_1=rng.normal(0, 0.01, 120))
    model = Ewma(0.94, 22, 66, A)
    model.prepare(frame)
    model.fit(frame.iloc[:0], T("2020-01-01"))
    block = frame.iloc[90:111]
    v = model.predict(block)["V"].to_numpy()
    state = ewma_state(frame["cumret_1"].to_numpy(), 0.94, 22, 66)
    np.testing.assert_allclose(v, A * state[90:111])
    assert len(np.unique(v)) == len(v)


def har_frame(n: int, beta, seed: int, ticker: str = "SPY", alpha: float | None = None, noise=0.0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.001, 0.2, n)
    x5 = rng.uniform(0.005, 0.15, n)
    x22 = rng.uniform(0.01, 0.1, n)
    b0 = beta[0] if alpha is None else alpha
    rvar = b0 + beta[1] * x1 + beta[2] * x5 + beta[3] * x22 + noise * rng.normal(size=n)
    frame = rows(abs_ret=np.sqrt(x1), rv_5=np.sqrt(x5), rv_22=np.sqrt(x22), rvar=rvar)
    return frame.assign(ticker=ticker)


def test_har_recovers_coefficients_exactly_without_noise():
    beta = [0.004, 0.1, 0.35, 0.45]
    frame = har_frame(800, beta, 0)
    model = Har()
    [record] = model.fit(frame, T("2023-01-02"))
    assert record["status"] == "ok" and record["rank"] == 4
    fitted = json.loads(record["coefficients"])
    assert [fitted[k] for k in ("b0", "x1", "x5", "x22")] == pytest.approx(beta, rel=1e-9)
    new = har_frame(5, beta, 9).drop(columns="rvar")
    expected = (
        beta[0]
        + new["abs_ret"] ** 2 * beta[1]
        + new["rv_5"] ** 2 * beta[2]
        + new["rv_22"] ** 2 * beta[3]
    )
    np.testing.assert_allclose(model.predict(new)["V"], np.maximum(expected, frame["rvar"].min()))


def test_har_floor_uses_training_minimum_and_is_flagged():
    """RVar = -0.05 + x22 exactly, with x22 in [0.06, 0.1]: positive in training,
    negative fitted value at a calm origin."""
    rng = np.random.default_rng(2)
    x22 = rng.uniform(0.06, 0.1, 300)
    frame = rows(
        abs_ret=np.sqrt(rng.uniform(0.001, 0.2, 300)),
        rv_5=np.sqrt(rng.uniform(0.005, 0.15, 300)),
        rv_22=np.sqrt(x22),
        rvar=-0.05 + x22,
    )
    model = Har()
    [record] = model.fit(frame, T("2023-01-02"))
    assert record["floor"] == pytest.approx(frame["rvar"].min())
    out = model.predict(rows(abs_ret=[0.1, 0.1], rv_5=[0.1, 0.1], rv_22=[0.1, 0.3]))
    assert out["V"].iloc[0] == frame["rvar"].min()  # raw -0.04: floored
    assert bool(out["floored"].iloc[0])
    assert out["V"].iloc[1] == pytest.approx(-0.05 + 0.09)  # raw 0.04: above the floor
    assert not bool(out["floored"].iloc[1])


def test_har_rank_deficient_design_fails_explicitly_and_gives_no_forecast():
    frame = har_frame(300, [0.01, 0.1, 0.3, 0.4], 3)
    frame["rv_5"] = frame["abs_ret"]  # x5 identical to x1
    model = Har()
    [record] = model.fit(frame, T("2023-01-02"))
    assert record["status"] == "failed: rank deficient"
    assert model.predict(frame.head(3))["V"].isna().all()


def test_ols_rejects_too_few_rows_and_non_finite_values():
    x = np.column_stack([np.ones(3), [1.0, 2.0, 3.0]])
    assert ols(x[:2], np.ones(2))[0] is None
    assert ols(x, np.array([1.0, np.nan, 2.0]))[1]["status"] == "failed: non-finite values"
    beta, info = ols(x, np.array([1.0, 2.0, 3.0]))
    assert beta == pytest.approx([0.0, 1.0], abs=1e-12)
    assert info["condition"] >= 1.0


def test_pooled_har_recovers_asset_intercepts_and_shared_slopes():
    beta = [None, 0.12, 0.3, 0.5]
    frames = [
        har_frame(400, beta, 4, "SPY", alpha=0.002),
        har_frame(400, beta, 5, "XLE", alpha=0.010),
        har_frame(400, beta, 6, "XLU", alpha=-0.001),
    ]
    train = pd.concat(frames, ignore_index=True)
    model = HarPooled()
    [record] = model.fit(train, T("2023-01-02"))
    assert (
        record["status"] == "ok" and record["rank"] == 6
    )  # 3 intercepts + 3 slopes, no common constant
    fitted = json.loads(record["coefficients"])
    assert [fitted["a_SPY"], fitted["a_XLE"], fitted["a_XLU"]] == pytest.approx(
        [0.002, 0.010, -0.001], abs=1e-12
    )
    assert [fitted["x1"], fitted["x5"], fitted["x22"]] == pytest.approx(beta[1:], rel=1e-9)


def test_pooled_har_gives_no_forecast_for_an_asset_it_was_not_fitted_on():
    beta = [None, 0.12, 0.3, 0.5]
    model = HarPooled()
    model.fit(har_frame(400, beta, 4, "SPY", alpha=0.002), T("2023-01-02"))
    new = har_frame(3, beta, 7, "XLC", alpha=0.0).drop(columns="rvar")
    assert model.predict(new)["V"].isna().all()


def test_har_recovers_coefficients_approximately_with_noise():
    beta = [0.004, 0.1, 0.35, 0.45]
    frame = har_frame(20_000, beta, 8, noise=0.002)
    model = Har()
    [record] = model.fit(frame, T("2023-01-02"))
    fitted = json.loads(record["coefficients"])
    assert [fitted[k] for k in ("b0", "x1", "x5", "x22")] == pytest.approx(beta, abs=0.01)
