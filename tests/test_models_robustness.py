"""Log-HAR robustness model: hand values, transformations, edge cases and leakage."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from tests.test_features_build import CALENDAR
from tests.test_validation_walkforward import cfg, feature_set, inputs  # noqa: F401  (fixtures)
from volengine.models.robustness import OFFSET_FRACTION, HarLog, log_design
from volengine.validation import walkforward as wf

T = pd.Timestamp("2023-01-02")


def frame(n, seed, beta=(-0.5, 0.1, 0.4, 0.45), noise=0.0, ticker="SPY"):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 0.2, n)
    x1[::25] = 0.0  # zero daily returns occur in real data
    x5 = rng.uniform(0.005, 0.15, n)
    x22 = rng.uniform(0.01, 0.1, n)
    out = pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.bdate_range("2019-01-01", periods=n),
            "abs_ret": np.sqrt(x1),
            "rv_5": np.sqrt(x5),
            "rv_22": np.sqrt(x22),
        }
    )
    c = OFFSET_FRACTION * x1.mean()
    log_rvar = (
        beta[0]
        + beta[1] * np.log(x1 + c)
        + beta[2] * np.log(x5)
        + beta[3] * np.log(x22)
        + noise * rng.standard_normal(n)
    )
    return out.assign(rvar=np.exp(log_rvar))


def test_offset_and_log_design_by_hand():
    f = frame(4, 0)
    c = 0.02 * float(np.mean(f["abs_ret"] ** 2))
    z = log_design(f, c)
    assert z[0, 0] == pytest.approx(math.log(0.0 + c))  # first row has x1 = 0
    assert z[1, 1] == pytest.approx(math.log(f["rv_5"].iloc[1] ** 2))
    assert z[2, 2] == pytest.approx(math.log(f["rv_22"].iloc[2] ** 2))


def test_exact_recovery_and_unit_smearing_without_noise():
    beta = (-0.5, 0.1, 0.4, 0.45)
    train = frame(800, 1, beta)
    model = HarLog()
    [record] = model.fit(train, T)
    assert record["status"] == "ok" and record["rank"] == 4
    fitted = json.loads(record["coefficients"])
    assert [fitted[k] for k in ("b0", "z1", "z5", "z22")] == pytest.approx(beta, abs=1e-9)
    assert fitted["offset"] == pytest.approx(0.02 * float(np.mean(train["abs_ret"] ** 2)))
    assert fitted["smearing"] == pytest.approx(1.0, abs=1e-9)
    origins = frame(5, 2).drop(columns="rvar")
    c = fitted["offset"]
    expected = np.exp(
        beta[0]
        + beta[1] * np.log(origins["abs_ret"] ** 2 + c)
        + beta[2] * np.log(origins["rv_5"] ** 2)
        + beta[3] * np.log(origins["rv_22"] ** 2)
    )
    out = model.predict(origins)
    np.testing.assert_allclose(out["V"], expected, rtol=1e-9)
    assert not out["floored"].any()


def test_smearing_is_mean_of_exponentiated_training_residuals():
    train = frame(3000, 3, noise=0.6)
    model = HarLog()
    [record] = model.fit(train, T)
    fitted = json.loads(record["coefficients"])
    x = np.column_stack([np.ones(len(train)), log_design(train, fitted["offset"])])
    b = np.array([fitted[k] for k in ("b0", "z1", "z5", "z22")])
    resid = np.log(train["rvar"]) - x @ b
    assert fitted["smearing"] == pytest.approx(float(np.mean(np.exp(resid))))
    # Gaussian residuals with sd 0.6: smearing near exp(0.18) = 1.197
    assert fitted["smearing"] == pytest.approx(math.exp(0.18), abs=0.05)


def test_smearing_removes_the_downward_bias_of_the_naive_back_transform():
    train = frame(20_000, 4, noise=0.6)
    model = HarLog()
    model.fit(train, T)
    v = model.predict(train.drop(columns="rvar"))["V"]
    raw = v / json.loads(model.fit(train, T)[0]["coefficients"])["smearing"]
    assert np.mean(train["rvar"] / v) == pytest.approx(1.0, abs=0.02)
    assert np.mean(train["rvar"] / raw) == pytest.approx(math.exp(0.18), abs=0.03)


def test_missing_or_zero_slow_regressors_give_no_forecast():
    model = HarLog()
    model.fit(frame(300, 5), T)
    origins = frame(3, 6).drop(columns="rvar")
    origins.loc[0, "rv_5"] = 0.0
    origins.loc[1, "rv_22"] = np.nan
    v = model.predict(origins)["V"]
    assert v.iloc[:2].isna().all() and v.iloc[2] > 0


def test_non_positive_training_target_makes_the_fit_fail():
    train = frame(300, 7)
    train.loc[10, "rvar"] = 0.0
    model = HarLog()
    [record] = model.fit(train, T)
    assert record["status"] == "failed: non-finite values"
    assert model.predict(train.head(3))["V"].isna().all()


def test_unfitted_asset_gets_no_forecast():
    model = HarLog()
    model.fit(frame(300, 8, ticker="SPY"), T)
    assert model.predict(frame(3, 9, ticker="XLC"))["V"].isna().all()


# --- harness: same schedule, leakage, truncation ------------------------------------


def run_log(cfg, prices, vix, calendar):  # noqa: F811
    return wf.run_walkforward(cfg, feature_set(cfg, prices, vix, calendar), calendar, [HarLog()])[0]


def test_har_log_uses_the_same_schedule_and_origins_as_har(cfg, inputs):  # noqa: F811
    from volengine.models.baselines import Har

    prices, vix = inputs
    fs = feature_set(cfg, prices, vix, CALENDAR)
    har, log = wf.run_walkforward(cfg, fs, CALENDAR, [Har(), HarLog()])
    keys = ["ticker", "date", "refit_date", "train_rows", "train_last_target_end"]
    pd.testing.assert_frame_equal(har.predictions[keys], log.predictions[keys])
    pd.testing.assert_frame_equal(har.no_forecast, log.no_forecast)
    assert (log.predictions["role"] == "robustness").all()


@pytest.mark.parametrize("cut", [205, 230])
def test_har_log_future_perturbation_and_truncation(cfg, inputs, cut):  # noqa: F811
    prices, vix = inputs
    base = run_log(cfg, prices, vix, CALENDAR).predictions
    end = CALENDAR[cut]
    shocked = prices.copy()
    later = shocked["date"] > end
    shocked.loc[later, "log_return"] *= -3.0
    shocked.loc[later, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.9
    moved = run_log(cfg, shocked, vix, CALENDAR).predictions
    short = run_log(
        cfg, prices[prices["date"] <= end], vix[vix["date"] <= end], CALENDAR[: cut + 1]
    ).predictions
    old = base[base["date"] <= end].reset_index(drop=True)
    assert len(old) > 0
    pd.testing.assert_frame_equal(old, moved[moved["date"] <= end].reset_index(drop=True))
    pd.testing.assert_frame_equal(old, short.reset_index(drop=True))
