"""Metrics and statistical tests: hand values, edge cases and seeded calibration."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volengine.validation import metrics
from volengine.validation import tests_stat as ts
from volengine.validation.walkforward import ModelRun

# --- point losses and metrics -----------------------------------------------------


def test_point_losses_by_hand_and_qlike_orientation():
    out = metrics.point_losses(np.array([0.04, 0.09]), np.array([0.01, 0.09]))
    # ratio RVar/V = 4: QLIKE = 4 - ln 4 - 1
    assert out["qlike"].iloc[0] == pytest.approx(3 - math.log(4))
    assert out["qlike"].iloc[1] == 0.0
    assert out["se_vol"].iloc[0] == pytest.approx((0.2 - 0.1) ** 2)
    assert out["ae_vol"].iloc[0] == pytest.approx(0.1)
    assert out["se_var"].iloc[0] == pytest.approx(0.03**2)
    # Under-forecasting by a factor 2 costs more than over-forecasting by a factor 2.
    under = metrics.point_losses(np.array([0.04]), np.array([0.02]))["qlike"].iloc[0]
    over = metrics.point_losses(np.array([0.04]), np.array([0.08]))["qlike"].iloc[0]
    assert under == pytest.approx(2 - math.log(2) - 1)
    assert over == pytest.approx(0.5 - math.log(0.5) - 1)
    assert under > over


def test_point_losses_reject_non_positive_values():
    with pytest.raises(ValueError):
        metrics.point_losses(np.array([0.01]), np.array([0.0]))


def test_summary_metrics_by_hand():
    losses = metrics.point_losses(np.array([0.04, 0.01]), np.array([0.01, 0.04]))
    s = metrics.summarise(losses)
    assert s["rmse_vol"] == pytest.approx(0.1)  # both errors are 0.1 in volatility
    assert s["mae_vol"] == pytest.approx(0.1)
    assert s["mse_var"] == pytest.approx(0.03**2)
    assert s["qlike"] == pytest.approx(((3 - math.log(4)) + (0.25 + math.log(4) - 1)) / 2)


def run(model, rows, reasons=()):
    pred = pd.DataFrame(rows, columns=["ticker", "date", "V"]).assign(floored=False)
    nf = pd.DataFrame(list(reasons), columns=["ticker", "date", "reason"])
    return ModelRun(model, "primary", pred, nf, pd.DataFrame(), 0.0)


D = pd.bdate_range("2021-01-04", periods=4)


def test_common_origins_are_identical_and_exclusions_are_explained():
    targets = pd.DataFrame(
        {
            "ticker": ["SPY"] * 4,
            "date": D,
            "rvar": [0.04, 0.01, 0.02, np.nan],
            "status": ["ok", "ok", "ok", "beyond_data_end"],
        }
    )
    a = run("a", [("SPY", d, 0.02) for d in D])
    b = run("b", [("SPY", d, 0.02) for d in D[[0, 2, 3]]], [("SPY", D[1], "inputs_missing")])
    common, exclusions = metrics.common_origins([a, b], targets)
    assert common["date"].tolist() == [D[0], D[2]]
    causes = dict(zip(exclusions["cause"], exclusions["rows"], strict=True))
    assert causes == {"b:inputs_missing": 1, "target beyond_data_end": 1}
    losses = metrics.loss_panel([a, b], common)
    assert losses.groupby("model").size().tolist() == [2, 2]
    # Recomputable: model a's predictions are untouched by the intersection.
    assert len(a.predictions) == 4


def test_metric_table_aggregate_is_equal_weight_across_assets():
    losses = pd.DataFrame(
        {
            "model": ["m"] * 3,
            "ticker": ["SPY", "SPY", "XLE"],
            "date": D[:3],
            "se_vol": [0.01, 0.01, 0.04],
            "ae_vol": [0.1, 0.1, 0.2],
            "se_var": [1.0, 3.0, 10.0],
            "qlike": [0.2, 0.4, 1.0],
        }
    )
    table = metrics.metric_table(losses).set_index("ticker")
    assert table.loc["SPY", "qlike"] == pytest.approx(0.3)
    assert table.loc["all", "qlike"] == pytest.approx((0.3 + 1.0) / 2)  # not (0.2+0.4+1.0)/3
    assert table.loc["all", "mse_var"] == pytest.approx((2.0 + 10.0) / 2)
    assert table.loc["all", "n"] == 3


# --- HAC and Diebold-Mariano --------------------------------------------------------


def test_hac_lag_rule():
    assert ts.hac_lag(100) == 4
    assert ts.hac_lag(1183) == max(4, math.floor(4 * (11.83) ** (2 / 9)))
    assert ts.hac_lag(10_000) == 11


def test_long_run_variance_by_hand():
    # e = (1, -1, 1, -1); gamma0 = 1; gamma1 = -3/4; Bartlett w1 = 1/2.
    assert ts.long_run_variance(np.array([1.0, -1.0, 1.0, -1.0]), 1) == pytest.approx(1 - 0.75)
    # lag 2: weights become w1 = 2/3, w2 = 1/3, and gamma2 = 2/4:
    # 1 + 2*((2/3)*(-0.75) + (1/3)*0.5) = 1/3
    assert ts.long_run_variance(np.array([1.0, -1.0, 1.0, -1.0]), 2) == pytest.approx(1 / 3)


def test_legacy_diebold_mariano_statistic_by_hand():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.5, 60)
    b = rng.normal(0.8, 0.5, 60)
    res = ts.diebold_mariano_legacy(a, b)
    d = a - b
    n, h, lag = 60, 5, 4
    e = d - d.mean()
    gam = [float(e[j:] @ e[: n - j]) / n for j in range(lag + 1)]
    lrv = gam[0] + 2 * sum((1 - j / (lag + 1)) * gam[j] for j in range(1, lag + 1))
    dm = d.mean() / math.sqrt(lrv / n)
    hln = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    assert res.status == "ok" and res.bandwidth == lag and res.n == n
    assert res.method == "bartlett_hln" and res.df == n - 1
    assert res.statistic == pytest.approx(hln)
    assert res.p_value == pytest.approx(2 * stats.t.sf(abs(hln), n - 1))
    assert res.mean_diff == pytest.approx(d.mean())
    assert ts.diebold_mariano_legacy(b, a).statistic == pytest.approx(-hln)


def test_ewc_basis_is_orthonormal_and_sums_to_zero():
    for n, b in ((30, 3), (60, 6), (1183, 44)):
        phi = ts.ewc_basis(n, b)
        assert np.abs(phi.T @ phi - np.eye(b)).max() < 1e-12
        assert np.abs(phi.sum(axis=0)).max() < 1e-12
    assert [ts.ewc_basis_count(n) for n in (30, 60, 500, 1183, 4171)] == [3, 6, 25, 44, 103]


def test_ewc_diebold_mariano_statistic_by_hand():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.5, 60)
    b = rng.normal(0.8, 0.5, 60)
    d = a - b
    n, big_b = 60, 6  # floor(0.4 * 60^(2/3)) = floor(6.13)
    lam = [
        sum(
            math.sqrt(2 / n) * math.cos(math.pi * j * (t - 0.5) / n) * d[t - 1]
            for t in range(1, n + 1)
        )
        for j in range(1, big_b + 1)
    ]
    omega = sum(x * x for x in lam) / big_b
    t_stat = math.sqrt(n) * d.mean() / math.sqrt(omega)
    res = ts.diebold_mariano(a, b)
    assert (res.status, res.method, res.bandwidth, res.df, res.n) == ("ok", "ewc", 6, 6.0, 60)
    assert res.statistic == pytest.approx(t_stat)
    assert res.p_value == pytest.approx(2 * stats.t.sf(abs(t_stat), 6))
    assert ts.diebold_mariano(b, a).statistic == pytest.approx(-t_stat)
    # The projections ignore the mean: shifting d changes the numerator only.
    shifted = ts.diebold_mariano(a + 0.3, b)
    assert shifted.statistic == pytest.approx(math.sqrt(n) * (d.mean() + 0.3) / math.sqrt(omega))


def test_ewc_variance_is_non_negative_but_can_be_zero_for_a_non_constant_series():
    n = 60  # B = 6; a cosine of frequency 10 is orthogonal to cosines 1..6
    d = np.cos(math.pi * 10 * (np.arange(1, n + 1) - 0.5) / n)
    assert np.ptp(d) > 1 and ts.ewc_long_run_variance(d) < 1e-25
    res = ts.diebold_mariano(d, np.zeros(n))
    assert res.status == "zero long-run variance"
    assert math.isnan(res.statistic) and math.isnan(res.p_value)
    rng = np.random.default_rng(0)
    assert all(ts.ewc_long_run_variance(rng.normal(size=n)) >= 0 for _ in range(100))


@pytest.mark.parametrize("test", [ts.diebold_mariano, ts.diebold_mariano_legacy])
@pytest.mark.parametrize(
    ("a", "b", "status"),
    [
        (np.ones(10), np.zeros(10), "insufficient observations"),
        (np.full(50, 2.0), np.ones(50), "constant loss differential"),
        (np.ones(50), np.ones(50), "constant loss differential"),
        (np.r_[np.ones(49), np.nan], np.zeros(50), "non-finite losses"),
    ],
)
def test_diebold_mariano_undefined_cases_give_no_p_value(test, a, b, status):
    res = test(a, b)
    assert res.status == status
    assert math.isnan(res.p_value) and math.isnan(res.statistic)


def _dm_rejections(n: int, test, reps: int = 2000, seed: int = 20261210) -> int:
    """Two forecasts of the same target with independent MA(4) errors of equal
    variance; losses are squared errors, so E[d] = 0 and d is serially
    dependent up to lag 4, like losses on overlapping five-day targets."""
    rng = np.random.default_rng(seed)
    theta = np.ones(5) / math.sqrt(5)
    rejections = 0
    for _ in range(reps):
        e1 = np.convolve(rng.normal(size=n + 4), theta, mode="valid")
        e2 = np.convolve(rng.normal(size=n + 4), theta, mode="valid")
        rejections += test(e1**2, e2**2).p_value < 0.05
    return int(rejections)


@pytest.mark.parametrize("n", [500, 1200])
def test_ewc_diebold_mariano_size_with_ma4_errors(n):
    """Milestone 3 design (one seed) for the primary test. The amended multi-seed
    criterion is tested in test_validation_calibration."""
    assert 0.03 <= _dm_rejections(n, ts.diebold_mariano) / 2000 <= 0.08


def test_legacy_dm_documented_calibration_results_are_reproduced():
    """Legacy regression check: the original test's milestone 3 single-seed results.

    7.15% at n = 500 (inside 3%-8% only by seed luck) and 8.35% at n = 1,200
    (outside): ``docs/review/REVIEW_HANDOFF_M3.md`` section 8 and
    ``docs/robustness/EWC_DM.md``. A change here means the legacy test changed.
    """
    assert _dm_rejections(500, ts.diebold_mariano_legacy) == 143
    assert _dm_rejections(1200, ts.diebold_mariano_legacy) == 167


def test_diebold_mariano_detects_a_real_difference():
    rng = np.random.default_rng(5)
    e1 = rng.normal(size=1000)
    e2 = 1.3 * rng.normal(size=1000)
    assert ts.diebold_mariano(e1**2, e2**2).p_value < 0.01
    assert ts.diebold_mariano_legacy(e1**2, e2**2).p_value < 0.01


# --- Mincer-Zarnowitz ---------------------------------------------------------------


def test_mincer_zarnowitz_recovers_unbiased_forecasts():
    rng = np.random.default_rng(6)
    v = np.exp(rng.normal(-3.5, 0.6, 4000))  # positive variance forecasts
    realised = v * rng.chisquare(5, 4000) / 5  # E[RVar | V] = V
    res = ts.mincer_zarnowitz(realised, v)
    assert res.status == "ok"
    assert res.a == pytest.approx(0.0, abs=3 * res.se_a)
    assert res.b == pytest.approx(1.0, abs=3 * res.se_b)
    assert abs(res.b - 1.0) < 0.1
    assert res.p_value > 0.01


def test_mincer_zarnowitz_rejects_a_biased_forecast():
    rng = np.random.default_rng(7)
    v = np.exp(rng.normal(-3.5, 0.6, 4000))
    realised = v * rng.chisquare(5, 4000) / 5
    res = ts.mincer_zarnowitz(realised, 1.6 * v)
    assert res.b == pytest.approx(1 / 1.6, abs=0.05)
    assert res.p_value < 1e-6


def test_mincer_zarnowitz_by_hand_coefficients():
    v = np.linspace(1.0, 2.0, 40)
    y = 0.5 + 2.0 * v
    res = ts.mincer_zarnowitz(y, v)
    assert (res.a, res.b) == pytest.approx((0.5, 2.0))
    assert res.r2 == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("y", "v", "status"),
    [
        (np.ones(10), np.arange(10.0), "insufficient observations"),
        (np.arange(40.0), np.full(40, 3.0), "singular regression"),
        (np.r_[np.ones(39), np.inf], np.arange(40.0), "non-finite values"),
    ],
)
def test_mincer_zarnowitz_undefined_cases(y, v, status):
    res = ts.mincer_zarnowitz(y, v)
    assert res.status == status
    assert math.isnan(res.p_value)


# --- Holm ---------------------------------------------------------------------------


def test_holm_by_hand():
    # sorted 0.01, 0.02, 0.04 with m = 3: 0.03, max(0.03, 0.04) = 0.04, max(0.04, 0.04) = 0.04
    assert ts.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert ts.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_holm_counts_undefined_tests_in_the_family():
    out = ts.holm([0.01, math.nan, 0.03])
    assert math.isnan(out[1])
    assert out[0] == pytest.approx(0.03)  # m = 3, not 2
    assert out[2] == pytest.approx(0.06)


def test_coverage_lists_assets_without_any_forecast():
    targets = pd.DataFrame(
        {"ticker": ["SPY", "XLC"], "date": D[:2], "rvar": [0.01, 0.02], "status": ["ok", "ok"]}
    )
    a = run("a", [("SPY", D[0], 0.02)], [("XLC", D[1], "asset_not_eligible")])
    table = metrics.coverage_table([a], targets).set_index("ticker")
    assert table.loc["XLC", "forecasts"] == 0
    assert table.loc["XLC", "none_asset_not_eligible"] == 1
    assert table.loc["SPY", "evaluable"] == 1
