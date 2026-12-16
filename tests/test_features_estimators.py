"""Estimators against hand-calculated values.

Expected numbers are written out from the formulas, not produced by a second
implementation of the same code.
"""

import math

import numpy as np
import pytest

from volengine.features import estimators as est

A = 252
LN2 = math.log(2.0)


def col(*values: float) -> np.ndarray:
    return np.array(values, dtype="float64")[:, None]


def test_realised_vol_by_hand():
    out = est.realised_vol(col(0.01, -0.02, 0.03), 2, A)[:, 0]
    assert math.isnan(out[0])  # window not yet full
    assert out[1] == pytest.approx(math.sqrt(126 * (0.0001 + 0.0004)))
    assert out[2] == pytest.approx(math.sqrt(126 * (0.0004 + 0.0009)))


def test_realised_vol_has_no_mean_subtraction():
    """A constant return has zero sample variance but positive realised vol."""
    out = est.realised_vol(col(0.01, 0.01, 0.01), 3, A)[:, 0]
    assert out[2] == pytest.approx(math.sqrt(A * 0.0001))


def test_parkinson_by_hand():
    high, low = col(math.exp(0.02), math.exp(0.04)), col(1.0, 1.0)
    out = est.parkinson_vol(high, low, 1, A)[:, 0]
    assert out[0] == pytest.approx(math.sqrt(A * 0.0004 / (4 * LN2)))
    two = est.parkinson_vol(high, low, 2, A)[:, 0]
    assert two[1] == pytest.approx(math.sqrt(A * (0.0004 + 0.0016) / 2 / (4 * LN2)))


def test_garman_klass_by_hand():
    o, h, lo, c = col(1.0), col(math.exp(0.03)), col(math.exp(-0.01)), col(math.exp(0.01))
    # 0.5 * 0.04^2 - (2 ln 2 - 1) * 0.01^2
    daily = 0.5 * 0.0016 - (2 * LN2 - 1) * 0.0001
    assert est.garman_klass_vol(o, h, lo, c, 1, A)[0, 0] == pytest.approx(math.sqrt(A * daily))


def test_garman_klass_reduces_to_scaled_parkinson_when_close_equals_open():
    o = c = col(1.0, 1.0)
    h, lo = col(1.03, 1.05), col(0.99, 0.98)
    gk = est.garman_klass_vol(o, h, lo, c, 2, A)[1, 0]
    pk = est.parkinson_vol(h, lo, 2, A)[1, 0]
    # GK = sqrt(0.5 * mean ln(H/L)^2 * A), PK = sqrt(mean ln(H/L)^2 * A / (4 ln 2))
    assert gk == pytest.approx(pk * math.sqrt(0.5 * 4 * LN2))


def test_range_estimators_are_scale_invariant():
    o, h, lo, c = col(10.0, 11.0), col(10.5, 11.6), col(9.8, 10.9), col(10.2, 11.2)
    for k in (0.37, 4.0):
        assert est.parkinson_vol(h * k, lo * k, 2, A)[1, 0] == pytest.approx(
            est.parkinson_vol(h, lo, 2, A)[1, 0], rel=1e-12
        )
        assert est.garman_klass_vol(o * k, h * k, lo * k, c * k, 2, A)[1, 0] == pytest.approx(
            est.garman_klass_vol(o, h, lo, c, 2, A)[1, 0], rel=1e-12
        )


def test_downside_share_by_hand():
    out = est.downside_share(col(0.01, -0.02, 0.03, -0.01), 4)[:, 0]
    assert out[3] == pytest.approx((0.0004 + 0.0001) / (0.0001 + 0.0004 + 0.0009 + 0.0001))
    assert np.isnan(out[:3]).all()


def test_downside_share_is_missing_when_all_returns_are_zero():
    assert math.isnan(est.downside_share(col(0.0, 0.0), 2)[1, 0])


def test_drawdown_by_hand():
    out = est.drawdown(col(100.0, 110.0, 99.0, 105.0, 120.0), 3)[:, 0]
    assert np.isnan(out[:2]).all()
    assert out[2] == pytest.approx(99 / 110 - 1)
    assert out[3] == pytest.approx(105 / 110 - 1)
    assert out[4] == 0.0  # new high


def test_drawdown_high_drops_out_of_the_window():
    out = est.drawdown(col(200.0, 100.0, 100.0, 100.0), 3)[:, 0]
    assert out[2] == pytest.approx(-0.5)  # 200 is in the window
    assert out[3] == 0.0  # 200 has left it


def test_vol_of_vol_by_hand():
    """n_short = 1: ln rv = ln(sqrt A) + ln|r|, so the window std is that of ln|r|."""
    r = col(math.exp(-4), -math.exp(-5), math.exp(-4))
    out = est.vol_of_vol(r, 1, 2, A)[:, 0]
    assert math.isnan(out[0])
    # sample std of two values a, b is |a - b| / sqrt(2)
    assert out[1] == pytest.approx(1 / math.sqrt(2))
    assert out[2] == pytest.approx(1 / math.sqrt(2))


def test_vol_of_vol_needs_short_plus_long_minus_one_sessions():
    r = np.random.default_rng(0).normal(0, 0.01, (40, 1))
    out = est.vol_of_vol(r, 5, 22, A)[:, 0]
    first = int(np.flatnonzero(~np.isnan(out))[0])
    assert first == 5 + 22 - 2  # rows 0..25, i.e. 26 sessions


def test_log_relative_volume_by_hand():
    out = est.log_relative_volume(col(100.0, 200.0, 300.0, 0.0), 3)[:, 0]
    assert out[2] == pytest.approx(math.log(300 / 200))
    assert math.isnan(out[3])  # zero volume: log undefined, not -inf


def test_mean_pairwise_correlation_by_hand():
    a = np.array([0.01, -0.02, 0.015, 0.003])
    perfect = np.column_stack([a, 2 * a])
    assert est.mean_pairwise_correlation(perfect, 4)[3] == pytest.approx(1.0)
    mixed = np.column_stack([a, -a, a])
    # pairs: (a, -a) = -1, (a, a) = 1, (-a, a) = -1
    assert est.mean_pairwise_correlation(mixed, 4)[3] == pytest.approx(-1 / 3)
    assert np.isnan(est.mean_pairwise_correlation(mixed, 4)[:3]).all()


def test_mean_pairwise_correlation_is_missing_for_constant_or_missing_returns():
    a = np.array([0.01, -0.02, 0.015, 0.003])
    flat = np.column_stack([a, np.full(4, 0.001)])
    assert math.isnan(est.mean_pairwise_correlation(flat, 4)[3])
    gap = np.column_stack([a, [0.01, np.nan, 0.02, 0.01]])
    assert math.isnan(est.mean_pairwise_correlation(gap, 4)[3])


def test_cross_sectional_statistics_by_hand():
    a = np.array([[0.1, 0.2, 0.6], [0.1, np.nan, 0.3]])
    np.testing.assert_allclose(est.cross_sectional_mean(a), [0.3, np.nan])
    std = est.cross_sectional_std(a)
    assert std[0] == pytest.approx(math.sqrt(((0.2) ** 2 + 0.1**2 + 0.3**2) / 2))
    assert math.isnan(std[1])  # no partial cross-section


@pytest.mark.parametrize("fn", [est.window_sum, est.window_mean, est.window_max])
def test_windows_are_trailing_and_bounded(fn):
    """Row t depends on rows t-n+1 .. t only: not on t-n, not on t+1."""
    rng = np.random.default_rng(1)
    base = rng.normal(size=(30, 2))
    n, t = 5, 20
    reference = fn(base, n)
    for row in (t - n, t + 1):
        changed = base.copy()
        changed[row] += 1000.0
        assert fn(changed, n)[t].tolist() == reference[t].tolist()
    inside = base.copy()
    inside[t - n + 1] += 1000.0
    assert fn(inside, n)[t, 0] != reference[t, 0]
    assert np.isnan(reference[: n - 1]).all()
    assert not np.isnan(reference[n - 1 :]).any()


def test_a_missing_value_invalidates_exactly_the_windows_containing_it():
    a = np.ones((10, 1))
    a[4] = np.nan
    out = est.window_sum(a, 3)[:, 0]
    assert np.isnan(out[[0, 1, 4, 5, 6]]).all()
    assert out[[2, 3, 7, 8, 9]].tolist() == [3.0, 3.0, 3.0, 3.0, 3.0]


def test_columns_are_independent():
    a = np.column_stack([np.arange(10.0), np.full(10, np.nan)])
    out = est.realised_vol(a, 3, A)
    assert not np.isnan(out[2:, 0]).any()
    assert np.isnan(out[:, 1]).all()


def test_lag_by_hand():
    out = est.lag(col(1.0, 2.0, 3.0), 1)[:, 0]
    assert math.isnan(out[0])
    assert out[1:].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError):
        est.lag(col(1.0), 0)


def test_safe_operations_never_return_infinity():
    assert np.isnan(est.safe_log(np.array([0.0, -1.0]))).all()
    assert np.isnan(est.safe_divide(np.array([1.0, 1.0]), np.array([0.0, -2.0]))).all()


def test_invalid_window_arguments_raise():
    with pytest.raises(ValueError):
        est.window_sum(col(1.0), 0)
    with pytest.raises(ValueError):
        est.window_std(col(1.0, 2.0), 1)
    with pytest.raises(ValueError):
        est.window_sum(np.ones(3), 2)  # not 2-D
    with pytest.raises(ValueError):
        est.cross_sectional_std(np.ones((3, 1)))
    with pytest.raises(ValueError):
        est.mean_pairwise_correlation(np.ones((3, 1)), 2)
