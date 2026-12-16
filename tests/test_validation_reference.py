"""Independent numerical references for the hand-written statistics.

statsmodels and scipy are development-only dependencies used here as
references; they are not imported at runtime. Conventions compared:
Bartlett kernel ``1 - j/(L+1)``, lag ``L = hac_lag(n)`` (E2), autocovariances
divided by ``n``, no small-sample (``n/(n-k)``) correction.
"""

import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import fft, stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acovf

from volengine.models.baselines import ols
from volengine.validation import tests_stat as ts


@pytest.fixture(params=[0, 1, 2])
def mz_data(request):
    rng = np.random.default_rng(100 + request.param)
    n = [60, 1183, 4171][request.param]
    v = np.exp(rng.normal(-3.5, 0.6, n))
    # serially dependent multiplicative noise, like overlapping targets
    shocks = np.convolve(rng.chisquare(1, n + 4), np.ones(5) / 5, mode="valid")
    return v, 0.01 + 0.8 * v * shocks


def test_ols_coefficients_match_statsmodels(mz_data):
    v, y = mz_data
    x = sm.add_constant(np.column_stack([v, v**0.5, np.log(v)]))
    beta, info = ols(x, y)
    reference = sm.OLS(y, x).fit()
    np.testing.assert_allclose(beta, reference.params, rtol=1e-9, atol=1e-12)
    assert info["rank"] == np.linalg.matrix_rank(x)


def test_mincer_zarnowitz_hac_matches_statsmodels(mz_data):
    v, y = mz_data
    n = len(v)
    ours = ts.mincer_zarnowitz(y, v)
    ref = sm.OLS(y, sm.add_constant(v)).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": ts.hac_lag(n), "kernel": "bartlett", "use_correction": False},
    )
    np.testing.assert_allclose([ours.a, ours.b], ref.params, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose([ours.se_a, ours.se_b], ref.bse, rtol=1e-9)
    assert ours.r2 == pytest.approx(ref.rsquared, rel=1e-9)
    wald = ref.wald_test((np.eye(2), np.array([0.0, 1.0])), use_f=False, scalar=True)
    assert ours.wald == pytest.approx(float(wald.statistic), rel=1e-8)
    assert ours.p_value == pytest.approx(float(wald.pvalue), rel=1e-6, abs=1e-300)


def test_statsmodels_small_sample_correction_is_the_only_difference(mz_data):
    """Documented discrepancy: with ``use_correction=True`` statsmodels scales
    the covariance by ``n/(n-k)``; our convention (and its default) does not."""
    v, y = mz_data
    n = len(v)
    ours = ts.mincer_zarnowitz(y, v)
    ref = sm.OLS(y, sm.add_constant(v)).fit(
        cov_type="HAC", cov_kwds={"maxlags": ts.hac_lag(n), "use_correction": True}
    )
    np.testing.assert_allclose(ref.bse, np.array([ours.se_a, ours.se_b]) * math.sqrt(n / (n - 2)))


@pytest.mark.parametrize("n", [30, 250, 1200, 4000])
def test_long_run_variance_matches_statsmodels(n):
    rng = np.random.default_rng(n)
    d = np.convolve(rng.standard_t(4, n + 4), np.ones(5), mode="valid") + 0.3
    lag = ts.hac_lag(n)
    ref = sm.OLS(d, np.ones(n)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}
    )
    assert ts.long_run_variance(d, lag) == pytest.approx(ref.bse[0] ** 2 * n, rel=1e-10)
    # and against statsmodels' autocovariance function with the Bartlett sum written out
    gamma = acovf(d, nlag=lag, demean=True, adjusted=False, fft=False)
    w = 1 - np.arange(lag + 1) / (lag + 1)
    assert ts.long_run_variance(d, lag) == pytest.approx(gamma[0] + 2 * (w[1:] @ gamma[1:]))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_diebold_mariano_matches_an_independent_calculation(seed):
    """Reference built only from statsmodels (LRV) and scipy (t distribution)."""
    rng = np.random.default_rng(seed)
    n = [31, 500, 1183, 4171][seed]
    a = rng.chisquare(3, n)
    b = 0.9 * rng.chisquare(3, n)
    d = a - b
    lag = max(4, math.floor(4 * (n / 100) ** (2 / 9)))
    lrv = sm.OLS(d, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": lag}).bse[0] ** 2
    h = 5
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * d.mean() / math.sqrt(lrv)
    p = 2 * stats.t.sf(abs(stat), n - 1)
    res = ts.diebold_mariano_legacy(a, b)
    assert res.bandwidth == lag
    assert res.statistic == pytest.approx(stat, rel=1e-9)
    assert res.p_value == pytest.approx(p, rel=1e-7)


def test_hln_factor_by_hand():
    """HLN (1997) eq. 9 for n = 100, h = 5: sqrt((100 + 1 - 10 + 20/100)/100) = sqrt(0.912)."""
    rng = np.random.default_rng(9)
    d = rng.normal(0.2, 1, 100)
    raw = d.mean() / math.sqrt(ts.long_run_variance(d, ts.hac_lag(100)) / 100)
    legacy = ts.diebold_mariano_legacy(d, np.zeros(100))
    assert legacy.statistic == pytest.approx(raw * math.sqrt(0.912))


@pytest.mark.parametrize("n", [30, 61, 500, 1183, 4171])
def test_ewc_dm_matches_scipy_dct(n):
    """EWC projections are the orthonormal type-II DCT coefficients 1..B (scipy.fft)."""
    rng = np.random.default_rng(n)
    a, b = rng.chisquare(3, n), 0.95 * rng.chisquare(3, n)
    d = a - b
    big_b = math.floor(0.4 * n ** (2 / 3))
    lam = fft.dct(d, type=2, norm="ortho")[1 : big_b + 1]
    omega = float(lam @ lam) / big_b
    stat = math.sqrt(n) * d.mean() / math.sqrt(omega)
    res = ts.diebold_mariano(a, b)
    assert (res.method, res.bandwidth, res.df) == ("ewc", big_b, big_b)
    assert res.statistic == pytest.approx(stat, rel=1e-9)
    assert res.p_value == pytest.approx(2 * stats.t.sf(abs(stat), big_b), rel=1e-7)


def test_ewc_mincer_zarnowitz_matches_an_independent_calculation(mz_data):
    """Scores x_t e_t from statsmodels OLS, EWC by scipy DCT, F(2, B-1) from scipy."""
    y, v = mz_data
    n = len(y)
    x = sm.add_constant(v)
    fit = sm.OLS(y, x).fit()
    g = x * fit.resid[:, None]
    big_b = math.floor(0.4 * n ** (2 / 3))
    lam = fft.dct(g, type=2, norm="ortho", axis=0)[1 : big_b + 1]
    omega = lam.T @ lam / big_b
    q_inv = np.linalg.inv(x.T @ x / n)
    cov = q_inv @ omega @ q_inv / n
    delta = fit.params - np.array([0.0, 1.0])
    wald = float(delta @ np.linalg.solve(cov, delta))
    p = stats.f.sf((big_b - 1) / (2 * big_b) * wald, 2, big_b - 1)
    res = ts.mincer_zarnowitz(y, v, "ewc_f")
    assert (res.method, res.lag) == ("ewc_f", big_b)
    assert res.wald == pytest.approx(wald, rel=1e-9)
    assert res.p_value == pytest.approx(p, rel=1e-7)
    assert res.se_b == pytest.approx(math.sqrt(cov[1, 1]), rel=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_holm_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 0.08, 10)
    np.testing.assert_allclose(ts.holm(list(p)), multipletests(p, method="holm")[1])


def test_holm_with_undefined_tests_differs_from_statsmodels_by_design():
    """statsmodels cannot take NaN; dropping undefined tests shrinks m. Our
    convention keeps m = all planned tests, so adjusted values are larger."""
    p = [0.01, math.nan, 0.02]
    ours = ts.holm(p)
    dropped = multipletests([0.01, 0.02], method="holm")[1]
    assert ours[0] == pytest.approx(0.03) and dropped[0] == pytest.approx(0.02)
    assert ours[2] >= dropped[1]
