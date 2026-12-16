"""DM calibration study: estimator correctness, non-positivity and multi-seed size."""

import math

import numpy as np
import pytest

from volengine.validation import calibration as cal
from volengine.validation import tests_stat as ts


def direct_lrv(d, weights):
    n = len(d)
    e = d - d.mean()
    g = [e[j:] @ e[: n - j] / n for j in range(n)]
    return g[0] + 2 * sum(weights(j) * g[j] for j in range(1, n))


@pytest.fixture
def series():
    return cal.simulate("sqerr_ma4", 6, 300, np.random.default_rng(3))


def test_autocovariances_match_direct_sums(series):
    g = cal.autocovariances(series)
    e = series[0] - series[0].mean()
    for j in (0, 1, 4, 299):
        assert g[0, j] == pytest.approx(e[j:] @ e[: 300 - j] / 300, abs=1e-12)


def test_specified_estimator_reproduces_tests_stat(series):
    rej, undef, absolute = cal.dm_reject("bartlett_e2", series, cal.autocovariances(series))
    for row, r, a in zip(series, rej, absolute, strict=True):
        res = ts.diebold_mariano_legacy(row, np.zeros_like(row))
        assert a == pytest.approx(abs(res.statistic), rel=1e-10)
        assert r == (res.p_value < 0.05)
    assert not undef.any()


def test_ewc_estimator_reproduces_tests_stat(series):
    rej, undef, absolute = cal.dm_reject("ewc", series, cal.autocovariances(series))
    for row, r, a in zip(series, rej, absolute, strict=True):
        res = ts.diebold_mariano(row, np.zeros_like(row))
        assert a == pytest.approx(abs(res.statistic), rel=1e-10)
        assert r == (res.p_value < 0.05)
    assert not undef.any()


def test_rectangular_and_kernel_estimators_by_direct_sum(series):
    g = cal.autocovariances(series)
    v, df = cal.lrv("rect_h1", series, g)
    assert v[0] == pytest.approx(direct_lrv(series[0], lambda j: float(j <= 4)))
    assert df == 299
    v, _ = cal.lrv("qs_and", series, g)
    s = cal.qs_andrews_bandwidth(cal.andrews_rho(g), 300)[0]
    assert v[0] == pytest.approx(
        direct_lrv(series[0], lambda j: float(cal.qs_kernel(np.array(j / s))))
    )
    v, _ = cal.lrv("bartlett_and", series, g)
    s = cal.bartlett_andrews_bandwidth(cal.andrews_rho(g), 300)[0]
    assert v[0] == pytest.approx(direct_lrv(series[0], lambda j: max(0.0, 1 - j / s)))


def test_andrews_bandwidth_formulas_by_hand():
    rho = np.array([0.5])
    a1 = 4 * 0.25 / (0.25 * 2.25)
    assert cal.bartlett_andrews_bandwidth(rho, 1000)[0] == pytest.approx(
        1.1447 * (a1 * 1000) ** (1 / 3)
    )
    a2 = 4 * 0.25 / 0.5**4
    assert cal.qs_andrews_bandwidth(rho, 1000)[0] == pytest.approx(1.3221 * (a2 * 1000) ** (1 / 5))


def test_qs_kernel_values():
    assert cal.qs_kernel(np.array([0.0]))[0] == 1.0
    assert cal.qs_kernel(np.array([1e-4]))[0] == pytest.approx(1.0, abs=1e-6)
    # first zero of the QS kernel is at x where tan(z) = z with z = 6 pi x / 5: z ~ 4.4934
    assert cal.qs_kernel(np.array([4.4934094579 * 5 / (6 * math.pi)]))[0] == pytest.approx(
        0, abs=1e-8
    )


def test_ewc_by_direct_formula(series):
    d = series[0]
    n, b = 300, cal.ewc_b(300)
    t = np.arange(1, n + 1) - 0.5
    lam = [math.sqrt(2 / n) * np.sum(np.cos(math.pi * j * t / n) * d) for j in range(1, b + 1)]
    v, df = cal.lrv("ewc", series)
    assert v[0] == pytest.approx(np.mean(np.square(lam)))
    assert df == b == math.floor(0.4 * 300 ** (2 / 3))


def test_only_the_rectangular_estimator_can_be_non_positive():
    """An anti-persistent differential (d_t = e_t - e_{t-1}) has long-run variance 0;
    the truncated estimator goes negative while the PSD estimators stay positive."""
    rng = np.random.default_rng(0)
    e = rng.standard_normal((500, 401))
    d = e[:, 1:] - 0.98 * e[:, :-1]
    g = cal.autocovariances(d)
    rect, _ = cal.lrv("rect_h1", d, g)
    assert (rect <= 0).any()
    for name in ("bartlett_e2", "bartlett_and", "qs_and", "ewc"):
        v, _ = cal.lrv(name, d, g)
        assert (v > 0).all(), name
    rej, undef, _ = cal.dm_reject("rect_h1", d, g)
    assert undef.sum() == (rect <= 0).sum()
    assert not (rej & undef).any()  # undefined replications never reject


def test_wilson_interval():
    lo, hi = cal.wilson(500, 10_000)
    assert lo < 0.05 < hi and hi - lo == pytest.approx(
        2 * 1.96 * math.sqrt(0.05 * 0.95 / 10_000), rel=0.01
    )


def _null_rate(estimator: str, dgp: str, n: int) -> float:
    rows = cal.run(cal.Design(sizes=(n,), reps=2000), dgps=(dgp,), estimators=(estimator,))
    null = [r for r in rows if r["case"] == "null"]
    return sum(r["rejections"] for r in null) / sum(r["reps"] for r in null)


def test_ewc_meets_the_amended_criterion_on_the_confirmation_seeds():
    """Amended DM acceptance criterion (approved 2026-12-11).

    Five seeds x 2,000 replications, n in {500, 1,200, 2,000, 4,000}, the five
    selection designs: pooled size in [3%, 8%] in every cell. Uses the
    confirmation seeds, which were not used to select EWC. The held-out
    ``qlike_garch`` design is checked against the same band.
    """
    rows = cal.run(cal.CONFIRMATION, cal.CONFIRMATION_DGPS, ("ewc",))
    summary = cal.summarise(rows)
    null = summary[summary["case"] == "null"]
    assert len(null) == 24 and null["undefined"].sum() == 0
    outside = null[(null["rate"] < 0.03) | (null["rate"] > 0.08)]
    assert outside.empty, outside


def test_legacy_dm_documented_failure_pooled_over_five_seeds():
    """Legacy regression check: the original test's 8.06% at n = 500 on the
    squared-error MA(4) design over the five selection seeds (outside 3%-8%)."""
    rate = _null_rate("bartlett_e2", "sqerr_ma4", 500)
    assert rate == pytest.approx(0.0806, abs=1e-12) and rate > 0.08


def test_garch_rvar_paths_conditional_mean_matches_the_recursion():
    """``V*`` equals the five-step sum of the GARCH variance forecasts, built by iteration."""
    omega, alpha, beta = cal.QLIKE_GARCH
    rng = np.random.default_rng(4)
    v_star, rvar = cal.garch_rvar_paths(2, 50, rng)
    rng = np.random.default_rng(4)
    z = rng.standard_normal((2, 50 + cal._BURN + cal.H))
    h = np.full(2, omega / (1 - alpha - beta))
    r = np.empty_like(z)
    hs = []
    for t in range(z.shape[1]):
        r[:, t] = np.sqrt(h) * z[:, t]
        h = omega + alpha * r[:, t] ** 2 + beta * h
        hs.append(h.copy())  # hs[t] = h_{t+1}, known at the close of t
    t0 = cal._BURN
    f, total = hs[t0], 0.0
    for _ in range(5):
        total = total + f
        f = omega + (alpha + beta) * f
    assert v_star[:, 0] == pytest.approx(total)
    assert rvar[:, 0] == pytest.approx((r[:, t0 + 1 : t0 + 6] ** 2).sum(axis=1))


def test_qlike_garch_differential_has_mean_zero():
    d = cal.simulate("qlike_garch", 4000, 200, np.random.default_rng(11))
    # 800,000 draws; d is autocorrelated, so allow 20 naive standard errors.
    assert abs(d.mean()) < 20 * d.std() / math.sqrt(d.size)
