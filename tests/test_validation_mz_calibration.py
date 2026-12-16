"""Mincer-Zarnowitz calibration study (docs/robustness/MZ_CALIBRATION.md)."""

import numpy as np
import pytest

from volengine.validation import mz_calibration as mz
from volengine.validation import tests_stat as ts


@pytest.mark.parametrize("dgp", mz.DGPS)
def test_vectorised_statistics_match_tests_stat(dgp):
    v, y = mz.simulate(dgp, 3, 400, np.random.default_rng(1))
    w = mz.wald_statistics(y, v)
    p = mz.p_values(w, 400)
    for i in range(3):
        legacy = ts.mincer_zarnowitz(y[i], v[i], "bartlett")
        ewc = ts.mincer_zarnowitz(y[i], v[i], "ewc_f")
        assert w["legacy"][i] == pytest.approx(legacy.wald, rel=1e-9)
        assert p["legacy"][i] == pytest.approx(legacy.p_value, rel=1e-7, abs=1e-15)
        assert w["ewc"][i] == pytest.approx(ewc.wald, rel=1e-9)
        assert p["ewc_f"][i] == pytest.approx(ewc.p_value, rel=1e-7, abs=1e-15)


@pytest.mark.parametrize("dgp", mz.DGPS)
def test_designs_are_unbiased_forecasts(dgp):
    v, y = mz.simulate(dgp, 200, 2000, np.random.default_rng(2))
    assert (y - v).mean() / v.mean() == pytest.approx(0.0, abs=0.03)


def test_documented_results_are_reproduced():
    """Regression check on two cells of the study (n = 1,200, five seeds x 1,000).

    Both variants are oversized under the realistic GARCH design; the decision
    (MZ p-values exploratory) rests on this.
    """
    rows = mz.run(mz.Design(sizes=(1200,)), dgps=("persist_ma4", "garch_rvar"))
    s = mz.summarise(rows).set_index(["dgp", "case", "variant"])["rate"]
    assert s[("persist_ma4", "null", "legacy")] == pytest.approx(0.1202)
    assert s[("persist_ma4", "null", "ewc_f")] == pytest.approx(0.0730)
    assert s[("garch_rvar", "null", "legacy")] == pytest.approx(0.2294)
    assert s[("garch_rvar", "null", "ewc_f")] == pytest.approx(0.2180)


def test_ewc_mincer_zarnowitz_recovers_unbiased_forecasts_and_is_labelled():
    rng = np.random.default_rng(1)
    v = np.exp(rng.normal(0, 0.5, 3000))
    res = ts.mincer_zarnowitz(v + rng.normal(0, 0.3, 3000), v, "ewc_f")
    assert res.status == "ok" and res.method == "ewc_f" and res.inference == "exploratory"
    assert res.a == pytest.approx(0, abs=0.05) and res.b == pytest.approx(1, abs=0.05)
    assert res.lag == ts.ewc_basis_count(3000)
    with pytest.raises(ValueError, match="unknown method"):
        ts.mincer_zarnowitz(v, v, "nw")
