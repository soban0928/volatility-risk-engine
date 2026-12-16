"""E3 Diebold-Mariano families, Holm within families, and the milestone 5 report cuts."""

import numpy as np
import pandas as pd
import pytest

from volengine.reporting import tables
from volengine.reporting.xgb import cuts_section
from volengine.validation import metrics, tests_stat

TEN = list(tables.MODEL_ORDER)


def synthetic_losses(models, n=120, tickers=("SPY", "XLB"), seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for i, m in enumerate(models):
        for t in tickers:
            rvar = rng.lognormal(-3.5, 0.5, n)
            v = rvar * rng.lognormal(0.02 * i, 0.4, n)
            losses = metrics.point_losses(rvar, v)
            rows.append(
                pd.DataFrame(
                    {"model": m, "ticker": t, "date": dates, "rvar": rvar, "V": v, **losses}
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_e3_families_are_the_frozen_tests():
    fam = metrics.dm_families(TEN)
    assert list(fam) == ["primary", "ablation", "pooling", metrics.ALL_PAIRS]
    assert fam["primary"] == [
        ("rw", "xgb_full"),
        ("ewma", "xgb_full"),
        ("har", "xgb_full"),
        ("garch", "xgb_full"),
    ]
    assert len(fam["ablation"]) == 3 and len(fam["pooling"]) == 6
    assert len(fam[metrics.ALL_PAIRS]) == 45
    # Before XGBoost: the all-pairs diagnostic only.
    assert list(metrics.dm_families(["rw", "ewma", "har", "garch", "har_pooled"])) == [
        metrics.ALL_PAIRS
    ]
    # Robustness variants form their own family against their reference model.
    rob = metrics.dm_families([*TEN, "xgb_full_enc", "har_rolling"])
    assert rob["robustness"] == [("xgb_full", "xgb_full_enc"), ("har", "har_rolling")]


def test_holm_is_within_method_family_scope_and_loss():
    losses = synthetic_losses(TEN)
    dm = metrics.dm_table(losses, TEN, metrics.dm_families(TEN))
    groups = dm.groupby(["method", "family", "scope", "loss"])
    assert len(groups) == 2 * 4 * 3 * 2  # methods x families x (2 assets + pooled) x losses
    for (_, family, _, _), g in groups:
        expected = {"primary": 4, "ablation": 3, "pooling": 6, metrics.ALL_PAIRS: 45}[family]
        assert len(g) == expected
        assert g["p_holm"].to_numpy() == pytest.approx(
            tests_stat.holm(list(g["p_value"])), nan_ok=True
        )
    # The same pair has the same raw p-value in its E3 family and in all_pairs,
    # but a different Holm adjustment (family size 4 versus 45).
    ewc = dm[(dm["method"] == "ewc") & (dm["loss"] == "qlike") & (dm["scope"] == "pooled")]
    a = ewc[(ewc["family"] == "primary") & (ewc["model_a"] == "garch")].iloc[0]
    b = ewc[
        (ewc["family"] == metrics.ALL_PAIRS)
        & (ewc["model_a"] == "garch")
        & (ewc["model_b"] == "xgb_full")
    ].iloc[0]
    assert a["p_value"] == b["p_value"] and a["p_holm"] <= b["p_holm"]


def test_reporting_cuts_section():
    losses = synthetic_losses(["rw", "xgb_full"], n=300)
    losses["date"] = pd.bdate_range("2019-12-02", periods=300).repeat(1).tolist() * 4
    ev = type("E", (), {"losses": losses, "models": ("rw", "xgb_full")})()
    text = "\n".join(cuts_section(ev))
    assert "every fifth origin" in text and "excluding stress windows" in text
    assert "| 2020 |" in text and "| 2019 |" in text
