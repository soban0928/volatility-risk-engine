"""Forward target against hand-calculated values (leakage test 3)."""

import math

import numpy as np
import pandas as pd
import pytest

from volengine.features.target import (
    STATUS_BEYOND_DATA,
    STATUS_MISSING,
    STATUS_OK,
    STATUS_ZERO,
    TARGET_COLUMNS,
    build_targets,
    forward_realised_variance,
)

A, H = 252, 5
DATES = pd.bdate_range("2024-01-01", periods=8)


def targets(columns: dict[str, list[float]]) -> pd.DataFrame:
    returns = pd.DataFrame(columns, index=DATES[: len(next(iter(columns.values())))])
    rows = pd.DataFrame(
        [(d, t) for t in returns.columns for d in returns.index], columns=["date", "ticker"]
    )
    return build_targets(returns, rows, H, A)


def test_forward_variance_by_hand():
    r = np.array([0.10, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])[:, None]
    out = forward_realised_variance(r, H, A)[:, 0]
    # Origin 0 uses r_1..r_5; r_0 = 0.10 is excluded.
    assert out[0] == pytest.approx(252 / 5 * (0.0001 + 0.0004 + 0.0009 + 0.0016 + 0.0025))
    assert out[1] == pytest.approx(252 / 5 * (0.0004 + 0.0009 + 0.0016 + 0.0025 + 0.0036))
    assert np.isnan(out[2:]).all()  # the last five origins have no target


def test_return_at_origin_does_not_enter_its_target():
    base = np.array([0.10, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])[:, None]
    shocked = base.copy()
    shocked[1] = 5.0  # the return at origin 1
    assert (
        forward_realised_variance(shocked, H, A)[1, 0]
        == forward_realised_variance(base, H, A)[1, 0]
    )
    assert (
        forward_realised_variance(shocked, H, A)[0, 0]
        != forward_realised_variance(base, H, A)[0, 0]
    )


def test_target_table_values_dates_and_statuses():
    out = targets({"SPY": [0.10, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]})
    assert list(out.columns) == TARGET_COLUMNS
    first = out.iloc[0]
    expected = 252 / 5 * 0.0055
    assert first["rvar"] == pytest.approx(expected)
    assert first["rv"] == pytest.approx(math.sqrt(expected))
    assert first["log_rv"] == pytest.approx(0.5 * math.log(expected))
    assert first["target_end_date"] == DATES[5]
    assert first["status"] == STATUS_OK
    assert out["status"].tolist() == [STATUS_OK] * 3 + [STATUS_BEYOND_DATA] * 5
    assert out["target_end_date"].iloc[3:].isna().all()
    assert out["rvar"].iloc[3:].isna().all()


def test_missing_return_in_window_is_explicit_not_skipped():
    out = targets({"XLE": [0.01, 0.01, 0.01, np.nan, 0.01, 0.01, 0.01, 0.01]})
    by_date = out.set_index("date")
    # Origins 0, 1 and 2 have the missing return (row 3) inside t+1..t+5.
    for d in DATES[:3]:
        assert by_date.at[d, "status"] == STATUS_MISSING
        assert math.isnan(by_date.at[d, "rvar"])
    # The maturity date is still recorded for purging.
    assert by_date.at[DATES[0], "target_end_date"] == DATES[5]


def test_zero_variance_is_flagged_and_has_no_log_target():
    out = targets({"XLP": [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.0]})
    first = out.iloc[0]
    assert first["status"] == STATUS_ZERO
    assert first["rvar"] == 0.0
    assert math.isnan(first["log_rv"])


def test_targets_never_cross_tickers():
    """XLC starts later; its first origin must not borrow SPY's returns, and
    changing SPY must not change XLC's targets."""
    spy = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
    xlc = [np.nan, np.nan, np.nan, 0.02, 0.02, 0.02, 0.02, 0.02]
    out = targets({"SPY": spy, "XLC": xlc})
    loud = targets({"SPY": [s * 100 for s in spy], "XLC": xlc})
    mine = out[out["ticker"] == "XLC"].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, loud[loud["ticker"] == "XLC"].reset_index(drop=True))
    # Origins whose window reaches before XLC's first return are missing, never
    # filled from another column. Origin 2 (XLC's first price; its own return is
    # undefined) has a complete window 3..7. The rest run past the data end.
    assert mine["status"].tolist() == [STATUS_MISSING] * 2 + [STATUS_OK] + [STATUS_BEYOND_DATA] * 5
    assert mine.at[2, "rvar"] == pytest.approx(252 / 5 * 5 * 0.0004)


def test_rows_outside_the_returns_table_are_rejected():
    returns = pd.DataFrame({"SPY": [0.01] * 8}, index=DATES)
    with pytest.raises(ValueError):
        build_targets(returns, pd.DataFrame({"date": [DATES[0]], "ticker": ["XLK"]}), H, A)
    with pytest.raises(ValueError):
        build_targets(
            returns, pd.DataFrame({"date": [pd.Timestamp("2030-01-01")], "ticker": ["SPY"]}), H, A
        )


def test_target_changes_if_and_only_if_a_return_in_its_window_changes():
    """Specification milestone 2: perturbing r_j changes exactly the targets of
    origins j-5 .. j-1, and nothing else."""
    base = np.random.default_rng(4).normal(0, 0.01, (20, 1))
    reference = forward_realised_variance(base, H, A)[:, 0]
    for j in range(20):
        moved = base.copy()
        moved[j] += 0.05
        out = forward_realised_variance(moved, H, A)[:, 0]
        changed = {
            t
            for t in range(20)
            if not (out[t] == reference[t] or (np.isnan(out[t]) and np.isnan(reference[t])))
        }
        assert changed == {t for t in range(j - H, j) if 0 <= t < 20 - H}, j
