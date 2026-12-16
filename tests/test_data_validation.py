from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import calendar_of
from volengine.data.validation import (
    ISSUE_COLUMNS,
    Issue,
    adjustment_mismatches,
    check_final_session,
    check_required_history,
    find_extreme_returns,
    find_sessions_missing_from_master,
    find_stale_runs,
    flag_rows,
    issues_frame,
)

T = pd.Timestamp


def ohlcv(**overrides: float) -> pd.DataFrame:
    """One valid bar, with any field overridden."""
    bar = {
        "open": 100.0,
        "high": 102.0,
        "low": 99.0,
        "close": 101.0,
        "adj_close": 95.0,
        "volume": 5e6,
    }
    bar.update(overrides)
    return pd.DataFrame([bar], index=calendar_of(["2024-01-02"]))


def flags_of(**overrides: float) -> dict[str, bool]:
    return flag_rows(ohlcv(**overrides)).iloc[0].to_dict()


# --- row flags --------------------------------------------------------------------


def test_valid_bar_raises_no_flags():
    assert not any(flags_of().values())


@pytest.mark.parametrize(
    ("overrides", "flag"),
    [
        ({"close": np.nan}, "close_missing"),
        ({"adj_close": np.nan}, "adj_close_missing"),
        ({"close": 0.0}, "close_nonpositive"),
        ({"close": -5.0}, "close_nonpositive"),
        ({"adj_close": 0.0}, "close_nonpositive"),
        ({"volume": np.nan}, "volume_invalid"),
        ({"volume": -1.0}, "volume_invalid"),
        ({"volume": 0.0}, "volume_zero"),
    ],
)
def test_price_and_volume_flags(overrides, flag):
    assert flags_of(**overrides)[flag]


@pytest.mark.parametrize(
    "overrides",
    [
        {"high": 100.5},  # high below close
        {"high": 98.0},  # high below low
        {"low": 100.5},  # low above open
        {"low": 101.5},  # low above close
        {"open": 103.0},  # open above high
        {"open": 98.0},  # open below low
        {"open": np.nan},
        {"high": np.nan},
        {"low": 0.0},
        {"open": -1.0},
    ],
)
def test_invalid_ohlc_relationships_are_flagged(overrides):
    flags = flags_of(**overrides)
    assert flags["ohlc_invalid"]
    assert not flags["close_missing"]
    assert not flags["close_nonpositive"]


def test_ohlc_check_tolerates_float_rounding_but_not_real_violations():
    assert not flags_of(high=101.0 - 1e-9)["ohlc_invalid"]  # rounding noise below the close
    assert flags_of(high=101.0 - 1e-3)["ohlc_invalid"]


def test_flat_bar_is_valid():
    """Early VIX bars have open = high = low = close."""
    assert not flags_of(open=17.24, high=17.24, low=17.24, close=17.24)["ohlc_invalid"]


def test_missing_close_is_not_also_reported_as_invalid_ohlc():
    flags = flags_of(close=np.nan)
    assert flags["close_missing"]
    assert not flags["ohlc_invalid"]
    assert not flags["adj_close_missing"]


# --- stale prices -----------------------------------------------------------------


def series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)))


def test_stale_run_of_three_is_found():
    close = series([10, 11, 11, 11, 12])
    runs = find_stale_runs(close, min_run=3)
    assert runs == [(close.index[1], close.index[3], 3, 11.0)]


def test_run_of_two_is_not_stale():
    assert find_stale_runs(series([10, 11, 11, 12]), min_run=3) == []


def test_missing_session_breaks_a_stale_run():
    """11, 11, <gap>, 11 is two short runs, not one run of three."""
    assert find_stale_runs(series([10, 11, 11, np.nan, 11, 12]), min_run=3) == []


def test_multiple_stale_runs_and_run_at_the_end():
    close = series([5, 5, 5, 6, 7, 7, 7, 7])
    runs = find_stale_runs(close, min_run=3)
    assert [(length, value) for _, _, length, value in runs] == [(3, 5.0), (4, 7.0)]


def test_consecutive_missing_sessions_are_not_a_stale_run():
    assert find_stale_runs(series([10, np.nan, np.nan, np.nan, 11]), min_run=3) == []


# --- extreme returns --------------------------------------------------------------


def test_extreme_returns_use_absolute_value_and_strict_threshold():
    returns = series([0.01, -0.25, 0.20, 0.21, np.nan])
    found = find_extreme_returns(returns, 0.20)
    assert found.tolist() == [-0.25, 0.21]


# --- adjustment consistency -------------------------------------------------------


def adjusted(close, adj_close, dividends, capital_gains=None) -> pd.DataFrame:
    n = len(close)
    return pd.DataFrame(
        {
            "close": close,
            "adj_close": adj_close,
            "dividends": dividends,
            "capital_gains": capital_gains or [0.0] * n,
        },
        index=pd.bdate_range("2024-01-01", periods=n),
        dtype=float,
    )


def test_consistent_dividend_adjustment_passes():
    # 1.00 dividend goes ex on day 3 after a close of 100: earlier factor is 0.99.
    frame = adjusted([100, 100, 99, 99], [99, 99, 99, 99], [0, 0, 1.0, 0])
    assert adjustment_mismatches(frame).empty


def test_capital_gain_distribution_counts_as_a_distribution():
    frame = adjusted([100, 100, 98], [98, 98, 98], [0, 0, 1.0], [0, 0, 1.0])
    assert adjustment_mismatches(frame).empty


def test_adjustment_without_a_recorded_dividend_is_flagged():
    frame = adjusted([100, 100, 99, 99], [99, 99, 99, 99], [0, 0, 0, 0])
    found = adjustment_mismatches(frame)
    assert list(found.index) == [frame.index[2]]
    assert found.iloc[0] == pytest.approx(0.01)


def test_recorded_dividend_without_adjustment_is_flagged():
    frame = adjusted([100, 100, 99, 99], [100, 100, 99, 99], [0, 0, 1.0, 0])
    assert list(adjustment_mismatches(frame).index) == [frame.index[2]]


def test_adjustment_check_skips_pairs_spanning_a_gap():
    frame = adjusted([100, np.nan, 99, 99], [50, np.nan, 99, 99], [0, 0, 0, 0])
    assert adjustment_mismatches(frame).empty


# --- calendar and coverage --------------------------------------------------------


def test_session_missing_from_master_is_detected():
    master = calendar_of(["2024-01-02", "2024-01-04", "2024-01-05"])
    full = calendar_of(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    found = find_sessions_missing_from_master(master, {"XLB": full, "XLE": full, "XLF": master})
    assert found == [(T("2024-01-03"), 2, 3)]


def test_isolated_extra_row_is_not_treated_as_a_master_gap():
    master = calendar_of(["2024-01-02", "2024-01-04"])
    odd = calendar_of(["2024-01-02", "2024-01-03", "2024-01-04"])
    found = find_sessions_missing_from_master(master, {"XLB": odd, "XLE": master, "XLF": master})
    assert found == []


def test_assets_not_yet_listed_do_not_dilute_the_share():
    master = calendar_of(["2024-01-02", "2024-01-04", "2024-01-08"])
    old = calendar_of(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-08"])
    late = calendar_of(["2024-01-08"])
    found = find_sessions_missing_from_master(master, {"XLB": old, "XLC": late})
    assert found == [(T("2024-01-03"), 1, 1)]


def test_dates_outside_the_master_span_are_ignored():
    master = calendar_of(["2024-01-03", "2024-01-04"])
    wider = calendar_of(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    assert find_sessions_missing_from_master(master, {"XLB": wider}) == []


def test_series_that_stops_before_the_last_session_is_reported():
    issues = check_final_session({"SPY": T("2024-01-05"), "XLC": T("2024-01-03")}, T("2024-01-05"))
    assert [(i.check, i.series, i.date) for i in issues] == [
        ("coverage_ends_early", "XLC", T("2024-01-03"))
    ]


def test_required_series_starting_after_the_window_opens_is_reported():
    first = {"SPY": T("2005-01-03"), "XLB": T("2005-01-03"), "XLE": T("2006-02-01")}
    issues = check_required_history(first, ["SPY", "XLB", "XLE"], T("2005-01-03"), "B")
    assert [(i.check, i.series) for i in issues] == [("coverage_starts_late", "XLE")]
    assert "experiment B" in issues[0].detail


# --- issue table ------------------------------------------------------------------


def test_issues_frame_has_stable_schema_even_when_empty():
    empty = issues_frame([])
    assert list(empty.columns) == ISSUE_COLUMNS
    assert empty["date"].dtype == "datetime64[ns]"
    one = issues_frame(
        [Issue("x", "warning", "SPY", None, "d"), Issue("y", "info", "SPY", T("2024-01-02"), "e")]
    )
    assert one.dtypes.to_dict() == empty.dtypes.to_dict()
    assert one["date"].isna().tolist() == [True, False]
