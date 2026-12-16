from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tests.conftest import calendar_of, fred_csv, make_raw_set, yahoo_frame
from volengine.data.cleaning import (
    PRICES_SCHEMA,
    FatalDataError,
    build_calendar,
    clean_all,
    clean_asset,
    clean_tbill,
    clean_vix,
    compute_returns,
    session_dates,
    standardise_ohlcv,
)
from volengine.data.sources import parse_fred_csv
from volengine.data.validation import Issue

T = pd.Timestamp
WEEK = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
CAL = calendar_of(WEEK)


def checks(issues: list[Issue]) -> list[str]:
    return [i.check for i in issues]


def clean(frame: pd.DataFrame, calendar: pd.DatetimeIndex = CAL, threshold: float = 0.20):
    issues: list[Issue] = []
    out = clean_asset(frame, "XLX", calendar, threshold, issues)
    return out.set_index("date"), issues


# --- session dates and time zones -------------------------------------------------


def test_session_date_is_the_local_date_in_new_york():
    index = pd.DatetimeIndex(["2024-01-02", "2024-07-01"]).tz_localize("America/New_York")
    assert list(session_dates(index)) == [T("2024-01-02"), T("2024-07-01")]


def test_session_date_is_the_local_date_in_chicago_not_a_converted_one():
    """VIX bars are stamped at Chicago midnight. Converting to UTC or to a zone
    west of Chicago before taking the date would give the wrong day."""
    index = pd.DatetimeIndex(["2024-01-02", "2024-07-01"]).tz_localize("America/Chicago")
    assert list(session_dates(index)) == [T("2024-01-02"), T("2024-07-01")]
    wrong = index.tz_convert("America/Los_Angeles").tz_localize(None).normalize()
    assert list(wrong) != list(session_dates(index))


def test_session_dates_accept_naive_timestamps_and_drop_time_of_day():
    index = pd.DatetimeIndex(["2024-01-02 16:15:00", "2024-01-03"])
    out = session_dates(index)
    assert list(out) == [T("2024-01-02"), T("2024-01-03")]
    assert out.dtype == "datetime64[ns]"


# --- ordering and duplicates ------------------------------------------------------


def test_out_of_order_rows_are_sorted_and_reported():
    frame = yahoo_frame(["2024-01-03", "2024-01-02", "2024-01-04"], [101, 100, 102])
    issues: list[Issue] = []
    out = standardise_ohlcv(frame, "XLX", issues)
    assert list(out.index) == [T("2024-01-02"), T("2024-01-03"), T("2024-01-04")]
    assert out["close"].tolist() == [100, 101, 102]
    assert checks(issues) == ["date_order"]


def test_exact_duplicate_rows_are_collapsed_and_reported():
    frame = yahoo_frame(["2024-01-02", "2024-01-03", "2024-01-03"], [100, 101, 101])
    issues: list[Issue] = []
    out = standardise_ohlcv(frame, "XLX", issues)
    assert list(out.index) == [T("2024-01-02"), T("2024-01-03")]
    assert [(i.check, i.date) for i in issues] == [("duplicate_date", T("2024-01-03"))]


def test_conflicting_duplicate_rows_are_fatal():
    """Two different prices for one date: choosing either would be a guess."""
    frame = yahoo_frame(["2024-01-02", "2024-01-03", "2024-01-03"], [100, 101, 105])
    with pytest.raises(FatalDataError, match="2024-01-03"):
        standardise_ohlcv(frame, "XLX", [])


def test_missing_required_column_is_fatal():
    frame = yahoo_frame(WEEK, [100, 101, 102, 103, 104]).drop(columns="Adj Close")
    with pytest.raises(FatalDataError, match="Adj Close"):
        standardise_ohlcv(frame, "XLX", [])


def test_absent_action_columns_default_to_zero():
    frame = yahoo_frame(WEEK, [100, 101, 102, 103, 104], capital_gains=False)
    out = standardise_ohlcv(frame, "XLX", [])
    assert (out["capital_gains"] == 0).all()


# --- master calendar --------------------------------------------------------------


def test_calendar_excludes_the_cutoff_date_and_later():
    market = standardise_ohlcv(yahoo_frame(WEEK, [100, 101, 102, 103, 104]), "SPY", [])
    calendar = build_calendar(market, T("2024-01-05"))
    assert list(calendar) == [T("2024-01-02"), T("2024-01-03"), T("2024-01-04")]


def test_calendar_excludes_sessions_where_the_market_row_is_unusable():
    market = standardise_ohlcv(yahoo_frame(WEEK, [100, np.nan, 102, 0.0, 104]), "SPY", [])
    calendar = build_calendar(market, T("2024-02-01"))
    assert list(calendar) == [T("2024-01-02"), T("2024-01-04"), T("2024-01-08")]


def test_calendar_with_no_valid_session_is_fatal():
    market = standardise_ohlcv(yahoo_frame(WEEK, [100, 101, 102, 103, 104]), "SPY", [])
    with pytest.raises(FatalDataError):
        build_calendar(market, T("2024-01-02"))


# --- returns ----------------------------------------------------------------------


def test_returns_match_hand_computed_values():
    out = compute_returns(pd.Series([100.0, 110.0, 99.0], index=CAL[:3]))
    assert math.isnan(out["simple_return"].iloc[0])
    assert out["simple_return"].iloc[1] == pytest.approx(0.10)
    assert out["simple_return"].iloc[2] == pytest.approx(-0.10)
    assert out["log_return"].iloc[1] == pytest.approx(math.log(1.10))
    assert out["log_return"].iloc[2] == pytest.approx(math.log(0.90))


def test_log_and_simple_returns_are_consistent():
    prices = pd.Series([100.0, 103.0, 97.0, 97.5, 110.0], index=CAL)
    out = compute_returns(prices).dropna()
    np.testing.assert_allclose(np.expm1(out["log_return"]), out["simple_return"])


def test_no_return_is_computed_across_a_gap():
    out = compute_returns(pd.Series([100.0, np.nan, 121.0, 133.1], index=CAL[:4]))
    assert out["simple_return"].isna().tolist() == [True, True, True, False]
    assert out["simple_return"].iloc[3] == pytest.approx(0.10)


# --- cleaning one asset -----------------------------------------------------------


def test_clean_asset_on_complete_data():
    out, issues = clean(yahoo_frame(WEEK, [100, 101, 102, 103, 104]))
    assert list(out.reset_index().columns) == PRICES_SCHEMA
    assert out["present"].all()
    assert out["ohlc_valid"].all()
    assert out["close"].tolist() == [100, 101, 102, 103, 104]
    assert out["simple_return"].iloc[1] == pytest.approx(0.01)
    assert issues == []


def test_missing_session_becomes_an_explicit_empty_row_never_a_filled_one():
    dates = [d for d in WEEK if d != "2024-01-04"]
    out, issues = clean(yahoo_frame(dates, [100, 101, 103, 104]))
    gap = out.loc[T("2024-01-04")]
    assert not gap["present"]
    assert math.isnan(gap["close"])
    assert math.isnan(gap["adj_close"])
    assert math.isnan(gap["volume"])
    assert not gap["ohlc_valid"]
    # The previous close was not carried into the gap.
    assert out["close"].tolist()[2] != 101
    assert [(i.check, i.date, i.detail) for i in issues] == [
        ("missing_session", T("2024-01-04"), "no row in source")
    ]


def test_return_after_a_gap_is_missing_not_a_two_session_return():
    dates = [d for d in WEEK if d != "2024-01-04"]
    out, _ = clean(yahoo_frame(dates, [100, 101, 103, 104]))
    assert out["log_return"].isna().tolist() == [True, False, True, True, False]
    assert out["simple_return"].loc[T("2024-01-08")] == pytest.approx(104 / 103 - 1)


def test_asset_has_no_rows_before_its_first_session():
    """Different inception dates: nothing is back-filled before an ETF exists."""
    out, issues = clean(yahoo_frame(WEEK[2:], [50, 51, 52]))
    assert list(out.index) == [T("2024-01-04"), T("2024-01-05"), T("2024-01-08")]
    assert math.isnan(out["log_return"].iloc[0])
    assert issues == []


def test_leading_invalid_rows_do_not_count_as_the_first_session():
    out, issues = clean(yahoo_frame(WEEK, [np.nan, 0.0, 50, 51, 52]))
    assert out.index[0] == T("2024-01-04")
    assert out["present"].all()
    assert sorted(checks(issues)) == ["missing_close", "nonpositive_price"]


@pytest.mark.parametrize(
    ("closes", "adj", "check"),
    [
        ([100, 0.0, 102, 103, 104], None, "nonpositive_price"),
        ([100, -3.0, 102, 103, 104], None, "nonpositive_price"),
        ([100, np.nan, 102, 103, 104], None, "missing_close"),
        ([100, 101, 102, 103, 104], [100, np.nan, 102, 103, 104], "missing_adj_close"),
        ([100, 101, 102, 103, 104], [100, 0.0, 102, 103, 104], "nonpositive_price"),
    ],
    ids=["zero", "negative", "missing", "missing-adj", "zero-adj"],
)
def test_unusable_price_row_is_excluded_and_reported_as_an_error(closes, adj, check):
    out, issues = clean(yahoo_frame(WEEK, closes, adj_close=adj))
    bad = out.loc[T("2024-01-03")]
    assert not bad["present"]
    assert math.isnan(bad["close"])
    assert out["log_return"].isna().tolist() == [True, True, True, False, False]
    found = {(i.check, i.severity, i.date) for i in issues}
    assert (check, "error", T("2024-01-03")) in found
    assert ("missing_session", "warning", T("2024-01-03")) in found
    reasons = [i.detail for i in issues if i.check == "missing_session"]
    assert reasons == ["row excluded by validation"]


def test_invalid_ohlc_keeps_the_close_but_withholds_adjusted_ohl():
    frame = yahoo_frame(WEEK, [100, 101, 102, 103, 104], high=[101, 100, 103, 104, 105])
    out, issues = clean(frame)
    bad = out.loc[T("2024-01-03")]
    assert bad["present"]
    assert not bad["ohlc_valid"]
    assert bad["close"] == 101
    assert bad["high"] == 100  # the raw value is preserved for inspection
    assert math.isnan(bad["adj_open"])
    assert math.isnan(bad["adj_high"])
    assert math.isnan(bad["adj_low"])
    assert out["log_return"].notna().sum() == 4  # close-to-close returns are unaffected
    assert [(i.check, i.severity, i.date) for i in issues] == [
        ("invalid_ohlc", "warning", T("2024-01-03"))
    ]


def test_row_on_a_non_master_session_is_dropped_and_reported():
    dates = [*WEEK[:4], "2024-01-06", WEEK[4]]  # a Saturday the market did not trade
    out, issues = clean(yahoo_frame(dates, [100, 101, 102, 103, 999, 104]))
    assert T("2024-01-06") not in out.index
    assert out["close"].tolist() == [100, 101, 102, 103, 104]
    assert [(i.check, i.date) for i in issues] == [("off_calendar", T("2024-01-06"))]


def test_rows_after_the_last_session_are_not_used():
    out, issues = clean(yahoo_frame(WEEK, [100, 101, 102, 103, 104]), calendar=CAL[:3])
    assert list(out.index) == list(CAL[:3])
    assert [(i.check, i.severity) for i in issues] == [("after_cutoff", "info")]


def test_extreme_return_is_flagged_but_kept():
    out, issues = clean(yahoo_frame(WEEK, [100, 101, 75, 76, 77]))
    assert out["log_return"].loc[T("2024-01-04")] == pytest.approx(math.log(75 / 101))
    assert [(i.check, i.date) for i in issues] == [("extreme_return", T("2024-01-04"))]


def test_stale_price_is_flagged_but_kept():
    out, issues = clean(yahoo_frame(WEEK, [100, 101, 101, 101, 102]))
    assert out["close"].tolist() == [100, 101, 101, 101, 102]
    assert [(i.check, i.date) for i in issues] == [("stale_price", T("2024-01-03"))]


def test_zero_and_negative_volume():
    frame = yahoo_frame(WEEK, [100, 101, 102, 103, 104], volume=[1e6, 0, -5, 1e6, 1e6])
    out, issues = clean(frame)
    assert out["volume"].iloc[1] == 0
    assert math.isnan(out["volume"].iloc[2])
    assert out["present"].all()
    assert sorted(checks(issues)) == ["invalid_volume", "zero_volume"]


def test_asset_with_no_valid_rows_is_fatal():
    with pytest.raises(FatalDataError, match="no valid rows"):
        clean(yahoo_frame(WEEK, [np.nan] * 5))


# --- corporate actions ------------------------------------------------------------


def test_dividend_adjusted_return_matches_hand_computation():
    """Close 100, 100, then ex-dividend 1.00 with the price falling to 99, then 99.99.

    Yahoo scales earlier adjusted closes by 1 - 1/100 = 0.99. The total return on
    the ex-date is (99 + 1) / 100 - 1 = 0, not the -1% the raw close shows.
    """
    frame = yahoo_frame(
        WEEK[:4],
        close=[100.0, 100.0, 99.0, 99.99],
        adj_close=[99.0, 99.0, 99.0, 99.99],
        dividends=[0, 0, 1.0, 0],
    )
    out, issues = clean(frame, calendar=CAL[:4])
    assert out["simple_return"].iloc[1] == pytest.approx(0.0)
    assert out["simple_return"].iloc[2] == pytest.approx(0.0, abs=1e-12)
    assert out["simple_return"].iloc[3] == pytest.approx(0.01)
    assert out["adj_factor"].tolist() == pytest.approx([0.99, 0.99, 1.0, 1.0])
    unadjusted = out["close"].iloc[2] / out["close"].iloc[1] - 1
    assert unadjusted == pytest.approx(-0.01)  # what using the raw close would have given
    assert issues == []


def test_split_adjusted_return_matches_hand_computation():
    """A 2-for-1 split: Yahoo reports earlier closes already halved (200 -> 100).

    The return across the split date must be the economic one (+1%), with no
    spurious -50%.
    """
    frame = yahoo_frame(
        WEEK[:4],
        close=[100.0, 100.0, 101.0, 102.01],
        splits=[0, 0, 2.0, 0],
    )
    out, issues = clean(frame, calendar=CAL[:4])
    assert out["simple_return"].iloc[2] == pytest.approx(0.01)
    assert out["simple_return"].iloc[3] == pytest.approx(0.01)
    assert out["splits"].iloc[2] == 2.0
    assert issues == []


def test_ohlc_is_scaled_by_the_same_factor_as_the_close():
    frame = yahoo_frame(
        WEEK[:3],
        close=[100.0, 100.0, 99.0],
        adj_close=[99.0, 99.0, 99.0],
        open_=[99.5, 100.5, 99.0],
        high=[101.0, 102.0, 99.5],
        low=[99.0, 99.5, 98.0],
        dividends=[0, 0, 1.0],
    )
    out, _ = clean(frame, calendar=CAL[:3])
    assert out["adj_open"].tolist() == pytest.approx([99.5 * 0.99, 100.5 * 0.99, 99.0])
    assert out["adj_high"].tolist() == pytest.approx([101.0 * 0.99, 102.0 * 0.99, 99.5])
    assert out["adj_low"].tolist() == pytest.approx([99.0 * 0.99, 99.5 * 0.99, 98.0])
    # Ratios within a bar are unchanged, which is what range estimators rely on.
    np.testing.assert_allclose(out["adj_high"] / out["adj_low"], out["high"] / out["low"])
    np.testing.assert_allclose(out["adj_close"] / out["adj_open"], out["close"] / out["open"])


def test_adjustment_that_disagrees_with_recorded_dividends_is_reported():
    frame = yahoo_frame(WEEK[:4], close=[100, 100, 99, 99], adj_close=[95, 95, 99, 99])
    _, issues = clean(frame, calendar=CAL[:4])
    assert ("adjustment_mismatch", T("2024-01-04")) in [(i.check, i.date) for i in issues]


# --- VIX --------------------------------------------------------------------------


def vix_frame(dates, values):
    return yahoo_frame(dates, values, volume=0, tz="America/Chicago", capital_gains=False)


def test_vix_in_chicago_time_aligns_to_the_new_york_calendar_by_session_date():
    issues: list[Issue] = []
    out = clean_vix(vix_frame(WEEK, [13, 14, 15, 16, 17]), CAL, issues)
    assert list(out["date"]) == list(CAL)
    assert out["vix_close"].tolist() == [13, 14, 15, 16, 17]
    assert out["present"].all()
    assert issues == []


def test_missing_vix_session_stays_missing():
    dates = [d for d in WEEK if d != "2024-01-04"]
    issues: list[Issue] = []
    out = clean_vix(vix_frame(dates, [13, 14, 16, 17]), CAL, issues).set_index("date")
    assert math.isnan(out["vix_close"].loc[T("2024-01-04")])
    assert not out["present"].loc[T("2024-01-04")]
    assert out["vix_close"].loc[T("2024-01-05")] == 16
    assert [(i.check, i.date) for i in issues] == [("vix_missing", T("2024-01-04"))]


def test_vix_row_on_a_market_holiday_is_dropped_and_recorded():
    dates = [*WEEK[:4], "2024-01-06", WEEK[4]]
    issues: list[Issue] = []
    out = clean_vix(vix_frame(dates, [13, 14, 15, 16, 99, 17]), CAL, issues)
    assert out["vix_close"].tolist() == [13, 14, 15, 16, 17]
    assert [(i.check, i.severity, i.date) for i in issues] == [
        ("off_calendar", "info", T("2024-01-06"))
    ]


def test_vix_zero_volume_is_not_reported():
    issues: list[Issue] = []
    clean_vix(vix_frame(WEEK, [13, 14, 15, 16, 17]), CAL, issues)
    assert "zero_volume" not in checks(issues)


def test_sessions_before_vix_history_are_nan_without_a_warning():
    issues: list[Issue] = []
    out = clean_vix(vix_frame(WEEK[2:], [15, 16, 17]), CAL, issues)
    assert out["present"].tolist() == [False, False, True, True, True]
    assert issues == []


# --- T-bill rate ------------------------------------------------------------------


def tbill(dates, values, calendar=CAL, day_count=360):
    raw = parse_fred_csv(fred_csv(pd.DatetimeIndex(pd.to_datetime(dates)), values), "DTB3")
    issues: list[Issue] = []
    out = clean_tbill(raw, "DTB3", calendar, day_count, issues).set_index("date")
    return out, issues


TBILL_DATES = ["2023-12-29", *WEEK]


def test_cash_return_uses_the_previous_sessions_rate_and_calendar_days():
    """rf_s = DTB3_{s-1} / 100 / 360 * calendar days from s-1 to s (rule S1)."""
    out, issues = tbill(TBILL_DATES, [3.60, 3.60, 7.20, 3.60, 1.80, 5.40])
    assert math.isnan(out["rf_simple"].iloc[0])  # no previous session in the calendar
    assert out["rf_simple"].loc[T("2024-01-03")] == pytest.approx(0.036 / 360 * 1)
    assert out["rf_simple"].loc[T("2024-01-04")] == pytest.approx(0.072 / 360 * 1)
    assert out["rf_simple"].loc[T("2024-01-05")] == pytest.approx(0.036 / 360 * 1)
    # Friday to Monday: three calendar days of interest at Friday's rate.
    assert out["rf_simple"].loc[T("2024-01-08")] == pytest.approx(0.018 / 360 * 3)
    assert issues == []


def test_cash_return_does_not_use_the_same_days_rate():
    base, _ = tbill(TBILL_DATES, [3.60, 3.60, 7.20, 3.60, 1.80, 5.40])
    changed, _ = tbill(TBILL_DATES, [3.60, 3.60, 7.20, 3.60, 1.80, 9.99])
    assert changed["rf_simple"].equals(base["rf_simple"])


def test_day_count_is_configurable():
    out, _ = tbill(TBILL_DATES, [3.65] * 6, day_count=365)
    assert out["rf_simple"].loc[T("2024-01-03")] == pytest.approx(0.0001)


def test_unpublished_rate_is_carried_and_flagged():
    out, issues = tbill(TBILL_DATES, [3.60, 3.60, np.nan, 3.00, 3.00, 3.00])
    day = out.loc[T("2024-01-03")]
    assert math.isnan(day["dtb3"])  # what FRED published is kept as is
    assert day["dtb3_carried"] == 3.60
    assert day["is_carried"]
    assert day["carry_age_days"] == 1
    assert out["rf_simple"].loc[T("2024-01-04")] == pytest.approx(0.036 / 360)
    assert not out["is_carried"].drop(T("2024-01-03")).any()
    assert [(i.check, i.severity, i.date) for i in issues] == [
        ("tbill_carried", "info", T("2024-01-03"))
    ]


def test_session_absent_from_fred_is_carried_like_a_blank():
    out, _ = tbill(
        ["2023-12-29", "2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08"], [3.6] * 5
    )
    assert out["is_carried"].loc[T("2024-01-03")]
    assert out["dtb3_carried"].loc[T("2024-01-03")] == 3.6


def test_long_carry_is_a_warning():
    out, issues = tbill(["2023-12-20", "2024-01-08"], [3.6, 3.6], calendar=CAL)
    assert out["carry_age_days"].loc[T("2024-01-05")] == 16
    assert {i.severity for i in issues} == {"warning"}


def test_tbill_without_an_observation_before_the_first_session_is_fatal():
    with pytest.raises(FatalDataError):
        tbill(["2024-01-04", "2024-01-05"], [3.6, 3.6])


def test_negative_rate_is_kept_and_noted():
    out, issues = tbill(TBILL_DATES, [0.01, -0.02, 0.01, 0.01, 0.01, 0.01])
    assert out["dtb3"].loc[T("2024-01-02")] == -0.02
    assert checks(issues) == ["tbill_negative"]


# --- the whole dataset ------------------------------------------------------------


def test_clean_all_on_a_complete_synthetic_dataset(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    data = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    assert data.d_end == T("2026-06-30")
    assert set(data.prices["ticker"]) == set(cfg_a.data.tickers)
    assert data.prices["present"].all()
    assert list(data.vix["date"]) == list(data.calendar)
    assert list(data.tbill["date"]) == list(data.calendar)
    first = data.prices.groupby("ticker")["date"].min()
    assert first["XLC"] == T("2018-06-19")
    assert first["XLRE"] == T("2015-10-08")
    assert first["SPY"] == T("2010-01-04")
    assert set(data.issues["severity"]) <= {"info"}  # only carried T-bill days


def test_clean_all_requires_every_configured_series(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    del raw["XLC"]
    with pytest.raises(FatalDataError, match="XLC"):
        clean_all(raw, cfg_a.data, T("2026-07-01"), 360)


def test_clean_all_reports_an_unexpected_series(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    raw["QQQ"] = raw["SPY"]
    data = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    assert "QQQ" not in set(data.prices["ticker"])
    assert list(data.issues.loc[data.issues["check"] == "unexpected_series", "series"]) == ["QQQ"]


def test_clean_all_reports_a_session_missing_from_the_master_calendar(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    lost = pd.Timestamp("2020-03-16", tz="America/New_York")
    raw["SPY"] = raw["SPY"].drop(index=lost)
    data = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    assert T("2020-03-16") not in data.calendar
    found = data.issues[data.issues["check"] == "missing_master_session"]
    assert list(found["date"]) == [T("2020-03-16")]
    assert (data.issues["check"] == "off_calendar").sum() >= 10  # every other asset's row


def test_clean_all_reports_a_ticker_that_stops_early(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    raw["XLE"] = raw["XLE"].iloc[:-3]
    data = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    early = data.issues[data.issues["check"] == "coverage_ends_early"]
    assert list(early["series"]) == ["XLE"]
    assert (data.issues["check"] == "missing_session").sum() == 3


def test_cleaning_is_deterministic(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    first = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    second = clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    pd.testing.assert_frame_equal(first.prices, second.prices)
    pd.testing.assert_frame_equal(first.issues, second.issues)


def test_cleaning_does_not_modify_the_raw_frames(cfg_a):
    raw = {name: s.frame for name, s in make_raw_set(cfg_a).items()}
    before = {name: frame.copy() for name, frame in raw.items()}
    clean_all(raw, cfg_a.data, T("2026-07-01"), 360)
    for name, frame in raw.items():
        pd.testing.assert_frame_equal(frame, before[name])


# --- review checks before milestone 2 ---------------------------------------------
# T-bill information timing: the carry uses only observations dated on or before
# the session, and the cash return for session s uses only observations dated on
# or before s-1. (DTB3 for day d is published by the Fed on the next business
# day; rf_simple is realised cash accrual, never an input to a forecast or a
# weight, so that publication lag cannot leak into a decision.)


def test_carried_rate_never_uses_a_later_observation():
    """A blank day takes the rate from before the gap, never the one after it."""
    out, _ = tbill(TBILL_DATES, [3.60, 3.60, np.nan, np.nan, 9.99, 9.99])
    assert out["dtb3_carried"].loc[T("2024-01-03")] == 3.60
    assert out["dtb3_carried"].loc[T("2024-01-04")] == 3.60
    assert out["dtb3_carried"].loc[T("2024-01-05")] == 9.99


@pytest.mark.parametrize("changed", ["2024-01-04", "2024-01-05", "2024-01-08"])
def test_changing_a_rate_affects_nothing_dated_before_it(changed):
    """Truncation-style check: cash returns up to session s depend only on rates
    dated before s, and carried rates up to s only on rates dated up to s."""
    values = [3.60, 3.60, 7.20, 3.60, 1.80, 5.40]
    base, _ = tbill(TBILL_DATES, values)
    altered = list(values)
    altered[TBILL_DATES.index(changed)] = 0.42
    moved, _ = tbill(TBILL_DATES, altered)
    day = T(changed)
    before = base.index < day
    pd.testing.assert_frame_equal(moved[before], base[before])
    assert moved["rf_simple"].loc[day] == base["rf_simple"].loc[day]  # uses s-1 only
    assert moved["dtb3_carried"].loc[day] == 0.42


# Adjusted OHLC under purely multiplicative retrospective adjustments. Yahoo
# rescales the adjusted history when it books a new distribution, and splits
# rescale every earlier price. Returns and within-bar ratios must not move.


def _bars(scale_all: float = 1.0, scale_adj: float = 1.0) -> pd.DataFrame:
    close = np.array([100.0, 101.5, 99.8, 102.3, 103.0])
    adj = close * 0.97
    return yahoo_frame(
        WEEK,
        close * scale_all,
        adj_close=adj * scale_all * scale_adj,
        open_=np.array([99.5, 100.9, 101.0, 100.1, 102.8]) * scale_all,
        high=np.array([101.0, 102.0, 101.6, 102.9, 103.9]) * scale_all,
        low=np.array([98.9, 100.2, 99.1, 99.9, 102.1]) * scale_all,
    )


@pytest.mark.parametrize(
    ("scale_all", "scale_adj"),
    [(1.0, 0.93), (1.0, 1.31), (0.5, 1.0), (3.0, 0.9)],
    ids=["dividend-rescale-down", "dividend-rescale-up", "split-2-for-1", "split-and-dividend"],
)
def test_returns_and_bar_ratios_are_invariant_to_multiplicative_rescaling(scale_all, scale_adj):
    base, _ = clean(_bars())
    scaled, issues = clean(_bars(scale_all, scale_adj))
    assert issues == []
    for column in ("log_return", "simple_return"):
        np.testing.assert_allclose(scaled[column], base[column], rtol=1e-12, atol=1e-15)
    factor = scale_all * scale_adj
    for column in ("adj_open", "adj_high", "adj_low", "adj_close"):
        np.testing.assert_allclose(scaled[column], base[column] * factor, rtol=1e-12)
    for num, den in (("adj_high", "adj_low"), ("adj_close", "adj_open"), ("adj_high", "adj_close")):
        np.testing.assert_allclose(scaled[num] / scaled[den], base[num] / base[den], rtol=1e-12)
    # Overnight ratios across sessions are invariant too.
    np.testing.assert_allclose(
        scaled["adj_open"] / scaled["adj_close"].shift(1),
        base["adj_open"] / base["adj_close"].shift(1),
        rtol=1e-12,
    )


def test_partial_rescaling_changes_only_the_return_across_the_ex_date():
    """Not appropriate for invariance: a new dividend rescales only earlier history.

    The total return across the ex-date must change (that is the dividend);
    every other return must not.
    """
    base, _ = clean(_bars())
    frame = _bars()
    frame.iloc[:3, frame.columns.get_loc("Adj Close")] *= 0.99  # ex-date is the 4th session
    changed, _ = clean(frame)
    diff = (changed["log_return"] - base["log_return"]).abs()
    assert diff.iloc[3] == pytest.approx(-math.log(0.99))
    assert (diff.drop(index=changed.index[3]).dropna() < 1e-12).all()
