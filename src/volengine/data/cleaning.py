"""Turn raw downloads into the clean research dataset (rules D1 to D7).

Guarantees, each covered by tests:

* No price is forward-filled, back-filled or interpolated. A session an asset
  lacks is an explicit row with ``present = False`` and NaN prices.
* A return is only defined between two *consecutive* master-calendar sessions
  that both have a valid row. The return after a gap is NaN, never a
  multi-session return.
* No asset has rows before its first valid session.
* Raw values are never altered; unusable rows are excluded and reported.

The one carry-forward is the T-bill rate (rule D6), which is a prevailing rate
rather than a traded price, and every carried session is flagged.

Output schemas are documented in ``docs/DATA_CONVENTIONS.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from volengine.config import DataConfig
from volengine.data.sources import VIX_NAME
from volengine.data.validation import (
    STALE_RUN_SESSIONS,
    Issue,
    adjustment_mismatches,
    check_final_session,
    find_extreme_returns,
    find_sessions_missing_from_master,
    find_stale_runs,
    flag_rows,
    issues_frame,
)

PRICE_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
ACTION_COLUMNS = {
    "Dividends": "dividends",
    "Stock Splits": "splits",
    "Capital Gains": "capital_gains",
}
PRICES_SCHEMA = [
    "date",
    "ticker",
    "present",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "splits",
    "capital_gains",
    "adj_factor",
    "adj_open",
    "adj_high",
    "adj_low",
    "ohlc_valid",
    "log_return",
    "simple_return",
]
# A carried T-bill rate older than this many calendar days is a warning, not info.
TBILL_CARRY_WARN_DAYS = 7


class FatalDataError(ValueError):
    """The raw data cannot be cleaned without guessing. Nothing is guessed."""


@dataclass(frozen=True)
class CleanData:
    calendar: pd.DatetimeIndex  # master sessions, SPY-derived, ending at D_end
    prices: pd.DataFrame  # long panel, one row per (ticker, session in its span)
    vix: pd.DataFrame  # one row per master session
    tbill: pd.DataFrame  # one row per master session
    issues: pd.DataFrame  # every validation finding

    @property
    def d_end(self) -> pd.Timestamp:
        return self.calendar[-1]


def session_dates(index: pd.Index) -> pd.DatetimeIndex:
    """Session dates from a source's timestamps.

    Yahoo stamps each daily bar at midnight in the exchange's own time zone
    (New York for the ETFs, Chicago for VIX). The session date is that local
    calendar date, so the zone is dropped *without* converting. Converting to a
    common zone first would move Chicago's midnight to 01:00 New York time and,
    with a different target zone, could shift the date itself.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize().as_unit("ns")


def _resolve_order_and_duplicates(
    frame: pd.DataFrame, name: str, issues: list[Issue]
) -> pd.DataFrame:
    """Sort by date and drop exact duplicate rows. Conflicting duplicates are fatal."""
    if not frame.index.is_monotonic_increasing:
        inversions = int((np.diff(frame.index.asi8) < 0).sum())
        issues.append(
            Issue("date_order", "warning", name, None, f"{inversions} out-of-order rows; sorted")
        )
        frame = frame.sort_index(kind="stable")
    duplicated = frame.index.duplicated(keep=False)
    if duplicated.any():
        conflicting = []
        for day, group in frame[duplicated].groupby(level=0):
            if (group.nunique(dropna=False) <= 1).all():
                issues.append(
                    Issue(
                        "duplicate_date",
                        "warning",
                        name,
                        day,
                        f"{len(group)} identical rows; kept one",
                    )
                )
            else:
                conflicting.append(str(day.date()))
        if conflicting:
            raise FatalDataError(
                f"{name}: duplicate dates with conflicting values: {', '.join(conflicting)}"
            )
        frame = frame[~frame.index.duplicated(keep="first")]
    return frame


def standardise_ohlcv(raw: pd.DataFrame, name: str, issues: list[Issue]) -> pd.DataFrame:
    """Raw Yahoo frame to float columns with lower-case names, indexed by session date."""
    missing = [c for c in PRICE_COLUMNS if c not in raw.columns]
    if missing:
        raise FatalDataError(f"{name}: raw data lacks columns {missing}")
    frame = raw.rename(columns={**PRICE_COLUMNS, **ACTION_COLUMNS})
    for column in ACTION_COLUMNS.values():
        if column not in frame.columns:
            frame[column] = 0.0
    frame = frame[[*PRICE_COLUMNS.values(), *ACTION_COLUMNS.values()]].astype("float64")
    frame.index = session_dates(raw.index)
    frame.index.name = "date"
    return _resolve_order_and_duplicates(frame, name, issues)


def usable_rows(flags: pd.DataFrame) -> pd.Series:
    """Rows whose close and adjusted close can be used for returns."""
    return ~(flags["close_missing"] | flags["adj_close_missing"] | flags["close_nonpositive"])


def build_calendar(market: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DatetimeIndex:
    """Master calendar (rule D1): the market asset's valid sessions before ``cutoff``.

    ``cutoff`` is the download date in New York. Sessions on or after it are
    excluded because the bar for a session still in progress is incomplete.
    """
    valid = market.index[usable_rows(flag_rows(market)).to_numpy()]
    calendar = valid[valid < cutoff]
    if calendar.empty:
        raise FatalDataError("market asset has no valid session before the cutoff")
    return calendar


def compute_returns(adj_close: pd.Series) -> pd.DataFrame:
    """Log and simple returns between consecutive rows of ``adj_close``.

    ``adj_close`` must be indexed by consecutive sessions with NaN where the
    asset has no valid row. NaN then propagates on its own: the session after a
    gap has no return, because its previous session has no price.
    """
    ratio = adj_close / adj_close.shift(1)
    return pd.DataFrame({"log_return": np.log(ratio), "simple_return": ratio - 1.0})


def _report_flags(flags: pd.DataFrame, name: str, issues: list[Issue], *, volume: bool) -> None:
    checks = [
        ("close_missing", "missing_close", "error", "no close; row excluded"),
        ("adj_close_missing", "missing_adj_close", "error", "no adjusted close; row excluded"),
        ("close_nonpositive", "nonpositive_price", "error", "close <= 0; row excluded"),
        ("ohlc_invalid", "invalid_ohlc", "warning", "open/high/low unusable; adjusted OHL set NaN"),
    ]
    if volume:
        checks += [
            ("volume_invalid", "invalid_volume", "warning", "volume missing or negative; set NaN"),
            ("volume_zero", "zero_volume", "warning", "zero volume on a session with a price"),
        ]
    for column, check, severity, detail in checks:
        for day in flags.index[flags[column].to_numpy()]:
            issues.append(Issue(check, severity, name, day, detail))


def clean_asset(
    raw: pd.DataFrame,
    ticker: str,
    calendar: pd.DatetimeIndex,
    outlier_threshold: float,
    issues: list[Issue],
) -> pd.DataFrame:
    """Clean one ETF onto the master calendar. Returns rows in ``PRICES_SCHEMA``."""
    frame = standardise_ohlcv(raw, ticker, issues)
    after_end = frame.index > calendar[-1]
    if after_end.any():
        issues.append(
            Issue(
                "after_cutoff",
                "info",
                ticker,
                frame.index[after_end][0],
                f"{int(after_end.sum())} rows after the snapshot's last session; not used",
            )
        )
        frame = frame[~after_end]

    flags = flag_rows(frame)
    _report_flags(flags, ticker, issues, volume=True)
    usable = usable_rows(flags)

    off_calendar = usable & ~frame.index.isin(calendar)
    for day in frame.index[off_calendar.to_numpy()]:
        issues.append(
            Issue("off_calendar", "warning", ticker, day, "row on a non-master session; dropped")
        )
    keep = usable & ~off_calendar
    if not keep.any():
        raise FatalDataError(f"{ticker}: no valid rows on the master calendar")

    valid = frame[keep].copy()
    valid["ohlc_valid"] = ~flags.loc[keep, "ohlc_invalid"]
    valid.loc[flags.loc[keep, "volume_invalid"], "volume"] = np.nan

    # Reindexing makes absent sessions explicit as NaN rows. It creates no data.
    span = calendar[calendar >= valid.index[0]]
    out = valid.reindex(span)
    out["present"] = out["close"].notna()
    out["ohlc_valid"] = out["ohlc_valid"].eq(True)  # NaN on absent rows becomes False

    for day in span[~out["present"].to_numpy()]:
        excluded = day in frame.index
        reason = "row excluded by validation" if excluded else "no row in source"
        issues.append(Issue("missing_session", "warning", ticker, day, reason))

    out["adj_factor"] = out["adj_close"] / out["close"]
    for column in ("open", "high", "low"):
        out[f"adj_{column}"] = (out[column] * out["adj_factor"]).where(out["ohlc_valid"])
    out = out.join(compute_returns(out["adj_close"]))

    for first, last, length, value in find_stale_runs(out["close"]):
        issues.append(
            Issue(
                "stale_price",
                "warning",
                ticker,
                first,
                f"close {value:.4f} unchanged for {length} sessions to {last.date()} "
                f"(threshold {STALE_RUN_SESSIONS})",
            )
        )
    for day, value in find_extreme_returns(out["log_return"], outlier_threshold).items():
        issues.append(
            Issue(
                "extreme_return",
                "warning",
                ticker,
                day,
                f"log return {value:+.4f} exceeds {outlier_threshold:.2f} in absolute value; kept",
            )
        )
    for day, error in adjustment_mismatches(out).items():
        issues.append(
            Issue(
                "adjustment_mismatch",
                "warning",
                ticker,
                day,
                f"adjusted close disagrees with recorded distributions by {error:.5f}",
            )
        )

    out = out.rename_axis("date").reset_index()
    out["ticker"] = ticker
    return out[PRICES_SCHEMA]


def clean_vix(raw: pd.DataFrame, calendar: pd.DatetimeIndex, issues: list[Issue]) -> pd.DataFrame:
    """VIX close on the master calendar. Missing sessions stay NaN (rule D5)."""
    frame = standardise_ohlcv(raw, VIX_NAME, issues)
    frame = frame[frame.index <= calendar[-1]]
    flags = flag_rows(frame)
    _report_flags(flags, VIX_NAME, issues, volume=False)
    close = frame.loc[usable_rows(flags), "close"]
    if close.empty:
        raise FatalDataError("VIX: no valid rows")

    in_span = (close.index >= calendar[0]) & ~close.index.isin(calendar)
    for day in close.index[in_span]:
        issues.append(
            Issue("off_calendar", "info", VIX_NAME, day, "VIX row on a non-master session; dropped")
        )
    aligned = close.reindex(calendar)
    for day in calendar[(aligned.isna() & (calendar >= close.index[0])).to_numpy()]:
        issues.append(Issue("vix_missing", "warning", VIX_NAME, day, "no VIX close; left NaN"))
    return pd.DataFrame(
        {"date": calendar, "vix_close": aligned.to_numpy(), "present": aligned.notna().to_numpy()}
    )


def clean_tbill(
    raw: pd.DataFrame,
    series_id: str,
    calendar: pd.DatetimeIndex,
    day_count: int,
    issues: list[Issue],
) -> pd.DataFrame:
    """T-bill rate on the master calendar, with the daily cash return (rule S1).

    ``dtb3``          the rate FRED published for that session, percent per year
                      on a bank-discount basis; NaN if none was published.
    ``dtb3_carried``  the last rate published on or before the session (rule D6).
    ``rf_simple``     ``dtb3_carried[s-1] / 100 / day_count * calendar_days(s-1, s)``:
                      the simple return on cash over the period ending at session
                      ``s``. It uses only observations dated on or before
                      ``s-1``. FRED publishes DTB3 for a day on the next
                      business day, so this is realised accrual for P&L
                      accounting, not information available for a decision
                      at the close of ``s-1``; no forecast or weight uses it.
    """
    series = raw[series_id].astype("float64")
    series.index = session_dates(raw.index)
    series = _resolve_order_and_duplicates(series.to_frame(), series_id, issues)[series_id]

    observed = series.dropna()
    if observed.empty or observed.index[0] > calendar[0]:
        raise FatalDataError(f"{series_id}: no observation on or before the first session")
    position = observed.index.searchsorted(calendar, side="right") - 1
    carried = observed.to_numpy()[position]
    age_days = (calendar - observed.index[position]).days.to_numpy()

    published = series.reindex(calendar).to_numpy()
    is_carried = np.isnan(published)
    for day, age in zip(calendar[is_carried], age_days[is_carried], strict=True):
        severity = "warning" if age > TBILL_CARRY_WARN_DAYS else "info"
        issues.append(
            Issue(
                "tbill_carried",
                severity,
                series_id,
                day,
                f"no published rate; carried the rate from {int(age)} calendar days earlier",
            )
        )
    for day in calendar[(~is_carried) & (published < 0)]:
        issues.append(Issue("tbill_negative", "info", series_id, day, "published rate is negative"))

    previous_rate = pd.Series(carried, index=calendar).shift(1)
    days_elapsed = pd.Series(calendar, index=calendar).diff().dt.days
    return pd.DataFrame(
        {
            "date": calendar,
            "dtb3": published,
            "dtb3_carried": carried,
            "is_carried": is_carried,
            "carry_age_days": age_days,
            "rf_simple": (previous_rate / 100.0 / day_count * days_elapsed).to_numpy(),
        }
    )


def clean_all(
    raw: Mapping[str, pd.DataFrame],
    data: DataConfig,
    cutoff: pd.Timestamp,
    day_count: int,
) -> CleanData:
    """Clean every raw series into one consistent dataset.

    ``raw`` maps series name (ticker, ``"VIX"``, the T-bill series id) to the
    frame as downloaded. ``cutoff`` is the New York date of the download.
    """
    expected = {*data.tickers, VIX_NAME, data.tbill_series}
    if missing := sorted(expected - set(raw)):
        raise FatalDataError(f"raw data is missing series: {missing}")
    issues: list[Issue] = []
    for name in sorted(set(raw) - expected):
        issues.append(Issue("unexpected_series", "warning", name, None, "not in config; ignored"))

    market = standardise_ohlcv(raw[data.market_ticker], data.market_ticker, [])
    calendar = build_calendar(market, cutoff)

    weekend = calendar[calendar.day_of_week >= 5]
    for day in weekend:
        issues.append(Issue("weekend_session", "warning", data.market_ticker, day, day.day_name()))
    others = {
        t: session_dates(raw[t].index).unique().sort_values()
        for t in data.tickers
        if t != data.market_ticker
    }
    for day, with_row, listed in find_sessions_missing_from_master(calendar, others):
        issues.append(
            Issue(
                "missing_master_session",
                "warning",
                data.market_ticker,
                day,
                f"{with_row} of {listed} other assets have a row but the master calendar does not",
            )
        )

    frames = [
        clean_asset(raw[t], t, calendar, data.outlier_abs_log_return, issues) for t in data.tickers
    ]
    prices = pd.concat(frames, ignore_index=True)
    prices["ticker"] = prices["ticker"].astype("str")
    vix = clean_vix(raw[VIX_NAME], calendar, issues)
    tbill = clean_tbill(raw[data.tbill_series], data.tbill_series, calendar, day_count, issues)

    present = prices[prices["present"]]
    last_present = {**present.groupby("ticker")["date"].max().to_dict()}
    last_present[VIX_NAME] = vix.loc[vix["present"], "date"].max()
    issues += check_final_session(last_present, calendar[-1])

    return CleanData(calendar, prices, vix, tbill, issues_frame(issues))
