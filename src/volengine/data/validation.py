"""Data validation checks.

Pure functions that inspect data and report what they find. Nothing here
modifies, drops or fills a value: deciding what to do with a finding is the job
of :mod:`volengine.data.cleaning`.

Severities:

* ``error``   the row or session is unusable and has been excluded from returns.
* ``warning`` a reviewer should look at this; the data is kept.
* ``info``    expected behaviour worth recording (for example a carried T-bill rate).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Float prices from Yahoo carry rounding noise, so OHLC ordering is checked with
# a relative tolerance instead of exact comparison.
OHLC_REL_TOL = 1e-6
# A run of identical closes this long is reported as possibly stale.
STALE_RUN_SESSIONS = 3
# Largest tolerated gap between the adjustment implied by consecutive adjusted
# closes and the one implied by the recorded distribution.
ADJUSTMENT_TOL = 5e-4

ISSUE_COLUMNS = ["check", "severity", "series", "date", "detail"]


@dataclass(frozen=True)
class Issue:
    check: str
    severity: str  # "error" | "warning" | "info"
    series: str
    date: pd.Timestamp | None
    detail: str


def issues_frame(issues: Iterable[Issue]) -> pd.DataFrame:
    """Issues as a table with a stable schema, also when there are none."""
    rows = [(i.check, i.severity, i.series, i.date, i.detail) for i in issues]
    frame = pd.DataFrame(rows, columns=ISSUE_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    for column in ("check", "severity", "series", "detail"):
        frame[column] = frame[column].astype("str")
    return frame


def flag_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-level price and volume flags for a standardised OHLCV frame.

    ``close_missing``      no close.
    ``adj_close_missing``  a close but no adjusted close.
    ``close_nonpositive``  close or adjusted close at or below zero.
    ``ohlc_invalid``       the close is positive but open/high/low is missing,
                           non-positive, or violates low <= open, close <= high.
    ``volume_invalid``     volume missing or negative.
    ``volume_zero``        volume exactly zero.
    """
    o, h, low, c, a, v = (frame[k] for k in ("open", "high", "low", "close", "adj_close", "volume"))
    tol = OHLC_REL_TOL * c.abs()
    ohl_missing = o.isna() | h.isna() | low.isna()
    ohl_nonpositive = (o <= 0) | (h <= 0) | (low <= 0)
    bad_order = (h < low - tol) | (h < np.maximum(o, c) - tol) | (low > np.minimum(o, c) + tol)
    return pd.DataFrame(
        {
            "close_missing": c.isna(),
            "adj_close_missing": a.isna() & c.notna(),
            "close_nonpositive": (c <= 0) | (a <= 0),
            "ohlc_invalid": (ohl_missing | ohl_nonpositive | bad_order) & (c > 0),
            "volume_invalid": v.isna() | (v < 0),
            "volume_zero": v == 0,
        },
        index=frame.index,
    )


def find_stale_runs(
    close: pd.Series, min_run: int = STALE_RUN_SESSIONS
) -> list[tuple[pd.Timestamp, pd.Timestamp, int, float]]:
    """Runs of ``min_run`` or more consecutive sessions with an identical close.

    ``close`` is indexed by consecutive sessions, with NaN where the asset has
    no valid row. A missing session ends a run, so a run never bridges a gap.
    Returns ``(first_date, last_date, length, value)`` per run.
    """
    changed = (close != close.shift()) | close.isna()
    runs = []
    for _, group in close.groupby(changed.cumsum()):
        if len(group) >= min_run and group.notna().all():
            runs.append((group.index[0], group.index[-1], len(group), float(group.iloc[0])))
    return runs


def find_extreme_returns(log_return: pd.Series, threshold: float) -> pd.Series:
    """Log returns whose absolute value exceeds ``threshold`` (rule D7)."""
    return log_return[log_return.abs() > threshold]


def adjustment_mismatches(frame: pd.DataFrame, tol: float = ADJUSTMENT_TOL) -> pd.Series:
    """Sessions where the adjusted close disagrees with the recorded distributions.

    With ``f = adj_close / close``, a cash distribution ``D`` going ex on session
    ``t`` should give ``f[t-1] / f[t] = 1 - D[t] / close[t-1]``, and the ratio
    should be 1 on every other session. Splits do not appear because Yahoo's
    close is already split-adjusted. Returns the absolute discrepancy for each
    session where it exceeds ``tol``; only consecutive valid sessions are compared.
    """
    factor = frame["adj_close"] / frame["close"]
    implied = factor.shift(1) / factor
    paid = frame["dividends"].fillna(0.0) + frame["capital_gains"].fillna(0.0)
    expected = 1.0 - paid / frame["close"].shift(1)
    error = (implied - expected).abs()
    return error[error > tol]


def find_sessions_missing_from_master(
    calendar: pd.DatetimeIndex,
    other_dates: Mapping[str, pd.DatetimeIndex],
    min_share: float = 0.5,
) -> list[tuple[pd.Timestamp, int, int]]:
    """Dates most other assets traded on but the master calendar lacks.

    The master calendar comes from one asset, so a session missing from that
    asset's download would silently vanish for every asset. This cross-check is
    the only defence. Returns ``(date, assets_with_row, assets_listed)`` for dates
    inside the calendar's span on which at least ``min_share`` of the already
    listed other assets have a row.
    """
    if not other_dates:
        return []
    start, end = calendar[0], calendar[-1]
    candidates = pd.DatetimeIndex([])
    for dates in other_dates.values():
        candidates = candidates.union(dates[(dates >= start) & (dates <= end)])
    candidates = candidates.difference(calendar)
    found = []
    for day in candidates:
        listed = [d for d in other_dates.values() if len(d) and d[0] <= day]
        with_row = sum(day in d for d in listed)
        if listed and with_row / len(listed) >= min_share:
            found.append((day, with_row, len(listed)))
    return found


def check_final_session(
    last_present: Mapping[str, pd.Timestamp], d_end: pd.Timestamp
) -> list[Issue]:
    """Every series should have a valid row on the snapshot's last session."""
    return [
        Issue(
            "coverage_ends_early",
            "warning",
            name,
            last,
            f"last valid session is {last.date()}, snapshot ends {d_end.date()}",
        )
        for name, last in last_present.items()
        if last != d_end
    ]


def check_required_history(
    first_present: Mapping[str, pd.Timestamp],
    required: Iterable[str],
    start: pd.Timestamp,
    label: str,
) -> list[Issue]:
    """Series that must cover an experiment's whole window but start after it opens."""
    return [
        Issue(
            "coverage_starts_late",
            "warning",
            name,
            first_present[name],
            f"experiment {label} starts {start.date()} but first valid session is "
            f"{first_present[name].date()}",
        )
        for name in required
        if first_present[name] > start
    ]
