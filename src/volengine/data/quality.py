"""Data quality report for a snapshot.

Written for someone reviewing the research dataset independently: what was
downloaded, from where, how complete it is, what the validation checks found,
and what the known limitations are. Every number is computed from the clean
data in the snapshot; nothing is typed in by hand.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from volengine.data.cleaning import CleanData

MAX_DETAIL_ROWS = 25
MAX_MISSING_ROWS = 100


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return ""
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if isinstance(value, bool | np.bool_):
        return "yes" if value else "no"
    if isinstance(value, int | np.integer):
        return f"{int(value):,}"
    if isinstance(value, float | np.floating):
        return f"{value:,.4f}"
    return str(value).replace("|", "\\|")


def md_table(frame: pd.DataFrame) -> str:
    """A GitHub-flavoured Markdown table. Returns ``_None._`` for an empty frame."""
    if frame.empty:
        return "_None._"
    lines = [
        "| " + " | ".join(str(c) for c in frame.columns) + " |",
        "|" + "|".join("---" for _ in frame.columns) + "|",
    ]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def coverage_table(clean: CleanData) -> pd.DataFrame:
    """Per ticker: span, completeness and row-level flags."""
    issues = clean.issues
    extreme = issues[issues["check"] == "extreme_return"].groupby("series").size()
    rows = []
    for ticker, group in clean.prices.groupby("ticker", sort=False):
        present = group[group["present"]]
        rows.append(
            {
                "ticker": ticker,
                "first": present["date"].min(),
                "last": present["date"].max(),
                "sessions_in_span": len(group),
                "present": len(present),
                "missing": len(group) - len(present),
                "missing_pct": 100.0 * (len(group) - len(present)) / len(group),
                "invalid_ohlc": int((~present["ohlc_valid"]).sum()),
                "zero_volume": int((present["volume"] == 0).sum()),
                "extreme_returns": int(extreme.get(ticker, 0)),
                "dividends": int((present["dividends"] > 0).sum()),
                "splits": int((present["splits"] != 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def window_coverage_table(
    clean: CleanData, start: pd.Timestamp, holdout_start: pd.Timestamp
) -> pd.DataFrame:
    """Per ticker: valid rows inside one experiment's development and holdout windows."""
    prices = clean.prices[clean.prices["date"] >= start]
    calendar = clean.calendar[clean.calendar >= start]
    dev_sessions = int((calendar < holdout_start).sum())
    rows = []
    for ticker, group in prices.groupby("ticker", sort=False):
        present = group[group["present"]]
        dev = int((present["date"] < holdout_start).sum())
        rows.append(
            {
                "ticker": ticker,
                "first_in_window": present["date"].min(),
                "development_rows": dev,
                "development_pct_of_sessions": 100.0 * dev / dev_sessions,
                "holdout_rows": len(present) - dev,
                "missing_in_window": len(group) - len(present),
            }
        )
    return pd.DataFrame(rows)


def missing_table(clean: CleanData) -> pd.DataFrame:
    """Every (date, ticker) inside a ticker's span that has no valid row."""
    issues = clean.issues
    missing = issues[issues["check"].isin(["missing_session", "vix_missing"])]
    return (
        missing[["date", "series", "detail"]]
        .rename(columns={"series": "ticker", "detail": "reason"})
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )


def missing_by_year(missing: pd.DataFrame) -> pd.DataFrame:
    """Count of missing sessions by calendar year (rows) and ticker (columns)."""
    if missing.empty:
        return missing
    table = (
        missing.assign(year=missing["date"].dt.year)
        .pivot_table(index="year", columns="ticker", values="date", aggfunc="count", fill_value=0)
        .astype(int)
    )
    table.columns.name = None
    return table.reset_index()


def issue_counts(issues: pd.DataFrame) -> pd.DataFrame:
    if issues.empty:
        return issues
    counts = issues.groupby(["severity", "check", "series"]).size().rename("count").reset_index()
    order = {"error": 0, "warning": 1, "info": 2}
    return (
        counts.assign(rank=counts["severity"].map(order))
        .sort_values(["rank", "check", "series"])
        .drop(columns="rank")
        .reset_index(drop=True)
    )


def summary_statistics(clean: CleanData, annualisation: int) -> pd.DataFrame:
    """Per ticker: distribution of daily log returns and basic price and volume facts."""
    rows = []
    for ticker, group in clean.prices.groupby("ticker", sort=False):
        present = group[group["present"]]
        returns = group.set_index("date")["log_return"].dropna()
        rows.append(
            {
                "ticker": ticker,
                "returns": len(returns),
                "ann_mean_log_return": returns.mean() * annualisation,
                "ann_volatility": returns.std() * np.sqrt(annualisation),
                "min_log_return": returns.min(),
                "min_date": returns.idxmin(),
                "max_log_return": returns.max(),
                "max_date": returns.idxmax(),
                "skewness": returns.skew(),
                "excess_kurtosis": returns.kurt(),
                "first_adj_close": present["adj_close"].iloc[0],
                "last_adj_close": present["adj_close"].iloc[-1],
                "first_adj_factor": present["adj_factor"].iloc[0],
                "median_volume": round(present["volume"].median()),
            }
        )
    return pd.DataFrame(rows)


def corporate_actions_table(clean: CleanData) -> pd.DataFrame:
    """Every recorded split."""
    splits = clean.prices[clean.prices["splits"].fillna(0) != 0]
    return splits[["date", "ticker", "splits", "close", "log_return"]].rename(
        columns={"splits": "ratio", "close": "split_adjusted_close"}
    )


def calendar_gaps(calendar: pd.DatetimeIndex, min_days: int = 5) -> pd.DataFrame:
    """Gaps of ``min_days`` or more calendar days between consecutive sessions.

    An ordinary weekend is 3 days and a holiday weekend 4, so anything longer is
    an unusual market closure (or missing data) that a reviewer can check.
    """
    days = pd.Series(calendar).diff().dt.days
    wide = days[days >= min_days]
    return pd.DataFrame(
        {
            "last_session_before": calendar[wide.index - 1],
            "next_session": calendar[wide.index],
            "calendar_days": wide.astype(int).to_numpy(),
        }
    )


def _auxiliary_summary(clean: CleanData) -> pd.DataFrame:
    vix = clean.vix[clean.vix["present"]]
    tbill = clean.tbill
    published = tbill[~tbill["is_carried"]]
    rows = [
        {
            "series": "VIX close",
            "first": vix["date"].min(),
            "last": vix["date"].max(),
            "sessions_with_value": len(vix),
            "sessions_without_value": len(clean.vix) - len(vix),
            "min": vix["vix_close"].min(),
            "median": vix["vix_close"].median(),
            "max": vix["vix_close"].max(),
        },
        {
            "series": "T-bill rate, published (% p.a.)",
            "first": published["date"].min(),
            "last": published["date"].max(),
            "sessions_with_value": len(published),
            "sessions_without_value": len(tbill) - len(published),
            "min": published["dtb3"].min(),
            "median": published["dtb3"].median(),
            "max": published["dtb3"].max(),
        },
    ]
    return pd.DataFrame(rows)


def _issue_details(issues: pd.DataFrame) -> str:
    parts = []
    notable = issues[issues["severity"] != "info"]
    for (severity, check), group in notable.groupby(["severity", "check"], sort=True):
        shown = group.sort_values(["date", "series"]).head(MAX_DETAIL_ROWS)
        parts.append(f"#### `{check}` ({severity}, {len(group):,} findings)\n")
        parts.append(md_table(shown[["date", "series", "detail"]]))
        if len(group) > MAX_DETAIL_ROWS:
            parts.append(f"\n_First {MAX_DETAIL_ROWS} shown. Full list in `clean/issues.parquet`._")
        parts.append("")
    return "\n".join(parts) if parts else "_No errors or warnings._"


def build_quality_report(clean: CleanData, manifest: Mapping[str, Any], annualisation: int) -> str:
    """Render the full Markdown report for one snapshot."""
    dates = manifest["dates"]
    holdout_start = pd.Timestamp(dates["holdout_start"])
    raw_series = pd.DataFrame(
        [
            {
                "series": s["name"],
                "source": s["source"],
                "symbol": s["symbol"],
                "downloaded_utc": s["downloaded_utc"],
                "rows": s["rows"],
                "first": s["first_date"],
                "last": s["last_date"],
                "content_sha256": s["content_sha256"],
            }
            for s in manifest["raw"]["series"]
        ]
    )
    clean_files = pd.DataFrame(
        [
            {
                "file": f["path"],
                "rows": f["rows"],
                "content_sha256": f["content_sha256"],
                "file_sha256": f["sha256"],
            }
            for f in manifest["clean"]["files"]
        ]
    )
    missing = missing_table(clean)
    severities = clean.issues["severity"].value_counts()
    env = manifest["environment"]

    out = [
        f"# Data quality report: snapshot `{manifest['snapshot_id']}`",
        "",
        "Generated automatically from the snapshot's clean data. See "
        "`docs/DATA_CONVENTIONS.md` for the meaning of every column.",
        "",
        "## 1. Snapshot identifiers",
        "",
        f"- Snapshot: `{manifest['snapshot_id']}`",
        f"- Created (UTC): {manifest['created_utc']}",
        f"- Derived from: {manifest['derived_from'] or 'a fresh download'}",
        f"- Raw dataset SHA-256: `{manifest['raw']['dataset_sha256']}`",
        f"- Clean dataset SHA-256: `{manifest['clean']['dataset_sha256']}`",
        f"- Data settings SHA-256: `{manifest['data_settings_sha256']}`",
        f"- Environment: Python {env['python']}, pandas {env['pandas']}, numpy {env['numpy']}, "
        f"pyarrow {env['pyarrow']}, yfinance {env['yfinance']}",
        "",
        "## 2. Sources and raw files",
        "",
        md_table(raw_series),
        "",
        "Raw files are stored exactly as downloaded. Per-file SHA-256 values are in "
        "`manifest.json`.",
        "",
        "### Clean files",
        "",
        md_table(clean_files),
        "",
        "## 3. Key dates",
        "",
        f"- Download cutoff (New York date; sessions on or after it are excluded): "
        f"{manifest['cutoff_date']}",
        f"- Last session `D_end`: {dates['d_end']}",
        f"- Holdout start `H`: {dates['holdout_start']}",
        f"- Master calendar: {len(clean.calendar):,} sessions from "
        f"{clean.calendar[0].date()} to {clean.calendar[-1].date()}",
    ]
    for label, window in dates["experiments"].items():
        out.append(f"- Experiment {label} start: {window['start']} ({window['start_rule']})")
    out += [
        "",
        "### Unusually long gaps in the master calendar",
        "",
        "Five or more calendar days between consecutive sessions. Each should correspond to a "
        "known market closure.",
        "",
        md_table(calendar_gaps(clean.calendar)),
        "",
        "## 4. Coverage by ticker (full history)",
        "",
        "`sessions_in_span` counts master-calendar sessions from the ticker's first valid "
        "session to `D_end`. `missing` are sessions in that span with no valid row.",
        "",
        md_table(coverage_table(clean)),
        "",
        "## 5. Coverage inside each experiment window",
        "",
    ]
    for label, window in dates["experiments"].items():
        table = window_coverage_table(clean, pd.Timestamp(window["start"]), holdout_start)
        out += [f"### Experiment {label} (from {window['start']})", "", md_table(table), ""]
    out += [
        "## 6. Missing observations",
        "",
        f"Total missing (date, ticker) pairs, including VIX: **{len(missing):,}**.",
        "",
        "### By year and ticker",
        "",
        md_table(missing_by_year(missing)),
        "",
        "### By date and ticker",
        "",
        md_table(missing.head(MAX_MISSING_ROWS)),
    ]
    if len(missing) > MAX_MISSING_ROWS:
        out.append(f"\n_First {MAX_MISSING_ROWS} shown. Full list in `clean/issues.parquet`._")
    out += [
        "",
        "## 7. Validation findings",
        "",
        f"Errors: **{int(severities.get('error', 0)):,}**. "
        f"Warnings: **{int(severities.get('warning', 0)):,}**. "
        f"Informational: **{int(severities.get('info', 0)):,}**.",
        "",
        "- *error*: the row is unusable and was excluded from returns.",
        "- *warning*: kept, but a reviewer should look.",
        "- *info*: expected behaviour, recorded for traceability.",
        "",
        "### Counts",
        "",
        md_table(issue_counts(clean.issues)),
        "",
        "### Errors and warnings in detail",
        "",
        _issue_details(clean.issues),
        "",
        "## 8. Corporate actions",
        "",
        "Dividend counts are in section 4. Recorded splits:",
        "",
        md_table(corporate_actions_table(clean)),
        "",
        "Yahoo's close is already split-adjusted, so the return on a split date should be "
        "ordinary. An `adjustment_mismatch` finding in section 7 means the adjusted close and "
        "the recorded distributions disagree.",
        "",
        "## 9. Summary statistics",
        "",
        f"Daily log returns from adjusted closes, annualised with {annualisation} sessions. "
        "`first_adj_factor` is adjusted close divided by close on the first session: the "
        "cumulative dividend adjustment.",
        "",
        md_table(summary_statistics(clean, annualisation)),
        "",
        "### VIX and T-bill rate",
        "",
        md_table(_auxiliary_summary(clean)),
        "",
        "## 10. Known limitations",
        "",
        "- **Not point-in-time.** Yahoo recomputes the whole adjusted-close history after each "
        "distribution and occasionally corrects old bars. A later download will not match this "
        "snapshot. Experiments must use this snapshot, identified by the hashes above.",
        "- **Unofficial source.** yfinance is not an official or audited feed. The checks in "
        "section 7 catch internal inconsistencies, not prices that are plausible but wrong.",
        "- **Calendar comes from one asset.** Sessions are those on which the market ticker has "
        "a valid row. A session missing from that ticker is only detected if most other tickers "
        "have it (`missing_master_session`).",
        "- **VIX timestamp.** The VIX close is struck at 16:15 New York time, fifteen minutes "
        "after the ETF close. Alignment here is by session date only.",
        "- **T-bill rate.** Quoted on a bank-discount basis and used as a simple rate. Sessions "
        "with no published rate carry the last one (`is_carried`).",
        "- **The data itself is not redistributable** and is not committed to the repository.",
        "",
    ]
    return "\n".join(out)
