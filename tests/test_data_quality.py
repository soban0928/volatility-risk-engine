from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from tests.conftest import calendar_of, make_raw_set
from volengine.data import store
from volengine.data.cleaning import clean_all
from volengine.data.quality import (
    calendar_gaps,
    corporate_actions_table,
    coverage_table,
    issue_counts,
    md_table,
    missing_by_year,
    missing_table,
    summary_statistics,
    window_coverage_table,
)
from volengine.data.sources import RawSeries

T = pd.Timestamp
CUTOFF = T("2026-07-01")


@pytest.fixture
def damaged(cfg_a):
    """The synthetic dataset with known defects injected into the raw data."""
    raw = {name: s.frame.copy() for name, s in make_raw_set(cfg_a).items()}
    ny = "America/New_York"
    raw["XLB"] = raw["XLB"].drop(
        index=[pd.Timestamp("2019-03-05", tz=ny), pd.Timestamp("2020-06-10", tz=ny)]
    )
    raw["XLE"].loc[pd.Timestamp("2021-02-02", tz=ny), "Close"] = -1.0
    raw["XLF"].loc[pd.Timestamp("2022-05-05", tz=ny), "High"] = 0.01
    raw["XLK"].loc[pd.Timestamp("2022-08-17", tz=ny), "Stock Splits"] = 3.0  # synthetic
    raw["VIX"] = raw["VIX"].drop(index=pd.Timestamp("2019-03-05", tz="America/Chicago"))
    return clean_all(raw, cfg_a.data, CUTOFF, 360)


def test_md_table_renders_types_and_escapes_pipes():
    frame = pd.DataFrame(
        {
            "date": [T("2024-01-02"), pd.NaT],
            "n": [1234567, 2],
            "x": [0.123456, np.nan],
            "ok": [True, False],
            "text": ["a|b", "c"],
        }
    )
    lines = md_table(frame).splitlines()
    assert lines[0] == "| date | n | x | ok | text |"
    assert lines[1] == "|---|---|---|---|---|"
    assert lines[2] == "| 2024-01-02 | 1,234,567 | 0.1235 | yes | a\\|b |"
    assert lines[3] == "|  | 2 |  | no | c |"
    assert md_table(frame.iloc[:0]) == "_None._"


def test_coverage_table_counts_match_the_injected_defects(damaged):
    table = coverage_table(damaged).set_index("ticker")
    total = len(damaged.calendar)
    assert table.loc["SPY", ["sessions_in_span", "present", "missing"]].tolist() == [
        total,
        total,
        0,
    ]
    assert table.loc["XLB", "missing"] == 2
    assert table.loc["XLB", "missing_pct"] == pytest.approx(200 / total)
    assert table.loc["XLE", "missing"] == 1  # the non-positive close was excluded
    assert table.loc["XLF", "missing"] == 0
    assert table.loc["XLF", "invalid_ohlc"] == 1
    assert table.loc["XLK", "splits"] == 1
    assert table["extreme_returns"].sum() == (damaged.issues["check"] == "extreme_return").sum()
    assert table.loc["XLC", "first"] == T("2018-06-19")
    assert table.loc["XLC", "sessions_in_span"] == (damaged.calendar >= T("2018-06-19")).sum()
    assert (table["last"] == T("2026-06-30")).all()


def test_missing_table_lists_every_missing_date_and_ticker(damaged):
    missing = missing_table(damaged)
    assert list(zip(missing["date"], missing["ticker"], strict=True)) == [
        (T("2019-03-05"), "VIX"),
        (T("2019-03-05"), "XLB"),
        (T("2020-06-10"), "XLB"),
        (T("2021-02-02"), "XLE"),
    ]
    assert missing["reason"].tolist()[2:] == ["no row in source", "row excluded by validation"]


def test_missing_by_year_pivots_counts(damaged):
    table = missing_by_year(missing_table(damaged)).set_index("year")
    assert table.loc[2019].to_dict() == {"VIX": 1, "XLB": 1, "XLE": 0}
    assert table.loc[2020, "XLB"] == 1
    assert table.loc[2021, "XLE"] == 1
    assert int(table.to_numpy().sum()) == 4
    assert missing_by_year(missing_table(damaged).iloc[:0]).empty


def test_window_coverage_separates_development_and_holdout(damaged):
    table = window_coverage_table(damaged, T("2016-07-01"), T("2024-07-01")).set_index("ticker")
    dev = ((damaged.calendar >= T("2016-07-01")) & (damaged.calendar < T("2024-07-01"))).sum()
    hold = (damaged.calendar >= T("2024-07-01")).sum()
    assert table.loc["SPY", ["development_rows", "holdout_rows"]].tolist() == [dev, hold]
    assert table.loc["SPY", "development_pct_of_sessions"] == pytest.approx(100.0)
    assert table.loc["XLB", "development_rows"] == dev - 2
    assert table.loc["XLB", "missing_in_window"] == 2
    assert table.loc["XLC", "first_in_window"] == T("2018-06-19")
    assert table.loc["XLC", "development_pct_of_sessions"] < 100


def test_issue_counts_put_errors_first(damaged):
    counts = issue_counts(damaged.issues)
    assert counts["severity"].iloc[0] == "error"
    row = counts[(counts["check"] == "nonpositive_price") & (counts["series"] == "XLE")]
    assert row["count"].tolist() == [1]
    assert counts["count"].sum() == len(damaged.issues)


def test_corporate_actions_table_lists_splits(damaged):
    table = corporate_actions_table(damaged)
    assert table[["date", "ticker", "ratio"]].to_numpy().tolist() == [[T("2022-08-17"), "XLK", 3.0]]


def test_summary_statistics_match_direct_computation(damaged):
    stats = summary_statistics(damaged, 252).set_index("ticker")
    spy = damaged.prices[damaged.prices["ticker"] == "SPY"].set_index("date")
    returns = spy["log_return"].dropna()
    assert stats.loc["SPY", "returns"] == len(spy) - 1
    assert stats.loc["SPY", "ann_volatility"] == pytest.approx(returns.std() * math.sqrt(252))
    assert stats.loc["SPY", "ann_mean_log_return"] == pytest.approx(returns.mean() * 252)
    assert stats.loc["SPY", "min_date"] == returns.idxmin()
    assert stats.loc["SPY", "last_adj_close"] == spy["adj_close"].iloc[-1]
    # Two missing sessions cost XLB four returns: each gap removes two.
    assert stats.loc["XLB", "returns"] == len(spy) - 1 - 4


def test_calendar_gaps_reports_only_unusually_long_closures():
    calendar = calendar_of(["2001-09-07", "2001-09-10", "2001-09-17", "2001-09-18", "2001-09-21"])
    gaps = calendar_gaps(calendar)
    assert gaps.to_numpy().tolist() == [[T("2001-09-10"), T("2001-09-17"), 7]]
    assert calendar_gaps(calendar[:2]).empty


def test_report_contains_every_required_section_and_real_numbers(raw_set, cfg_a, cfg_b):
    damaged_raw = dict(raw_set)
    xlb = raw_set["XLB"]
    frame = xlb.frame.drop(index=pd.Timestamp("2019-03-05", tz="America/New_York"))
    damaged_raw["XLB"] = RawSeries(**{**xlb.__dict__, "frame": frame})
    root = store.snapshots_root(cfg_a)
    created = datetime(2026, 7, 1, 16, 0, tzinfo=UTC)
    snapshot_id = store.create_snapshot(damaged_raw, [cfg_a, cfg_b], root, created_utc=created)
    report = (root / snapshot_id / "quality_report.md").read_text(encoding="utf-8")
    manifest = store.read_manifest(root, snapshot_id)

    for heading in (
        "## 1. Snapshot identifiers",
        "## 2. Sources and raw files",
        "## 3. Key dates",
        "## 4. Coverage by ticker",
        "## 5. Coverage inside each experiment window",
        "## 6. Missing observations",
        "## 7. Validation findings",
        "## 8. Corporate actions",
        "## 9. Summary statistics",
        "## 10. Known limitations",
    ):
        assert heading in report
    assert snapshot_id in report
    assert manifest["raw"]["dataset_sha256"] in report
    assert manifest["clean"]["dataset_sha256"] in report
    for series in manifest["raw"]["series"]:
        assert series["content_sha256"] in report
    assert "| 2019-03-05 | XLB | no row in source |" in report
    assert "Total missing (date, ticker) pairs, including VIX: **1**." in report
    assert "Last session `D_end`: 2026-06-30" in report
    assert "Holdout start `H`: 2024-07-01" in report
    assert "Experiment A start: 2016-07-01" in report
    assert "### Experiment B" in report
    assert "| XLC | 2018-06-19 | 2026-06-30 |" in report
    assert "`missing_session` (warning, 1 findings)" in report
    assert manifest["issue_counts"]["warning"]["missing_session"] == 1
