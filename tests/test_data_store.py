from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import calendar_of, pin_snapshot, sessions
from volengine.config import load_config
from volengine.data import store
from volengine.data.sources import RawSeries
from volengine.data.store import (
    SnapshotError,
    SnapshotExistsError,
    combined_sha256,
    create_snapshot,
    cutoff_date,
    experiment_dates,
    file_sha256,
    frame_content_sha256,
    list_snapshots,
    load_dataset,
    load_raw,
    read_manifest,
    verify_snapshot,
)

T = pd.Timestamp
CREATED = datetime(2026, 7, 1, 16, 0, 0, tzinfo=UTC)


@pytest.fixture
def root(cfg_a) -> Path:
    return store.snapshots_root(cfg_a)


@pytest.fixture
def snapshot_id(raw_set, cfg_a, cfg_b, root) -> str:
    return create_snapshot(raw_set, [cfg_a, cfg_b], root, created_utc=CREATED)


def files_under(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }


# --- hashing ----------------------------------------------------------------------


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"volatility")
    assert file_sha256(path) == hashlib.sha256(b"volatility").hexdigest()


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"a": [1.0, 2.0, np.nan], "b": ["x", "y", "z"]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date"),
    )


def test_content_hash_is_reproducible_for_equal_frames():
    assert frame_content_sha256(frame()) == frame_content_sha256(frame().copy())
    assert len(frame_content_sha256(frame())) == 64


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.assign(a=[1.0, 2.0000001, np.nan]),
        lambda f: f.assign(a=[1.0, 2.0, 0.0]),
        lambda f: f.assign(b=["x", "y", "w"]),
        lambda f: f.rename(columns={"a": "c"}),
        lambda f: f.set_axis(f.index + pd.Timedelta(days=1)),
        lambda f: f.iloc[:2],
        lambda f: f.iloc[::-1],
        lambda f: f.astype({"a": "float32"}),
    ],
    ids=[
        "tiny-value",
        "nan-to-zero",
        "string",
        "column-name",
        "index",
        "fewer-rows",
        "order",
        "dtype",
    ],
)
def test_content_hash_changes_when_anything_changes(change):
    assert frame_content_sha256(change(frame())) != frame_content_sha256(frame())


def test_content_hash_survives_a_parquet_round_trip(tmp_path):
    path = tmp_path / "f.parquet"
    frame().to_parquet(path)
    assert frame_content_sha256(pd.read_parquet(path)) == frame_content_sha256(frame())


def test_content_hash_ignores_timestamp_resolution():
    """Regression: yfinance gives seconds, Parquet gives back milliseconds.

    The first real download failed verification because the hash depended on
    the resolution. Same instants must mean same hash, for index and columns.
    """
    base = frame().assign(when=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    hashes = set()
    for unit in ("s", "ms", "us", "ns"):
        variant = base.copy()
        variant.index = variant.index.as_unit(unit).tz_localize("America/New_York")
        variant["when"] = variant["when"].dt.as_unit(unit)
        hashes.add(frame_content_sha256(variant))
    assert len(hashes) == 1
    shifted = base.copy()
    shifted.index = (shifted.index + pd.Timedelta(seconds=1)).tz_localize("America/New_York")
    assert frame_content_sha256(shifted) not in hashes


def test_content_hash_does_not_modify_its_input():
    original = frame()
    original.index = original.index.as_unit("s")
    frame_content_sha256(original)
    assert original.index.unit == "s"


def test_combined_hash_ignores_order_but_not_names_or_values():
    base = combined_sha256({"a": "1", "b": "2"})
    assert combined_sha256({"b": "2", "a": "1"}) == base
    assert combined_sha256({"a": "2", "b": "1"}) != base
    assert combined_sha256({"a": "1", "c": "2"}) != base


# --- dates ------------------------------------------------------------------------


def test_cutoff_is_the_new_york_date_of_the_earliest_download(raw_set):
    assert cutoff_date(raw_set) == T("2026-07-01")
    # 02:00 UTC is still the previous evening in New York.
    early = {**raw_set}
    spy = raw_set["SPY"]
    early["SPY"] = RawSeries(
        **{**spy.__dict__, "downloaded_utc": datetime(2026, 7, 1, 2, 0, tzinfo=UTC)}
    )
    assert cutoff_date(early) == T("2026-06-30")


def test_experiment_dates_follow_the_specification(cfg_a, cfg_b):
    calendar = calendar_of(sessions("2004-06-01", "2026-06-30"))
    a = experiment_dates(calendar, cfg_a.data)
    b = experiment_dates(calendar, cfg_b.data)
    assert a.d_end == b.d_end == T("2026-06-30")
    # H: first session after D_end - 2 years (2024-06-30 is a Sunday).
    assert a.holdout_start == b.holdout_start == T("2024-07-01")
    # S_A: first session after D_end - 10 years (2016-06-30 is a Thursday).
    assert a.start == T("2016-07-01")
    assert b.start == T("2005-01-03")


def test_fixed_start_date_snaps_forward_to_a_session(cfg_b):
    calendar = calendar_of(sessions("2005-01-05", "2026-06-30"))
    assert experiment_dates(calendar, cfg_b.data).start == T("2005-01-05")


def test_window_that_leaves_no_development_data_is_rejected(cfg_b):
    calendar = calendar_of(sessions("2025-01-02", "2026-06-30"))
    with pytest.raises(SnapshotError, match="holdout"):
        experiment_dates(calendar, cfg_b.data)


# --- creating a snapshot ----------------------------------------------------------


def test_snapshot_layout_and_manifest(snapshot_id, root, cfg_a, raw_set):
    directory = root / snapshot_id
    names = set(files_under(directory))
    assert {"manifest.json", "quality_report.md", "raw/DTB3.csv"} <= names
    assert {f"raw/{n}.parquet" for n in raw_set} <= names
    assert {f"clean/{n}.parquet" for n in store.CLEAN_FILES} <= names

    manifest = read_manifest(root, snapshot_id)
    assert manifest["snapshot_id"] == snapshot_id
    assert manifest["status"] == "complete"
    assert manifest["created_utc"] == CREATED.isoformat()
    assert manifest["derived_from"] is None
    assert manifest["cutoff_date"] == "2026-07-01"
    assert manifest["dates"] == {
        "d_end": "2026-06-30",
        "holdout_start": "2024-07-01",
        "experiments": {
            "A": {"start": "2016-07-01", "start_rule": "window_years 10"},
            "B": {"start": "2010-01-04", "start_rule": "start_date 2005-01-03"},
        },
    }
    assert set(manifest["environment"]) >= {"python", "pandas", "pyarrow", "yfinance", "volengine"}
    assert manifest["data_settings"]["tickers"] == list(cfg_a.data.tickers)
    assert "snapshot_id" not in manifest["data_settings"]


def test_manifest_records_source_coverage_and_hashes_per_series(snapshot_id, root, raw_set):
    manifest = read_manifest(root, snapshot_id)
    by_name = {s["name"]: s for s in manifest["raw"]["series"]}
    assert set(by_name) == set(raw_set)
    xlc = by_name["XLC"]
    assert (xlc["source"], xlc["symbol"], xlc["kind"]) == ("yfinance", "XLC", "etf")
    assert (xlc["first_date"], xlc["last_date"]) == ("2018-06-19", "2026-06-30")
    assert xlc["rows"] == len(raw_set["XLC"].frame)
    assert xlc["downloaded_utc"] == raw_set["XLC"].downloaded_utc.isoformat()
    assert xlc["content_sha256"] == frame_content_sha256(raw_set["XLC"].frame)
    assert by_name["VIX"]["symbol"] == "^VIX"
    assert [f["path"] for f in by_name["DTB3"]["files"]] == ["raw/DTB3.parquet", "raw/DTB3.csv"]
    for series in manifest["raw"]["series"]:
        for entry in series["files"]:
            assert file_sha256(root / snapshot_id / entry["path"]) == entry["sha256"]
    for entry in manifest["clean"]["files"]:
        assert file_sha256(root / snapshot_id / entry["path"]) == entry["sha256"]


def test_snapshot_id_carries_the_creation_time_and_raw_data_hash(snapshot_id, root):
    manifest = read_manifest(root, snapshot_id)
    assert snapshot_id == f"20260701T160000Z-{manifest['raw']['dataset_sha256'][:8]}"


def test_raw_data_round_trips_exactly(snapshot_id, root, raw_set):
    loaded = load_raw(root, snapshot_id)
    assert set(loaded) == set(raw_set)
    for name, original in raw_set.items():
        # Values, column dtypes and time zone are identical. Only the index's
        # timestamp resolution differs, because Parquet cannot store seconds.
        pd.testing.assert_frame_equal(loaded[name].frame, original.frame, check_index_type=False)
        assert (loaded[name].frame.index == original.frame.index).all()
        assert frame_content_sha256(loaded[name].frame) == frame_content_sha256(original.frame)
        assert loaded[name].downloaded_utc == original.downloaded_utc
        assert (loaded[name].source, loaded[name].symbol, loaded[name].kind) == (
            original.source,
            original.symbol,
            original.kind,
        )
    assert loaded["VIX"].frame.index.tz is not None  # the source's time zone is preserved
    assert str(loaded["VIX"].frame.index.tz) == "America/Chicago"
    assert loaded["DTB3"].original == raw_set["DTB3"].original


def test_clean_files_round_trip_to_the_recorded_content_hash(snapshot_id, root):
    manifest = read_manifest(root, snapshot_id)
    for entry in manifest["clean"]["files"]:
        frame = pd.read_parquet(root / snapshot_id / entry["path"])
        assert frame_content_sha256(frame) == entry["content_sha256"]
        assert len(frame) == entry["rows"]


# --- never overwrite --------------------------------------------------------------


def test_creating_the_same_snapshot_twice_is_refused_and_changes_nothing(
    snapshot_id, root, raw_set, cfg_a, cfg_b
):
    before = files_under(root / snapshot_id)
    with pytest.raises(SnapshotExistsError, match=snapshot_id):
        create_snapshot(raw_set, [cfg_a, cfg_b], root, created_utc=CREATED)
    assert files_under(root / snapshot_id) == before


def test_write_new_refuses_an_existing_file(tmp_path):
    path = tmp_path / "a" / "b.bin"
    store._write_new(path, b"first")
    with pytest.raises(SnapshotExistsError):
        store._write_new(path, b"second")
    assert path.read_bytes() == b"first"


def test_a_later_download_creates_a_separate_snapshot(snapshot_id, root, raw_set, cfg_a, cfg_b):
    before = files_under(root / snapshot_id)
    revised = dict(raw_set)
    spy = raw_set["SPY"]
    frame = spy.frame.copy()
    frame.iloc[100, frame.columns.get_loc("Adj Close")] *= 1.0001  # the source revised history
    revised["SPY"] = RawSeries(**{**spy.__dict__, "frame": frame})
    later = datetime(2026, 7, 2, 16, 0, tzinfo=UTC)
    second = create_snapshot(revised, [cfg_a, cfg_b], root, created_utc=later)
    assert second != snapshot_id
    assert second.split("-")[1] != snapshot_id.split("-")[1]  # different raw data hash
    assert files_under(root / snapshot_id) == before
    assert [m["snapshot_id"] for m in list_snapshots(root)] == [snapshot_id, second]


# --- re-cleaning from stored raw data ---------------------------------------------


def test_snapshot_derived_from_raw_reproduces_the_clean_data(snapshot_id, root, cfg_a, cfg_b):
    later = datetime(2026, 9, 1, 9, 0, tzinfo=UTC)
    derived = create_snapshot(
        load_raw(root, snapshot_id),
        [cfg_a, cfg_b],
        root,
        created_utc=later,
        derived_from=snapshot_id,
    )
    first, second = read_manifest(root, snapshot_id), read_manifest(root, derived)
    assert derived != snapshot_id
    assert derived.split("-")[1] == snapshot_id.split("-")[1]  # same raw data, same suffix
    assert second["derived_from"] == snapshot_id
    assert second["raw"]["dataset_sha256"] == first["raw"]["dataset_sha256"]
    assert second["clean"]["dataset_sha256"] == first["clean"]["dataset_sha256"]
    # The cutoff comes from the download time, not from when the re-clean ran.
    assert second["cutoff_date"] == first["cutoff_date"]
    assert second["dates"] == first["dates"]
    assert verify_snapshot(root, derived) == []


# --- verification -----------------------------------------------------------------


def test_intact_snapshot_verifies(snapshot_id, root):
    assert verify_snapshot(root, snapshot_id) == []


def test_modified_file_is_detected(snapshot_id, root):
    path = root / snapshot_id / "clean" / "prices.parquet"
    frame = pd.read_parquet(path)
    frame.loc[5, "close"] += 0.01
    frame.to_parquet(path, index=False)
    assert verify_snapshot(root, snapshot_id) == [
        "clean/prices.parquet: file hash does not match the manifest"
    ]


def test_missing_and_unrecorded_files_are_detected(snapshot_id, root):
    (root / snapshot_id / "raw" / "XLB.parquet").unlink()
    (root / snapshot_id / "clean" / "extra.parquet").write_bytes(b"x")
    assert verify_snapshot(root, snapshot_id) == [
        "raw/XLB.parquet: file is missing",
        "clean/extra.parquet: file is not recorded in the manifest",
    ]


def test_unknown_snapshot_is_an_error(root):
    with pytest.raises(SnapshotError, match="not found"):
        verify_snapshot(root, "20200101T000000Z-deadbeef")
    assert list_snapshots(root) == []


# --- inputs that must be rejected -------------------------------------------------


def test_experiments_with_different_data_settings_cannot_share_a_snapshot(
    raw_set, cfg_a, tmp_configs, write_config, root
):
    import yaml

    raw_b = yaml.safe_load(tmp_configs["B"].read_text(encoding="utf-8"))
    raw_b["data"]["outlier_abs_log_return"] = 0.5
    other = load_config(write_config(raw_b, "other.yaml"))
    with pytest.raises(SnapshotError, match="disagree"):
        create_snapshot(raw_set, [cfg_a, other], root, created_utc=CREATED)
    assert not root.exists()


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_raw_series_must_match_the_config(raw_set, cfg_a, root, change):
    raw = dict(raw_set)
    if change == "missing":
        del raw["XLC"]
    else:
        raw["QQQ"] = raw["SPY"]
    with pytest.raises(SnapshotError, match=r"XLC|QQQ"):
        create_snapshot(raw, [cfg_a], root, created_utc=CREATED)
    assert not root.exists()


def test_fatal_cleaning_problem_keeps_raw_data_and_marks_the_snapshot_failed(
    raw_set, cfg_a, tmp_configs, root
):
    spy = raw_set["SPY"]
    conflicting = pd.concat([spy.frame, spy.frame.iloc[[10]] * 1.5]).sort_index()
    raw = {**raw_set, "SPY": RawSeries(**{**spy.__dict__, "frame": conflicting})}
    with pytest.raises(ValueError, match="conflicting"):
        create_snapshot(raw, [cfg_a], root, created_utc=CREATED)

    (failed,) = list_snapshots(root)
    assert failed["status"] == "failed_cleaning"
    assert "conflicting" in failed["error"]
    directory = root / failed["snapshot_id"]
    assert (directory / "raw" / "SPY.parquet").is_file()  # kept for inspection
    assert not (directory / "clean").exists()
    assert verify_snapshot(root, failed["snapshot_id"]) == [
        "status is 'failed_cleaning', not 'complete'"
    ]
    with pytest.raises(SnapshotError, match="failed verification"):
        load_dataset(pin_snapshot(tmp_configs["A"], failed["snapshot_id"]))


# --- loading for an experiment ----------------------------------------------------


def test_load_requires_a_pinned_snapshot(cfg_a):
    with pytest.raises(SnapshotError, match="snapshot_id is not set"):
        load_dataset(cfg_a)


def test_development_load_contains_no_holdout_row(snapshot_id, tmp_configs):
    """Rule H2: in development mode no row dated on or after H is loaded at all."""
    for label, start in (("A", "2016-07-01"), ("B", "2010-01-04")):
        data = load_dataset(pin_snapshot(tmp_configs[label], snapshot_id))
        holdout = T("2024-07-01")
        assert data.dates.holdout_start == holdout
        assert not data.includes_holdout
        for table in (data.prices, data.vix, data.tbill):
            assert table["date"].max() == T("2024-06-28")
            assert (table["date"] < holdout).all()
            assert table["date"].min() == T(start)
        assert data.calendar[-1] == T("2024-06-28")
        assert data.calendar[0] == T(start)
        assert data.experiment == label
        assert data.snapshot_id == snapshot_id


def test_holdout_is_only_loaded_on_explicit_request(snapshot_id, tmp_configs):
    cfg = pin_snapshot(tmp_configs["A"], snapshot_id)
    data = load_dataset(cfg, include_holdout=True)
    assert data.includes_holdout
    assert data.prices["date"].max() == T("2026-06-30")
    assert data.calendar[-1] == data.dates.d_end == T("2026-06-30")
    dev = load_dataset(cfg)
    assert len(data.calendar) - len(dev.calendar) == len(sessions("2024-07-01", "2026-06-30"))


def test_experiment_a_sees_only_its_ten_year_window(snapshot_id, tmp_configs):
    a = load_dataset(pin_snapshot(tmp_configs["A"], snapshot_id))
    b = load_dataset(pin_snapshot(tmp_configs["B"], snapshot_id))
    assert a.prices["date"].min() == T("2016-07-01")
    assert len(b.prices) > len(a.prices)
    # Inside A's window the two experiments see identical rows.
    overlap = b.prices[b.prices["date"] >= T("2016-07-01")].reset_index(drop=True)
    pd.testing.assert_frame_equal(overlap, a.prices)
    xlc = a.prices[a.prices["ticker"] == "XLC"]
    assert xlc["date"].min() == T("2018-06-19")  # inception, not back-filled


def test_load_reproduces_identical_data_without_any_download(snapshot_id, tmp_configs):
    cfg = pin_snapshot(tmp_configs["A"], snapshot_id)
    first, second = load_dataset(cfg), load_dataset(cfg)
    pd.testing.assert_frame_equal(first.prices, second.prices)
    pd.testing.assert_frame_equal(first.tbill, second.tbill)
    assert frame_content_sha256(first.prices) == frame_content_sha256(second.prices)


def test_load_refuses_a_tampered_snapshot(snapshot_id, tmp_configs, root):
    path = root / snapshot_id / "clean" / "vix.parquet"
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(SnapshotError, match=r"vix\.parquet"):
        load_dataset(pin_snapshot(tmp_configs["A"], snapshot_id))


def test_load_refuses_a_config_whose_data_settings_changed(snapshot_id, tmp_configs):
    import yaml

    raw = yaml.safe_load(tmp_configs["A"].read_text(encoding="utf-8"))
    raw["data"]["outlier_abs_log_return"] = 0.5
    tmp_configs["A"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SnapshotError, match="data settings differ"):
        load_dataset(pin_snapshot(tmp_configs["A"], snapshot_id))


def test_manifest_is_valid_sorted_json(snapshot_id, root):
    text = (root / snapshot_id / "manifest.json").read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n" == text


# --- review checks before milestone 2: rule D10 -----------------------------------


def _downloaded_at(raw_set, moment: datetime) -> dict[str, RawSeries]:
    return {n: RawSeries(**{**s.__dict__, "downloaded_utc": moment}) for n, s in raw_set.items()}


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        # Summer: New York is UTC-4.
        (datetime(2024, 7, 2, 3, 59, tzinfo=UTC), "2024-07-01"),
        (datetime(2024, 7, 2, 4, 0, tzinfo=UTC), "2024-07-02"),
        # Winter: New York is UTC-5.
        (datetime(2024, 1, 3, 4, 30, tzinfo=UTC), "2024-01-02"),
        (datetime(2024, 1, 3, 5, 0, tzinfo=UTC), "2024-01-03"),
        # Day of the spring clock change (2024-03-10, 02:00 local).
        (datetime(2024, 3, 11, 3, 59, tzinfo=UTC), "2024-03-10"),
        (datetime(2024, 3, 11, 4, 0, tzinfo=UTC), "2024-03-11"),
    ],
    ids=[
        "edt-before-midnight",
        "edt-midnight",
        "est-before-midnight",
        "est-midnight",
        "dst-day",
        "after-dst",
    ],
)
def test_cutoff_uses_new_york_local_date_across_daylight_saving(raw_set, moment, expected):
    assert cutoff_date(_downloaded_at(raw_set, moment)) == T(expected)


def test_earliest_download_governs_when_downloads_straddle_new_york_midnight(raw_set):
    raw = dict(raw_set)
    raw["SPY"] = RawSeries(
        **{**raw_set["SPY"].__dict__, "downloaded_utc": datetime(2024, 7, 2, 3, 58, tzinfo=UTC)}
    )
    raw["XLC"] = RawSeries(
        **{**raw_set["XLC"].__dict__, "downloaded_utc": datetime(2024, 7, 2, 4, 1, tzinfo=UTC)}
    )
    assert cutoff_date(raw) == T("2024-07-01")  # conservative: the earlier date


def _market(dates: list[str]) -> pd.DataFrame:
    from tests.conftest import yahoo_frame
    from volengine.data.cleaning import standardise_ohlcv

    return standardise_ohlcv(yahoo_frame(dates, [100.0 + i for i in range(len(dates))]), "SPY", [])


def test_download_on_an_exchange_holiday_keeps_the_last_complete_session():
    """Downloaded on 2024-07-04 (closed): 2024-07-03 is complete and must be kept."""
    from volengine.data.cleaning import build_calendar

    calendar = build_calendar(_market(["2024-07-01", "2024-07-02", "2024-07-03"]), T("2024-07-04"))
    assert calendar[-1] == T("2024-07-03")


def test_download_on_a_weekend_keeps_fridays_session():
    from volengine.data.cleaning import build_calendar

    calendar = build_calendar(_market(["2024-07-11", "2024-07-12"]), T("2024-07-13"))
    assert calendar[-1] == T("2024-07-12")


def test_session_in_progress_or_early_close_on_the_download_date_is_excluded(cfg_a):
    """A bar dated on the download date is never used, even after an early close.

    2024-11-29 closed at 13:00 New York time. A download at 14:00 (19:00 UTC)
    sees a complete bar, but D10 still excludes it: the rule cannot tell a
    complete early-close bar from an in-progress one. Cost: one session.
    The bar stays in the raw files and is reported as ``after_cutoff``.
    """
    from tests.conftest import make_raw_set
    from volengine.data.cleaning import clean_all

    raw = {n: s.frame for n, s in make_raw_set(cfg_a).items()}
    moment = datetime(2024, 11, 29, 19, 0, tzinfo=UTC)
    cutoff = cutoff_date(_downloaded_at(make_raw_set(cfg_a), moment))
    assert cutoff == T("2024-11-29")
    data = clean_all(raw, cfg_a.data, cutoff, 360)
    assert data.d_end == T("2024-11-28")
    assert (data.prices["date"] <= T("2024-11-28")).all()
    assert (data.vix["date"] <= T("2024-11-28")).all()
    assert (data.tbill["date"] <= T("2024-11-28")).all()
    noted = data.issues[data.issues["check"] == "after_cutoff"]
    assert set(noted["series"]) == set(cfg_a.data.tickers)
