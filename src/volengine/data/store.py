"""Frozen data snapshots: write once, verify, load.

A snapshot is a directory that is created exactly once and never modified::

    <artifacts>/snapshots/<snapshot_id>/
        raw/<name>.parquet      each series exactly as downloaded
        raw/<name>.csv          the source's own bytes, where it has a file form
        clean/prices.parquet    cleaned ETF panel
        clean/vix.parquet
        clean/tbill.parquet
        clean/calendar.parquet
        clean/issues.parquet    every validation finding
        quality_report.md
        manifest.json           provenance, coverage and SHA-256 of every file

Downloading and loading are separate operations. :func:`create_snapshot` is the
only writer and refuses to touch an existing directory. :func:`load_dataset`
never uses the network: experiments read the snapshot pinned in the config, so
they do not depend on what the source returns today.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import platform
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from volengine.config import Config, DataConfig
from volengine.data.cleaning import CleanData, FatalDataError, clean_all, session_dates
from volengine.data.quality import build_quality_report
from volengine.data.sources import RawSeries, series_names
from volengine.data.validation import check_required_history, issues_frame

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
NEW_YORK = "America/New_York"
MANIFEST_NAME = "manifest.json"
REPORT_NAME = "quality_report.md"
CLEAN_FILES = ("prices", "vix", "tbill", "calendar", "issues")


class SnapshotError(RuntimeError):
    """A snapshot is missing, incomplete, corrupted or does not match the config."""


class SnapshotExistsError(SnapshotError):
    """Refusal to overwrite an existing snapshot."""


# --- hashing ----------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with every timestamp at nanosecond resolution.

    Timestamp resolution is a storage detail, not data: yfinance returns seconds,
    Parquet stores milliseconds, and pandas reads those back as milliseconds. The
    instants are identical, so the content hash must be too.
    """
    out = frame.copy(deep=False)
    if isinstance(out.index, pd.DatetimeIndex):
        out.index = out.index.as_unit("ns")
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].dt.as_unit("ns")
    return out


def frame_content_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 of a frame's contents: column names, dtypes, index and every value.

    Independent of how the frame is encoded on disk and of timestamp resolution,
    so it identifies the data itself. It is stable for a given pandas version
    (recorded in the manifest).
    """
    frame = _canonical(frame)
    digest = hashlib.sha256()
    schema = [(str(name), str(dtype)) for name, dtype in frame.dtypes.items()]
    digest.update(repr((schema, str(frame.index.dtype))).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def combined_sha256(parts: Mapping[str, str]) -> str:
    """One hash for a set of named hashes, independent of ordering."""
    text = "\n".join(f"{name}:{parts[name]}" for name in sorted(parts))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- settings and dates -----------------------------------------------------------


def data_settings(cfg: Config) -> dict[str, Any]:
    """The settings that determine a snapshot's contents.

    Excludes the experiment-specific start rule and the snapshot pin, so that
    experiments A and B share one snapshot. Includes the day-count because the
    clean T-bill table contains the daily cash return.
    """
    settings = cfg.data.model_dump(mode="json")
    for key in ("snapshot_id", "start_date", "window_years"):
        del settings[key]
    settings["day_count"] = cfg.strategy.day_count
    return settings


def settings_sha256(settings: Mapping[str, Any]) -> str:
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def snapshots_root(cfg: Config) -> Path:
    return Path(cfg.paths.artifacts_dir) / "snapshots"


@dataclass(frozen=True)
class ExperimentDates:
    start: pd.Timestamp  # first session the experiment's models may see
    holdout_start: pd.Timestamp  # H: first session of the untouched holdout
    d_end: pd.Timestamp  # last session in the snapshot


def experiment_dates(calendar: pd.DatetimeIndex, data: DataConfig) -> ExperimentDates:
    """Resolve an experiment's window on a snapshot's calendar (specification, section 2).

    ``H`` is the first session after ``D_end - holdout_years``. The start is the
    first session on or after ``start_date``, or the first session after
    ``D_end - window_years``.
    """
    d_end = calendar[-1]

    def first_after(moment: pd.Timestamp) -> pd.Timestamp:
        return calendar[calendar.searchsorted(moment, side="right")]

    holdout_start = first_after(d_end - pd.DateOffset(years=data.holdout_years))
    if data.start_date is not None:
        position = calendar.searchsorted(pd.Timestamp(data.start_date), side="left")
        if position >= len(calendar):
            raise SnapshotError(
                f"start_date {data.start_date} is after the snapshot's last session"
            )
        start = calendar[position]
    else:
        assert data.window_years is not None  # guaranteed by DataConfig validation
        start = first_after(d_end - pd.DateOffset(years=data.window_years))
    if start >= holdout_start:
        raise SnapshotError("experiment start is not before the holdout start")
    return ExperimentDates(start, holdout_start, d_end)


def cutoff_date(raw: Mapping[str, RawSeries]) -> pd.Timestamp:
    """The New York calendar date of the earliest download in ``raw``.

    Sessions on or after this date are excluded from the clean data: a bar
    fetched during or shortly after its own session may still be revised. The
    cost is at most one usable session. It is derived from the download times,
    not from the clock, so re-cleaning old raw data gives the same answer.
    """
    earliest = min(series.downloaded_utc for series in raw.values())
    return pd.Timestamp(earliest).tz_convert(NEW_YORK).tz_localize(None).normalize()


# --- writing ----------------------------------------------------------------------


def _write_new(path: Path, content: bytes) -> None:
    """Write a file that must not already exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError as exc:
        raise SnapshotExistsError(f"refusing to overwrite {path}") from exc


def _parquet_bytes(frame: pd.DataFrame, *, index: bool) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=index)
    return buffer.getvalue()


def _date_range(index: pd.Index) -> tuple[str, str]:
    dates = session_dates(index)
    return str(dates.min().date()), str(dates.max().date())


def _environment() -> dict[str, str]:
    packages = ("volengine", "pandas", "numpy", "pyarrow", "yfinance")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{name: version(name) for name in packages},
    }


def _write_raw(directory: Path, raw: Mapping[str, RawSeries]) -> list[dict[str, Any]]:
    entries = []
    for name in sorted(raw):
        series = raw[name]
        parquet = directory / "raw" / f"{name}.parquet"
        _write_new(parquet, _parquet_bytes(series.frame, index=True))
        files = [{"path": f"raw/{name}.parquet", "sha256": file_sha256(parquet)}]
        if series.original is not None:
            original = directory / "raw" / f"{name}.csv"
            _write_new(original, series.original)
            files.append({"path": f"raw/{name}.csv", "sha256": file_sha256(original)})
        first, last = _date_range(series.frame.index)
        entries.append(
            {
                "name": name,
                "kind": series.kind,
                "source": series.source,
                "symbol": series.symbol,
                "request": series.request,
                "client": series.client,
                "downloaded_utc": series.downloaded_utc.isoformat(),
                "rows": len(series.frame),
                "first_date": first,
                "last_date": last,
                "columns": [str(c) for c in series.frame.columns],
                "content_sha256": frame_content_sha256(series.frame),
                "files": files,
            }
        )
    return entries


def _clean_frames(clean: CleanData) -> dict[str, pd.DataFrame]:
    return {
        "prices": clean.prices,
        "vix": clean.vix,
        "tbill": clean.tbill,
        "calendar": pd.DataFrame({"date": clean.calendar}),
        "issues": clean.issues,
    }


def _write_clean(directory: Path, clean: CleanData) -> list[dict[str, Any]]:
    entries = []
    for name, frame in _clean_frames(clean).items():
        path = directory / "clean" / f"{name}.parquet"
        _write_new(path, _parquet_bytes(frame, index=False))
        entry: dict[str, Any] = {
            "name": name,
            "path": f"clean/{name}.parquet",
            "rows": len(frame),
            "columns": list(frame.columns),
            "content_sha256": frame_content_sha256(frame),
            "sha256": file_sha256(path),
        }
        dated = frame["date"].dropna()
        if len(dated):
            entry["first_date"] = str(dated.min().date())
            entry["last_date"] = str(dated.max().date())
        entries.append(entry)
    return entries


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _write_new(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def create_snapshot(
    raw: Mapping[str, RawSeries],
    configs: Sequence[Config],
    root: Path,
    *,
    created_utc: datetime | None = None,
    derived_from: str | None = None,
) -> str:
    """Write a new snapshot from raw series and return its identifier.

    ``raw`` comes either from a fresh download or from an existing snapshot's
    raw files (``derived_from`` then names that snapshot). Either way a *new*
    directory is created; nothing existing is modified.

    The identifier is ``<UTC creation time>-<first 8 hex digits of the raw data
    hash>``. Two snapshots built from the same raw data share the suffix.

    All ``configs`` must agree on the data settings. Each contributes its
    experiment window to the manifest and the quality report.

    If cleaning hits a fatal problem, the raw files and a manifest with status
    ``failed_cleaning`` are kept for inspection and the error is re-raised.
    """
    if not configs:
        raise ValueError("at least one config is required")
    settings = data_settings(configs[0])
    for cfg in configs[1:]:
        if data_settings(cfg) != settings:
            raise SnapshotError(
                f"experiments {configs[0].experiment} and {cfg.experiment} disagree on data "
                "settings and cannot share a snapshot"
            )
    data = configs[0].data
    expected = series_names(data)
    if set(raw) != set(expected):
        raise SnapshotError(
            f"raw series do not match the config: missing {sorted(set(expected) - set(raw))}, "
            f"unexpected {sorted(set(raw) - set(expected))}"
        )

    created = created_utc or datetime.now(UTC)
    raw_hash = combined_sha256({n: frame_content_sha256(s.frame) for n, s in raw.items()})
    snapshot_id = f"{created:%Y%m%dT%H%M%SZ}-{raw_hash[:8]}"
    directory = root / snapshot_id
    if directory.exists():
        raise SnapshotExistsError(f"snapshot {snapshot_id} already exists at {directory}")
    directory.mkdir(parents=True)

    cutoff = cutoff_date(raw)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "status": "failed_cleaning",
        "created_utc": created.isoformat(),
        "derived_from": derived_from,
        "environment": _environment(),
        "data_settings": settings,
        "data_settings_sha256": settings_sha256(settings),
        "cutoff_date": str(cutoff.date()),
        "raw": {"dataset_sha256": raw_hash, "series": _write_raw(directory, raw)},
    }

    try:
        clean = clean_all(
            {name: series.frame for name, series in raw.items()},
            data,
            cutoff,
            configs[0].strategy.day_count,
        )
        windows = {cfg.experiment: experiment_dates(clean.calendar, cfg.data) for cfg in configs}
    except (FatalDataError, SnapshotError) as exc:
        manifest["error"] = str(exc)
        _write_json(directory / MANIFEST_NAME, manifest)
        raise

    first_present = clean.prices[clean.prices["present"]].groupby("ticker")["date"].min().to_dict()
    required = [data.market_ticker, *data.cross_section_tickers]
    coverage = [
        issue
        for label, dates in windows.items()
        for issue in check_required_history(first_present, required, dates.start, label)
    ]
    if coverage:
        issues = pd.concat([clean.issues, issues_frame(coverage)], ignore_index=True)
        clean = CleanData(clean.calendar, clean.prices, clean.vix, clean.tbill, issues)

    clean_entries = _write_clean(directory, clean)
    d_end = clean.d_end
    manifest["dates"] = {
        "d_end": str(d_end.date()),
        "holdout_start": str(next(iter(windows.values())).holdout_start.date()),
        "experiments": {
            cfg.experiment: {
                "start": str(windows[cfg.experiment].start.date()),
                "start_rule": (
                    f"start_date {cfg.data.start_date}"
                    if cfg.data.start_date is not None
                    else f"window_years {cfg.data.window_years}"
                ),
            }
            for cfg in configs
        },
    }
    manifest["clean"] = {
        "dataset_sha256": combined_sha256({e["name"]: e["content_sha256"] for e in clean_entries}),
        "files": clean_entries,
    }
    counts = clean.issues.groupby(["severity", "check"]).size()
    manifest["issue_counts"] = {
        severity: {check: int(n) for (s, check), n in counts.items() if s == severity}
        for severity in ("error", "warning", "info")
    }
    manifest["status"] = "complete"

    report = build_quality_report(clean, manifest, configs[0].target.annualisation)
    _write_new(directory / REPORT_NAME, report.encode("utf-8"))
    manifest["report"] = {"path": REPORT_NAME, "sha256": file_sha256(directory / REPORT_NAME)}
    _write_json(directory / MANIFEST_NAME, manifest)
    log.info("created snapshot %s", snapshot_id)
    return snapshot_id


# --- reading ----------------------------------------------------------------------


def read_manifest(root: Path, snapshot_id: str) -> dict[str, Any]:
    path = root / snapshot_id / MANIFEST_NAME
    if not path.is_file():
        raise SnapshotError(
            f"snapshot {snapshot_id} not found under {root} (no {MANIFEST_NAME}). Snapshots are "
            "not committed to the repository; see docs/DATA_CONVENTIONS.md."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def list_snapshots(root: Path) -> list[dict[str, Any]]:
    """Manifests of every snapshot under ``root``, oldest first."""
    if not root.is_dir():
        return []
    return [
        read_manifest(root, path.parent.name) for path in sorted(root.glob(f"*/{MANIFEST_NAME}"))
    ]


def _manifest_files(manifest: Mapping[str, Any]) -> list[tuple[str, str, str | None]]:
    """``(relative path, file hash, content hash or None)`` for every recorded file."""
    files: list[tuple[str, str, str | None]] = []
    for series in manifest["raw"]["series"]:
        for entry in series["files"]:
            is_parquet = entry["path"].endswith(".parquet")
            files.append(
                (entry["path"], entry["sha256"], series["content_sha256"] if is_parquet else None)
            )
    for entry in manifest.get("clean", {}).get("files", []):
        files.append((entry["path"], entry["sha256"], entry["content_sha256"]))
    if "report" in manifest:
        files.append((manifest["report"]["path"], manifest["report"]["sha256"], None))
    return files


def verify_snapshot(root: Path, snapshot_id: str) -> list[str]:
    """Recompute every hash in the manifest. Returns a list of problems, empty if intact."""
    manifest = read_manifest(root, snapshot_id)
    directory = root / snapshot_id
    problems = []
    if manifest["status"] != "complete":
        problems.append(f"status is {manifest['status']!r}, not 'complete'")
    recorded = set()
    for relative, expected_file, expected_content in _manifest_files(manifest):
        recorded.add(relative)
        path = directory / relative
        if not path.is_file():
            problems.append(f"{relative}: file is missing")
        elif file_sha256(path) != expected_file:
            problems.append(f"{relative}: file hash does not match the manifest")
        elif (
            expected_content is not None
            and frame_content_sha256(pd.read_parquet(path)) != expected_content
        ):
            problems.append(f"{relative}: content hash does not match the manifest")
    on_disk = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()} - {
        MANIFEST_NAME
    }
    for extra in sorted(on_disk - recorded):
        problems.append(f"{extra}: file is not recorded in the manifest")
    return problems


def _require_intact(root: Path, snapshot_id: str) -> dict[str, Any]:
    problems = verify_snapshot(root, snapshot_id)
    if problems:
        raise SnapshotError(f"snapshot {snapshot_id} failed verification: " + "; ".join(problems))
    return read_manifest(root, snapshot_id)


def load_raw(root: Path, snapshot_id: str) -> dict[str, RawSeries]:
    """Read a snapshot's raw series back, exactly as they were downloaded."""
    manifest = read_manifest(root, snapshot_id)
    directory = root / snapshot_id
    raw = {}
    for entry in manifest["raw"]["series"]:
        name = entry["name"]
        parquet = directory / "raw" / f"{name}.parquet"
        if file_sha256(parquet) != entry["files"][0]["sha256"]:
            raise SnapshotError(f"raw/{name}.parquet does not match the manifest")
        original = directory / "raw" / f"{name}.csv"
        raw[name] = RawSeries(
            name=name,
            kind=entry["kind"],
            source=entry["source"],
            symbol=entry["symbol"],
            request=entry["request"],
            downloaded_utc=datetime.fromisoformat(entry["downloaded_utc"]),
            client=entry["client"],
            frame=pd.read_parquet(parquet),
            original=original.read_bytes() if original.is_file() else None,
        )
    return raw


@dataclass(frozen=True)
class Dataset:
    """The clean data one experiment is allowed to see."""

    snapshot_id: str
    experiment: str
    dates: ExperimentDates
    includes_holdout: bool
    calendar: pd.DatetimeIndex
    prices: pd.DataFrame
    vix: pd.DataFrame
    tbill: pd.DataFrame


def load_dataset(cfg: Config, *, include_holdout: bool = False) -> Dataset:
    """Load the snapshot pinned in ``cfg``, restricted to the experiment's window.

    No network access. Every file hash is verified first.

    By default the data stops at the session before the holdout start ``H``
    (rule H2): no holdout row is loaded at all. ``include_holdout=True`` is for
    the single, logged holdout run of milestone 9 and nothing else.
    """
    if cfg.data.snapshot_id is None:
        raise SnapshotError(
            "data.snapshot_id is not set in the config. Create a snapshot with "
            "'volengine snapshot create' and pin its identifier."
        )
    root = snapshots_root(cfg)
    manifest = _require_intact(root, cfg.data.snapshot_id)
    if settings_sha256(data_settings(cfg)) != manifest["data_settings_sha256"]:
        raise SnapshotError(
            f"the config's data settings differ from those snapshot {cfg.data.snapshot_id} "
            "was built with"
        )
    directory = root / cfg.data.snapshot_id / "clean"
    frames = {name: pd.read_parquet(directory / f"{name}.parquet") for name in CLEAN_FILES}
    calendar = pd.DatetimeIndex(frames["calendar"]["date"])
    dates = experiment_dates(calendar, cfg.data)
    end = dates.d_end if include_holdout else calendar[calendar < dates.holdout_start][-1]

    def window(frame: pd.DataFrame) -> pd.DataFrame:
        keep = (frame["date"] >= dates.start) & (frame["date"] <= end)
        return frame[keep].reset_index(drop=True)

    return Dataset(
        snapshot_id=cfg.data.snapshot_id,
        experiment=cfg.experiment,
        dates=dates,
        includes_holdout=include_holdout,
        calendar=calendar[(calendar >= dates.start) & (calendar <= end)],
        prices=window(frames["prices"]),
        vix=window(frames["vix"]),
        tbill=window(frames["tbill"]),
    )
