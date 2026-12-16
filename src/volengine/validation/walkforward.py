"""Walk-forward loop and the write-once out-of-sample prediction store.

For each refit ``R`` in the global schedule:

1. training rows = training-eligible rows of active assets with
   ``target_end_date <= R`` (the only place outcomes enter);
2. every model is fitted on them;
3. every model forecasts the origins of the refit's block for active assets,
   from feature rows only (no target column is passed).

Every row of the feature table gets, per model, either a forecast or a
recorded reason for having none. Predictions of each model are stored
separately, so the common evaluation set can be recomputed when more models
exist. In-sample fitted values are never produced.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volengine.config import Config
from volengine.data.store import (
    _environment,
    _parquet_bytes,
    _write_new,
    file_sha256,
    frame_content_sha256,
)
from volengine.features.build import FeatureSet, _git_state, feature_set_id
from volengine.validation.splits import Refit, schedule_for, training_mask

log = logging.getLogger(__name__)

PREDICTIONS_SCHEMA_VERSION = 1
# Schema 2 (milestone 4): a model may add columns after PREDICTION_COLUMNS,
# listed in its ``extra_columns`` attribute and in the manifest (GARCH's
# one-step variance and parameter provenance). Schema-1 artifacts are unchanged.
PREDICTIONS_SCHEMA_VERSION_EXTRA = 2
PREDICTION_COLUMNS = [
    "experiment",
    "model",
    "role",
    "ticker",
    "date",
    "refit_date",
    "V",
    "floored",
    "train_rows",
    "train_last_target_end",
    "feature_set_id",
    "config_hash",
]
# Why a model has no forecast for a (ticker, date) row of the feature table.
BEFORE_FIRST_REFIT = "before_first_refit"
ASSET_NOT_ELIGIBLE = "asset_not_eligible"  # fewer than min_train_rows eligible rows at R
FIT_FAILED = "fit_failed"
INPUTS_MISSING = "inputs_missing"  # the model's own inputs at t are missing (or in burn-in)
REASONS = (BEFORE_FIRST_REFIT, ASSET_NOT_ELIGIBLE, FIT_FAILED, INPUTS_MISSING)
TARGET_COLUMNS = ("rvar", "rv", "log_rv", "status")


@dataclass(frozen=True)
class ModelRun:
    model: str
    role: str
    predictions: pd.DataFrame  # PREDICTION_COLUMNS
    no_forecast: pd.DataFrame  # ticker, date, refit_date, reason
    fits: pd.DataFrame  # one row per refit and fitted unit
    seconds: float


def run_walkforward(
    cfg: Config,
    feature_set: FeatureSet,
    calendar: pd.DatetimeIndex,
    models,
    holdout: bool = False,
) -> list[ModelRun]:
    """Run ``models`` over the global schedule. ``holdout``: full-calendar feature set."""
    features = feature_set.features.reset_index(drop=True)
    targets = feature_set.targets.reset_index(drop=True)
    refits = schedule_for(cfg, features, targets, calendar)
    fsid = feature_set_id(cfg, includes_holdout=holdout)
    train_frame = features.assign(
        rvar=targets["rvar"].to_numpy(), target_end_date=targets["target_end_date"].to_numpy()
    )
    return [
        _run_model(cfg, features, targets, train_frame, refits, model, fsid, calendar)
        for model in models
    ]


def window_start(calendar: pd.DatetimeIndex, refit_date, horizon: int, sessions: int):
    """First origin of a rolling training window of ``sessions`` label-matured sessions at ``R``.

    The window is ``calendar[r - horizon - sessions + 1] .. calendar[r - horizon]``
    (the latest origin whose label is known at ``R`` is ``r - horizon``).
    """
    r = calendar.get_loc(refit_date)
    return calendar[max(0, r - horizon - sessions + 1)]


def _run_model(
    cfg, features, targets, train_frame, refits: list[Refit], model, fsid, calendar=None
) -> ModelRun:
    start = time.perf_counter()
    model.prepare(features)
    dates = features["date"].to_numpy()
    tickers = features["ticker"].to_numpy()
    reason = np.full(len(features), BEFORE_FIRST_REFIT, dtype=object)
    refit_of = np.full(len(features), np.datetime64("NaT", "ns"))
    parts, fits = [], []
    for refit in refits:
        in_block = (dates >= np.datetime64(refit.block[0])) & (
            dates <= np.datetime64(refit.block[-1])
        )
        refit_of[in_block] = np.datetime64(refit.date)
        reason[in_block] = ASSET_NOT_ELIGIBLE
        train = train_frame[training_mask(features, targets, refit)]
        window = getattr(model, "train_window", None)  # rolling robustness models (V4)
        if window:
            first = window_start(calendar, refit.date, cfg.target.horizon, window)
            train = train[train["date"] >= first]
        records = model.fit(train, refit.date)
        fits.extend(records)
        failed = {r["unit"] for r in records if str(r["status"]).startswith("failed")}
        origins = in_block & np.isin(tickers, refit.active)
        if not origins.any():
            continue
        block = features[origins]
        out = model.predict(block)
        ok = out["V"].notna().to_numpy()
        unit = np.full(len(block), "*") if model.pooled else block["ticker"].to_numpy()
        fit_failed = np.isin(unit, list(failed))
        idx = np.flatnonzero(origins)
        reason[idx] = np.where(ok, "", np.where(fit_failed, FIT_FAILED, INPUTS_MISSING))
        stats = _train_stats(train, model.pooled)
        made = block[ok]
        if len(made):
            keys = ["*"] * len(made) if model.pooled else made["ticker"].tolist()
            parts.append(
                pd.DataFrame(
                    {
                        "experiment": cfg.experiment,
                        "model": model.name,
                        "role": model.role,
                        "ticker": made["ticker"].to_numpy(),
                        "date": made["date"].to_numpy(),
                        "refit_date": refit.date,
                        "V": out.loc[made.index, "V"].to_numpy(),
                        "floored": out.loc[made.index, "floored"].to_numpy(bool),
                        "train_rows": [stats[k][0] for k in keys],
                        "train_last_target_end": [stats[k][1] for k in keys],
                        "feature_set_id": fsid,
                        "config_hash": cfg.config_hash(),
                        **{
                            c: out.loc[made.index, c].to_numpy()
                            for c in getattr(model, "extra_columns", ())
                        },
                    }
                )
            )
    extras = tuple(getattr(model, "extra_columns", ()))
    predictions = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame({c: pd.Series(dtype="object") for c in [*PREDICTION_COLUMNS, *extras]})
    )
    predictions = _typed(predictions, extras)
    missing = reason != ""
    no_forecast = pd.DataFrame(
        {
            "ticker": pd.array(tickers[missing], dtype="str"),
            "date": dates[missing],
            "refit_date": refit_of[missing],
            "reason": pd.array(reason[missing].astype(str), dtype="str"),
        }
    )
    fits_frame = pd.DataFrame(
        fits,
        columns=[
            "model",
            "refit_date",
            "unit",
            "status",
            "n_rows",
            "rank",
            "condition",
            "floor",
            "coefficients",
        ],
    ).astype(
        {
            "model": "str",
            "unit": "str",
            "status": "str",
            "n_rows": "int64",
            "rank": "float64",
            "condition": "float64",
            "floor": "float64",
            "coefficients": "str",
        }
    )
    fits_frame["refit_date"] = pd.to_datetime(fits_frame["refit_date"]).astype("datetime64[ns]")
    if (predictions["V"] <= 0).any() or not np.isfinite(predictions["V"]).all():
        raise AssertionError(
            f"{model.name} produced a non-positive or non-finite variance forecast"
        )
    seconds = time.perf_counter() - start
    log.info(
        "%s: %d forecasts, %d refits, %.1fs", model.name, len(predictions), len(refits), seconds
    )
    return ModelRun(model.name, model.role, predictions, no_forecast, fits_frame, seconds)


def _train_stats(train: pd.DataFrame, pooled: bool) -> dict[str, tuple[int, pd.Timestamp]]:
    """Rows used and latest label maturity, per fitted unit."""
    if pooled:
        return {"*": (len(train), train["target_end_date"].max())}
    grouped = train.groupby("ticker", sort=False)["target_end_date"]
    return {
        t: (int(n), m)
        for t, n, m in zip(grouped.size().index, grouped.size(), grouped.max(), strict=True)
    }


EXTRA_DTYPES = {
    "var_1d": "float64",
    "param_date": "datetime64[ns]",
    "params_reused": "bool",
    "param_age": "int64",
    "est_rows": "int64",
    # XGBoost (milestone 5)
    "tier": "str",
    "target": "str",
    "grid_date": "datetime64[ns]",
    "max_depth": "int64",
    "min_child_weight": "float64",
    "learning_rate": "float64",
    "n_rounds": "int64",
    "smear": "float64",
    "train_rows_used": "int64",
}


def _typed(frame: pd.DataFrame, extras: tuple[str, ...] = ()) -> pd.DataFrame:
    frame = frame[[*PREDICTION_COLUMNS, *extras]].copy()
    for column in extras:
        dtype = EXTRA_DTYPES.get(column, "float64")
        if dtype.startswith("datetime"):
            frame[column] = pd.to_datetime(frame[column]).astype(dtype)
        else:
            frame[column] = frame[column].astype(dtype)
    for column in ("experiment", "model", "role", "ticker", "feature_set_id", "config_hash"):
        frame[column] = frame[column].astype("str")
    for column in ("date", "refit_date", "train_last_target_end"):
        frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    frame["V"] = frame["V"].astype("float64")
    frame["floored"] = frame["floored"].astype(bool)
    frame["train_rows"] = frame["train_rows"].astype("int64")
    return frame


# --- storage ----------------------------------------------------------------------


class PredictionStoreError(RuntimeError):
    """A stored prediction set is missing, altered, or differs from a rerun."""


def predictions_root(cfg: Config, holdout: bool = False) -> Path:
    return (
        Path(cfg.paths.artifacts_dir)
        / "predictions"
        / feature_set_id(cfg, includes_holdout=holdout)
    )


def write_model_run(
    cfg: Config, feature_manifest: dict[str, Any], run: ModelRun, holdout: bool = False
) -> tuple[Path, bool]:
    """Write one model's predictions once. Returns ``(directory, written)``.

    An existing directory is compared by content hash; a difference raises.
    """
    if feature_manifest.get("includes_holdout", False) != holdout:
        raise PredictionStoreError("feature set and prediction store disagree on the holdout mode")
    directory = predictions_root(cfg, holdout) / run.model
    tables = {"predictions": run.predictions, "no_forecast": run.no_forecast, "fits": run.fits}
    hashes = {name: frame_content_sha256(frame) for name, frame in tables.items()}
    if directory.exists():
        stored = read_model_manifest(cfg, run.model, holdout)["content_sha256"]
        if stored != hashes:
            raise PredictionStoreError(
                f"predictions for {run.model} exist with different content; "
                "remove them by hand to rerun"
            )
        return directory, False
    directory.mkdir(parents=True)
    files = {}
    for name, frame in tables.items():
        path = directory / f"{name}.parquet"
        _write_new(path, _parquet_bytes(frame, index=False))
        files[name] = {"path": path.name, "sha256": file_sha256(path)}
    extra = [c for c in run.predictions.columns if c not in PREDICTION_COLUMNS]
    manifest = {
        "schema_version": PREDICTIONS_SCHEMA_VERSION_EXTRA if extra else PREDICTIONS_SCHEMA_VERSION,
        **({"extra_columns": extra} if extra else {}),
        "created_utc": datetime.now(UTC).isoformat(),
        "experiment": cfg.experiment,
        "model": run.model,
        "role": run.role,
        "config_hash": cfg.config_hash(),
        "feature_set_id": feature_manifest["feature_set_id"],
        "feature_set_sha256": feature_manifest["dataset_sha256"],
        "snapshot_id": feature_manifest["snapshot_id"],
        "includes_holdout": holdout,
        "rows": {name: len(frame) for name, frame in tables.items()},
        "content_sha256": hashes,
        "files": files,
        "runtime_seconds": round(run.seconds, 3),
        "code": _git_state(),
        "environment": _environment(),
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    )
    return directory, True


def read_model_manifest(cfg: Config, model: str, holdout: bool = False) -> dict[str, Any]:
    path = predictions_root(cfg, holdout) / model / "manifest.json"
    if not path.is_file():
        raise PredictionStoreError(
            f"no stored predictions for {model} under {predictions_root(cfg, holdout)}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_run(cfg: Config, model: str, holdout: bool = False) -> ModelRun:
    """Read one model's stored predictions after verifying hashes and provenance."""
    manifest = read_model_manifest(cfg, model, holdout)
    if manifest["config_hash"] != cfg.config_hash():
        raise PredictionStoreError(f"predictions for {model} were made with a different config")
    if manifest.get("includes_holdout", False) != holdout:
        raise PredictionStoreError(f"predictions for {model} are not in the requested mode")
    directory = predictions_root(cfg, holdout) / model
    frames = {}
    for name, entry in manifest["files"].items():
        path = directory / entry["path"]
        if file_sha256(path) != entry["sha256"]:
            raise PredictionStoreError(f"{path} does not match its manifest")
        frames[name] = pd.read_parquet(path)
    return ModelRun(
        model,
        manifest["role"],
        frames["predictions"],
        frames["no_forecast"],
        frames["fits"],
        manifest["runtime_seconds"],
    )


def stored_models(cfg: Config, holdout: bool = False) -> list[str]:
    root = predictions_root(cfg, holdout)
    return (
        sorted(p.name for p in root.iterdir() if (p / "manifest.json").is_file())
        if root.exists()
        else []
    )
