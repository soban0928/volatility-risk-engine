"""Feature assembly (specification 4.3) and feature-set artifacts.

Every feature for origin ``t`` is computed from data dated on or before ``t``:
trailing windows only, no centring, no backward filling, no full-sample
statistics. The forward target lives in :mod:`volengine.features.target`,
which this module does not import for feature construction.

Inputs are the clean tables of one experiment, as returned by
:func:`volengine.data.store.load_dataset`. The T-bill table is not an input:
no feature uses interest rates.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volengine.config import Config, DataConfig
from volengine.data.store import (
    Dataset,
    _environment,
    _parquet_bytes,
    _write_new,
    combined_sha256,
    file_sha256,
    frame_content_sha256,
    load_dataset,
)
from volengine.features import estimators as est
from volengine.features.target import build_targets

log = logging.getLogger(__name__)

FEATURES_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: int  # feature number in specification 4.3
    tier: str  # first tier that contains it: "close", "ohlc" or "full"
    window: int  # sessions of its input series ending at t (0 = same-day only)
    # Sessions after an asset's first price at which the feature can first be
    # defined. None when validity depends on other series (VIX history, other
    # assets) rather than on the asset's own inception.
    first_valid_offset: int | None
    definition: str  # A is the annualisation constant (252)


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("abs_ret", 1, "close", 1, 1, "sqrt(A) * |r_t|"),
    FeatureSpec("rv_5", 2, "close", 5, 5, "sqrt(A/5 * sum_{i=0..4} r_{t-i}^2)"),
    FeatureSpec("rv_22", 2, "close", 22, 22, "sqrt(A/22 * sum_{i=0..21} r_{t-i}^2)"),
    FeatureSpec("rv_66", 2, "close", 66, 66, "sqrt(A/66 * sum_{i=0..65} r_{t-i}^2)"),
    FeatureSpec("cumret_1", 3, "close", 1, 1, "r_t"),
    FeatureSpec("cumret_5", 3, "close", 5, 5, "sum_{i=0..4} r_{t-i}"),
    FeatureSpec("cumret_22", 3, "close", 22, 22, "sum_{i=0..21} r_{t-i}"),
    FeatureSpec(
        "downside_share_22",
        4,
        "close",
        22,
        22,
        "sum_{i=0..21} r_{t-i}^2 * 1[r_{t-i} < 0] / sum_{i=0..21} r_{t-i}^2",
    ),
    FeatureSpec(
        "drawdown_66", 5, "close", 66, 65, "P_t / max(P_{t-65} .. P_t) - 1, P = adjusted close"
    ),
    FeatureSpec("rv_ratio_5_22", 6, "close", 22, 22, "rv_5_t / rv_22_t"),
    FeatureSpec(
        "volvol_22",
        7,
        "close",
        26,
        26,
        "sample std (ddof 1) of ln(rv_5_s) over s = t-21 .. t",
    ),
    FeatureSpec(
        "pk_5",
        8,
        "ohlc",
        5,
        4,
        "sqrt(A * mean_{i=0..4} ln(H_{t-i}/L_{t-i})^2 / (4 ln 2)), adjusted H, L",
    ),
    FeatureSpec(
        "pk_22",
        8,
        "ohlc",
        22,
        21,
        "sqrt(A * mean_{i=0..21} ln(H_{t-i}/L_{t-i})^2 / (4 ln 2)), adjusted H, L",
    ),
    FeatureSpec(
        "gk_5",
        9,
        "ohlc",
        5,
        4,
        "sqrt(A * mean_{i=0..4} [0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2]_{t-i}), adjusted OHLC",
    ),
    FeatureSpec(
        "gk_22",
        9,
        "ohlc",
        22,
        21,
        "sqrt(A * mean_{i=0..21} [0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2]_{t-i}), adjusted OHLC",
    ),
    FeatureSpec(
        "log_volume_rel_22",
        10,
        "full",
        22,
        21,
        "ln(V_t / mean(V_{t-21} .. V_t)); NaN if V_t = 0",
    ),
    FeatureSpec("vix", 11, "full", 1, None, "VIX close on session t"),
    FeatureSpec("vix_rv22_ratio", 12, "full", 22, 22, "(VIX_t / 100) / rv_22_t (own asset)"),
    FeatureSpec("vix_change_5", 13, "full", 6, None, "VIX_t - VIX_{t-5}, in VIX points"),
    FeatureSpec("spy_rv_22", 14, "full", 22, None, "rv_22 of SPY on session t"),
    FeatureSpec(
        "xs_mean_rv_22",
        15,
        "full",
        22,
        None,
        "mean of rv_22_t over the nine original sector ETFs",
    ),
    FeatureSpec(
        "xs_dispersion_5",
        16,
        "full",
        5,
        None,
        "sample std (ddof 1) of cumret_5_t across the nine original sector ETFs",
    ),
    FeatureSpec(
        "xs_mean_corr_66",
        17,
        "full",
        66,
        None,
        "mean of the 36 pairwise Pearson correlations of r over s = t-65 .. t, nine ETFs",
    ),
)

# Robustness variant (specification F2): VIX lagged one session. Only VIX moves;
# the asset's own rv_22 stays at t.
VIX_LAG_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("vix_lag1", 11, "full_vixlag", 2, None, "VIX close on session t-1"),
    FeatureSpec(
        "vix_rv22_ratio_lag1", 12, "full_vixlag", 22, 22, "(VIX_{t-1} / 100) / rv_22_t (own asset)"
    ),
    FeatureSpec("vix_change_5_lag1", 13, "full_vixlag", 7, None, "VIX_{t-1} - VIX_{t-6}"),
)
ALL_FEATURES = FEATURES + VIX_LAG_FEATURES
FEATURE_NAMES = [f.name for f in ALL_FEATURES]

_VIX_SWAP = {
    "vix": "vix_lag1",
    "vix_rv22_ratio": "vix_rv22_ratio_lag1",
    "vix_change_5": "vix_change_5_lag1",
}


def _tier(*tiers: str) -> list[str]:
    return [f.name for f in FEATURES if f.tier in tiers]


TIERS: dict[str, list[str]] = {
    "close": _tier("close"),
    "ohlc": _tier("close", "ohlc"),
    "full": _tier("close", "ohlc", "full"),
    "full_vixlag": [_VIX_SWAP.get(name, name) for name in _tier("close", "ohlc", "full")],
}
# Which tier each XGBoost model in specification 4.2 receives.
MODEL_TIERS = {
    "xgb_close": "close",
    "xgb_close_asset": "close",
    "xgb_ohlc": "ohlc",
    "xgb_full": "full",
    "xgb_full_asset": "full",
}
VALID_COLUMNS = [f"valid_{tier}" for tier in TIERS]
FEATURE_COLUMNS = ["date", "ticker", *FEATURE_NAMES, *VALID_COLUMNS]


# --- assembly ---------------------------------------------------------------------


def to_wide(
    prices: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: list[str], column: str
) -> np.ndarray:
    """One column of the long panel as a ``(sessions, tickers)`` array.

    Sessions before a ticker's first row, and tickers with no rows yet, are
    NaN. Nothing is filled.
    """
    wide = prices.pivot(index="date", columns="ticker", values=column).astype("float64")
    return wide.reindex(index=calendar, columns=tickers).to_numpy(dtype="float64")


def _column(values: np.ndarray, n_tickers: int) -> np.ndarray:
    """A per-session series repeated for every ticker."""
    return np.repeat(np.asarray(values, dtype="float64")[:, None], n_tickers, axis=1)


def compute_feature_arrays(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    data: DataConfig,
    annualisation: int,
) -> dict[str, np.ndarray]:
    """Every feature as a ``(sessions, tickers)`` array, tickers in config order."""
    tickers = list(data.tickers)
    unknown = sorted(set(prices["ticker"].unique()) - set(tickers))
    if unknown:
        raise ValueError(f"prices contain tickers not in the config: {unknown}")
    if not pd.DatetimeIndex(vix["date"]).equals(calendar):
        raise ValueError("VIX table is not aligned with the calendar")
    k = len(tickers)
    ann = annualisation

    r = to_wide(prices, calendar, tickers, "log_return")
    p = to_wide(prices, calendar, tickers, "adj_close")
    # Range estimators use only bars that passed the OHLC checks (low <= open,
    # close <= high). An invalid bar gives missing range features; it is
    # never repaired.
    bar_ok = to_wide(prices, calendar, tickers, "ohlc_valid") == 1.0
    o = np.where(bar_ok, to_wide(prices, calendar, tickers, "adj_open"), np.nan)
    h = np.where(bar_ok, to_wide(prices, calendar, tickers, "adj_high"), np.nan)
    lo = np.where(bar_ok, to_wide(prices, calendar, tickers, "adj_low"), np.nan)
    v = to_wide(prices, calendar, tickers, "volume")

    rv5 = est.realised_vol(r, 5, ann)
    rv22 = est.realised_vol(r, 22, ann)
    cumret5 = est.window_sum(r, 5)

    vix_t = _column(vix["vix_close"].to_numpy(), k)
    vix_l1 = est.lag(vix_t, 1)

    nine = [tickers.index(t) for t in data.cross_section_tickers]
    market = tickers.index(data.market_ticker)

    out = {
        "abs_ret": np.sqrt(ann) * np.abs(r),
        "rv_5": rv5,
        "rv_22": rv22,
        "rv_66": est.realised_vol(r, 66, ann),
        "cumret_1": r.copy(),
        "cumret_5": cumret5,
        "cumret_22": est.window_sum(r, 22),
        "downside_share_22": est.downside_share(r, 22),
        "drawdown_66": est.drawdown(p, 66),
        "rv_ratio_5_22": est.safe_divide(rv5, rv22),
        "volvol_22": est.vol_of_vol(r, 5, 22, ann),
        "pk_5": est.parkinson_vol(h, lo, 5, ann),
        "pk_22": est.parkinson_vol(h, lo, 22, ann),
        "gk_5": est.garman_klass_vol(o, h, lo, p, 5, ann),
        "gk_22": est.garman_klass_vol(o, h, lo, p, 22, ann),
        "log_volume_rel_22": est.log_relative_volume(v, 22),
        "vix": vix_t,
        "vix_rv22_ratio": est.safe_divide(vix_t / 100.0, rv22),
        "vix_change_5": vix_t - est.lag(vix_t, 5),
        "spy_rv_22": _column(rv22[:, market], k),
        "xs_mean_rv_22": _column(est.cross_sectional_mean(rv22[:, nine]), k),
        "xs_dispersion_5": _column(est.cross_sectional_std(cumret5[:, nine]), k),
        "xs_mean_corr_66": _column(est.mean_pairwise_correlation(r[:, nine], 66), k),
        "vix_lag1": vix_l1,
        "vix_rv22_ratio_lag1": est.safe_divide(vix_l1 / 100.0, rv22),
        "vix_change_5_lag1": vix_l1 - est.lag(vix_t, 6),
    }
    assert list(out) == FEATURE_NAMES
    return out


def build_features(
    prices: pd.DataFrame,
    vix: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    data: DataConfig,
    annualisation: int,
) -> pd.DataFrame:
    """Long feature table: one row per row of ``prices``, in the same order."""
    arrays = compute_feature_arrays(prices, vix, calendar, data, annualisation)
    tickers = list(data.tickers)
    date_pos = calendar.get_indexer(prices["date"])
    ticker_pos = pd.Index(tickers).get_indexer(prices["ticker"])
    if (date_pos < 0).any() or (ticker_pos < 0).any():
        raise ValueError("prices contain dates or tickers outside the calendar or config")

    table = pd.DataFrame(
        {
            "date": prices["date"].to_numpy(),
            "ticker": prices["ticker"].astype("str").to_numpy(),
        }
    )
    for name in FEATURE_NAMES:
        table[name] = arrays[name][date_pos, ticker_pos]
    values = table[FEATURE_NAMES]
    if np.isinf(values.to_numpy()).any():
        raise AssertionError("a feature produced an infinite value")  # guarded by construction
    for tier, columns in TIERS.items():
        table[f"valid_{tier}"] = values[columns].notna().all(axis=1).to_numpy()
    table["ticker"] = table["ticker"].astype("str")
    return table[FEATURE_COLUMNS]


def returns_wide(
    prices: pd.DataFrame, calendar: pd.DatetimeIndex, tickers: list[str]
) -> pd.DataFrame:
    return pd.DataFrame(
        to_wide(prices, calendar, tickers, "log_return"), index=calendar, columns=tickers
    )


@dataclass(frozen=True)
class FeatureSet:
    features: pd.DataFrame
    targets: pd.DataFrame


def build_feature_set(cfg: Config, dataset: Dataset) -> FeatureSet:
    """Features and targets for every (session, ticker) row of an experiment's data.

    Feature construction and target construction receive the same inputs but
    run independently; neither reads the other's output.
    """
    features = build_features(
        dataset.prices, dataset.vix, dataset.calendar, cfg.data, cfg.target.annualisation
    )
    targets = build_targets(
        returns_wide(dataset.prices, dataset.calendar, list(cfg.data.tickers)),
        dataset.prices[["date", "ticker"]],
        cfg.target.horizon,
        cfg.target.annualisation,
    )
    return FeatureSet(features, targets)


# --- artifacts --------------------------------------------------------------------


class FeatureSetError(RuntimeError):
    """A stored feature set is missing, altered, or differs from a rebuild."""


def features_root(cfg: Config) -> Path:
    return Path(cfg.paths.artifacts_dir) / "features"


def feature_set_id(cfg: Config, includes_holdout: bool) -> str:
    mode = "holdout" if includes_holdout else "dev"
    return f"{cfg.experiment}-{cfg.config_hash()[:12]}-{mode}"


def _git_state() -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(dirty)}


def _feature_specs_json() -> list[dict[str, Any]]:
    return [
        {
            "name": f.name,
            "group": f.group,
            "tier": f.tier,
            "window": f.window,
            "first_valid_offset": f.first_valid_offset,
            "definition": f.definition,
        }
        for f in ALL_FEATURES
    ]


def write_feature_set(
    cfg: Config,
    dataset: Dataset,
    feature_set: FeatureSet,
    report: str,
    *,
    created_utc: datetime | None = None,
) -> tuple[str, bool]:
    """Write a feature set once. Returns ``(identifier, written)``.

    If a feature set with the same identifier exists, nothing is written: its
    content hashes are compared with the new build, and a mismatch raises
    :class:`FeatureSetError` (the code changed; delete the old set by hand).
    ``written`` is ``False`` when an identical set was already there.
    """
    identifier = feature_set_id(cfg, dataset.includes_holdout)
    directory = features_root(cfg) / identifier
    hashes = {
        "features": frame_content_sha256(feature_set.features),
        "targets": frame_content_sha256(feature_set.targets),
    }
    if directory.exists():
        stored = read_feature_manifest(cfg, identifier)["content_sha256"]
        if stored != hashes:
            raise FeatureSetError(
                f"feature set {identifier} exists with different content; "
                "it was built by different code. Remove it by hand to rebuild."
            )
        return identifier, False

    directory.mkdir(parents=True)
    files = {}
    for name in ("features", "targets"):
        path = directory / f"{name}.parquet"
        _write_new(path, _parquet_bytes(getattr(feature_set, name), index=False))
        files[name] = {"path": path.name, "sha256": file_sha256(path)}
    report_path = directory / "feature_report.md"
    _write_new(report_path, report.encode("utf-8"))
    files["report"] = {"path": report_path.name, "sha256": file_sha256(report_path)}

    manifest = {
        "schema_version": FEATURES_SCHEMA_VERSION,
        "feature_set_id": identifier,
        "created_utc": (created_utc or datetime.now(UTC)).isoformat(),
        "experiment": cfg.experiment,
        "config_hash": cfg.config_hash(),
        "snapshot_id": dataset.snapshot_id,
        "includes_holdout": dataset.includes_holdout,
        "dates": {
            "experiment_start": str(dataset.dates.start.date()),
            "first_session": str(dataset.calendar[0].date()),
            "last_session": str(dataset.calendar[-1].date()),
            "holdout_start": str(dataset.dates.holdout_start.date()),
        },
        "rows": {
            "features": len(feature_set.features),
            "targets": len(feature_set.targets),
        },
        "features": _feature_specs_json(),
        "tiers": TIERS,
        "model_tiers": MODEL_TIERS,
        "content_sha256": hashes,
        "dataset_sha256": combined_sha256(hashes),
        "files": files,
        "code": _git_state(),
        "environment": _environment(),
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    log.info("wrote feature set %s", identifier)
    return identifier, True


def read_feature_manifest(cfg: Config, identifier: str) -> dict[str, Any]:
    path = features_root(cfg) / identifier / "manifest.json"
    if not path.is_file():
        raise FeatureSetError(f"feature set {identifier} not found under {features_root(cfg)}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_set(cfg: Config, *, include_holdout: bool = False) -> FeatureSet:
    """Read a stored feature set after checking every file hash and its provenance."""
    identifier = feature_set_id(cfg, include_holdout)
    manifest = read_feature_manifest(cfg, identifier)
    if (
        manifest["config_hash"] != cfg.config_hash()
        or manifest["snapshot_id"] != cfg.data.snapshot_id
    ):
        raise FeatureSetError(
            f"feature set {identifier} was built from a different config or snapshot"
        )
    directory = features_root(cfg) / identifier
    for entry in manifest["files"].values():
        if file_sha256(directory / entry["path"]) != entry["sha256"]:
            raise FeatureSetError(f"{identifier}/{entry['path']} does not match its manifest")
    return FeatureSet(
        pd.read_parquet(directory / "features.parquet"),
        pd.read_parquet(directory / "targets.parquet"),
    )


def build_and_store(
    cfg: Config, include_holdout: bool = False
) -> tuple[str, bool, FeatureSet, Dataset]:
    """Load the pinned snapshot, build, report, store.

    Development data only by default; ``include_holdout`` is for the single,
    authorised holdout run (``docs/HOLDOUT_PROTOCOL.md``).
    """
    from volengine.features.quality import build_feature_report

    dataset = load_dataset(cfg, include_holdout=include_holdout)
    feature_set = build_feature_set(cfg, dataset)
    report = build_feature_report(cfg, dataset, feature_set)
    identifier, written = write_feature_set(cfg, dataset, feature_set, report)
    return identifier, written, feature_set, dataset


def feature_summary(feature_set: FeatureSet) -> Mapping[str, int]:
    """Usable rows (valid tier and target available) per tier."""
    ok = feature_set.targets["status"].to_numpy() == "ok"
    return {
        tier: int((feature_set.features[f"valid_{tier}"].to_numpy() & ok).sum()) for tier in TIERS
    }
