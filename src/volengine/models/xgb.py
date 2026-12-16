"""XGBoost forecasting models (specification 4.2 M2, M3, M4, M6; ``docs/XGBOOST.md``).

One implementation, parameterised by feature tier, pooled or per-asset fitting,
target form, optional asset encoding and an optional rolling training window.

At every refit ``R`` (calendar position ``r``) and fitted unit:

- validation tail: training rows dated ``calendar[r-h-T+1] .. calendar[r-h]``;
- fitting portion: training rows with ``target_end_date <= calendar[r-h-T+1]``;
- on reselection refits every grid point is fitted on the fitting portion with
  early stopping on the tail and scored by tail QLIKE after smearing; otherwise
  only the kept grid point is (re)fitted to re-choose the round count and ``c``;
- the final model is refitted on all training rows with that round count.

Only labels known at ``R`` are used. The tail is the only data used for early
stopping, grid selection and smearing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from volengine.features.build import TIERS
from volengine.models.base import PRIMARY, ROBUSTNESS, SECONDARY

TARGET_FORMS = ("log_rv", "log_ratio")
# The 5.4 decision (``docs/CHANGELOG_SPEC.md``). None until it has been made: the
# models that depend on it cannot be built before then.
TARGET_FORM: str | None = "log_ratio"  # decided 2026-12-11 on experiment A (5.4)
EXTRA_COLUMNS = (
    "tier",
    "target",
    "grid_date",
    "max_depth",
    "min_child_weight",
    "learning_rate",
    "n_rounds",
    "smear",
    "train_rows_used",
)


@dataclass(frozen=True)
class GridPoint:
    max_depth: int
    min_child_weight: float
    learning_rate: float

    def as_dict(self) -> dict[str, float]:
        return {
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "learning_rate": self.learning_rate,
        }


def grid(xgb_cfg) -> list[GridPoint]:
    """The M3 grid in tie-break order: depth ascending, min_child_weight descending,
    learning rate ascending (simplest model first)."""
    return [
        GridPoint(int(d), float(m), float(lr))
        for d, m, lr in product(
            sorted(xgb_cfg.max_depth),
            sorted(xgb_cfg.min_child_weight, reverse=True),
            sorted(xgb_cfg.learning_rate),
        )
    ]


def qlike(rvar: np.ndarray, v: np.ndarray) -> float:
    ratio = rvar / v
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def select(results: list[dict[str, Any]]) -> int:
    """Index of the lowest tail QLIKE; exact ties keep the earlier (simpler) grid point."""
    best = 0
    for i, r in enumerate(results):
        if r["tail_qlike"] < results[best]["tail_qlike"]:
            best = i
    return best


def smearing(rvar: np.ndarray, log_vol: np.ndarray) -> float:
    """Duan's factor ``mean(RVar / exp(2 * log_vol))`` (M2)."""
    return float(np.mean(rvar / np.exp(2.0 * log_vol)))


def target_and_offset(frame: pd.DataFrame, form: str) -> tuple[np.ndarray | None, np.ndarray]:
    """Fitted variable ``y`` (if ``rvar`` is present) and offset ``o`` with ``ln RV = y + o``."""
    if form not in TARGET_FORMS:
        raise ValueError(f"unknown target form {form!r}")
    offset = (
        np.log(frame["rv_22"].to_numpy("float64")) if form == "log_ratio" else np.zeros(len(frame))
    )
    y = None
    if "rvar" in frame:
        y = 0.5 * np.log(frame["rvar"].to_numpy("float64")) - offset
    return y, offset


def inverse(y_hat: np.ndarray, offset: np.ndarray, smear: float) -> np.ndarray:
    """``V = c * exp(2 (y_hat + o))``: annualised five-session variance."""
    return smear * np.exp(2.0 * (y_hat + offset))


@dataclass
class UnitState:
    booster: Any
    point: GridPoint
    grid_date: pd.Timestamp
    n_rounds: int
    smear: float
    train_rows: int
    importance: dict[str, float] = field(default_factory=dict)


class Xgb:
    """A pooled or per-asset XGBoost variance forecaster for one feature tier."""

    extra_columns = EXTRA_COLUMNS

    def __init__(
        self,
        name: str,
        role: str,
        tier: str,
        pooled: bool,
        target: str,
        xgb_cfg,
        seed: int,
        horizon: int = 5,
        tail_sessions: int = 252,
        refit_every: int = 21,
        asset_encoding: tuple[str, ...] | None = None,
        train_window: int | None = None,
    ) -> None:
        if target not in TARGET_FORMS:
            raise ValueError(f"unknown target form {target!r}")
        if xgb_cfg.reselect_every % refit_every:
            raise ValueError("reselect_every must be a multiple of refit_every")
        self.name, self.role, self.tier, self.pooled, self.target = (
            name,
            role,
            tier,
            pooled,
            target,
        )
        self.features = list(TIERS[tier])
        self.asset_encoding = asset_encoding
        self.columns = self.features + [f"asset_{t}" for t in (asset_encoding or ())]
        self.valid_column = f"valid_{tier}"
        self.grid = grid(xgb_cfg)
        self.cfg = xgb_cfg
        self.seed = seed
        self.horizon = horizon
        self.tail_sessions = tail_sessions
        self.reselect_refits = xgb_cfg.reselect_every // refit_every
        self.train_window = train_window
        self._units: dict[str, UnitState] = {}
        self._k = -1  # index of the current refit in the global schedule

    # -- helpers ---------------------------------------------------------------------
    def prepare(self, features: pd.DataFrame) -> None:
        self._calendar = pd.DatetimeIndex(np.sort(features["date"].unique()))
        self._units = {}
        self._k = -1

    def design(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.features].to_numpy("float64")
        if self.asset_encoding:
            tickers = frame["ticker"].to_numpy()
            onehot = np.column_stack(
                [(tickers == t).astype("float64") for t in self.asset_encoding]
            )
            x = np.column_stack([x, onehot])
        if not np.isfinite(x).all():
            raise AssertionError(f"{self.name}: missing or non-finite input passed to XGBoost")
        return x

    def params(self, point: GridPoint) -> dict[str, Any]:
        return {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "max_bin": 256,
            "nthread": 1,
            "seed": self.seed,
            "subsample": self.cfg.subsample,
            "colsample_bytree": self.cfg.colsample_bytree,
            "max_depth": point.max_depth,
            "min_child_weight": point.min_child_weight,
            "eta": point.learning_rate,
            "verbosity": 0,
        }

    def tail_bounds(self, refit_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        r = self._calendar.get_loc(refit_date)
        last = r - self.horizon
        first = last - self.tail_sessions + 1
        if first < 0:
            raise ValueError("not enough sessions before the refit date for the validation tail")
        return self._calendar[first], self._calendar[last]

    # -- fitting ---------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        self._k += 1
        if self.tier == "full_vixlag":
            train = train[train[self.valid_column].to_numpy(bool)]
        if self.pooled:
            units = [("*", train)]
        else:
            units = [(t, g) for t, g in train.groupby("ticker", sort=True)]
        records = []
        for unit, rows in units:
            if not self.pooled and rows["ticker"].nunique() != 1:
                raise AssertionError("per-asset unit with rows of more than one asset")
            records.append(self._fit_unit(unit, rows, refit_date))
        return records

    def _fit_unit(self, unit: str, rows: pd.DataFrame, refit_date) -> dict[str, Any]:
        import xgboost as xgb

        tail_first, tail_last = self.tail_bounds(refit_date)
        dates = rows["date"].to_numpy()
        ends = rows["target_end_date"].to_numpy()
        tail = (dates >= np.datetime64(tail_first)) & (dates <= np.datetime64(tail_last))
        fitp = ends <= np.datetime64(tail_first)
        info: dict[str, Any] = {
            "tier": self.tier,
            "target": self.target,
            "fit_first": None,
            "fit_last": None,
            "fit_rows": int(fitp.sum()),
            "fit_last_target_end": None,
            "tail_first": str(tail_first.date()),
            "tail_last": str(tail_last.date()),
            "tail_rows": int(tail.sum()),
            "final_rows": len(rows),
        }
        if not fitp.any() or not tail.any():
            self._units.pop(unit, None)
            return self._record(refit_date, unit, "failed: empty fitting portion or tail", 0, info)
        info["fit_first"] = str(pd.Timestamp(dates[fitp].min()).date())
        info["fit_last"] = str(pd.Timestamp(dates[fitp].max()).date())
        info["fit_last_target_end"] = str(pd.Timestamp(ends[fitp].max()).date())
        y, offset = target_and_offset(rows, self.target)
        x = self.design(rows)
        names = self.columns
        d_fit = xgb.DMatrix(x[fitp], label=y[fitp], feature_names=names, nthread=1)
        d_tail = xgb.DMatrix(x[tail], label=y[tail], feature_names=names, nthread=1)
        rvar_tail = rows["rvar"].to_numpy("float64")[tail]
        reselect = self._k % self.reselect_refits == 0 or unit not in self._units
        candidates = self.grid if reselect else [self._units[unit].point]
        results = []
        for point in candidates:
            booster = xgb.train(
                self.params(point),
                d_fit,
                num_boost_round=self.cfg.max_rounds,
                evals=[(d_tail, "tail")],
                early_stopping_rounds=self.cfg.early_stopping_rounds,
                verbose_eval=False,
            )
            n_star = int(booster.best_iteration) + 1
            y_tail = booster.predict(d_tail, iteration_range=(0, n_star))
            c = smearing(rvar_tail, y_tail + offset[tail])
            results.append(
                {
                    **point.as_dict(),
                    "n_rounds": n_star,
                    "at_cap": n_star >= self.cfg.max_rounds,
                    "tail_rmse": float(booster.best_score),
                    "smear": c,
                    "tail_qlike": qlike(rvar_tail, inverse(y_tail, offset[tail], c)),
                }
            )
        best = select(results)
        chosen = results[best]
        point = candidates[best]
        grid_date = refit_date if reselect else self._units[unit].grid_date
        d_all = xgb.DMatrix(x, label=y, feature_names=names, nthread=1)
        final = xgb.train(self.params(point), d_all, num_boost_round=chosen["n_rounds"])
        gain = final.get_score(importance_type="total_gain")
        total = sum(gain.values()) or 1.0
        importance = {k: gain.get(k, 0.0) / total for k in names}
        self._units[unit] = UnitState(
            final, point, grid_date, chosen["n_rounds"], chosen["smear"], len(rows), importance
        )
        info.update(
            reselected=reselect,
            grid_date=str(pd.Timestamp(grid_date).date()),
            selected=point.as_dict(),
            n_rounds=chosen["n_rounds"],
            smear=chosen["smear"],
            tail_qlike=chosen["tail_qlike"],
            candidates=results,
            importance=importance,
        )
        return self._record(refit_date, unit, "ok", len(rows), info)

    def _record(self, refit_date, unit, status, n_rows, info) -> dict[str, Any]:
        return {
            "model": self.name,
            "refit_date": refit_date,
            "unit": unit,
            "status": status,
            "n_rows": int(n_rows),
            "rank": None,
            "condition": None,
            "floor": None,
            "coefficients": json.dumps(info),
        }

    # -- forecasting -----------------------------------------------------------------
    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        import xgboost as xgb

        out = pd.DataFrame(
            {
                "V": np.nan,
                "floored": False,
                "tier": self.tier,
                "target": self.target,
                "grid_date": pd.Series(pd.NaT, index=origins.index, dtype="datetime64[ns]"),
                "max_depth": -1,
                "min_child_weight": np.nan,
                "learning_rate": np.nan,
                "n_rounds": -1,
                "smear": np.nan,
                "train_rows_used": -1,
            },
            index=origins.index,
        )
        valid = origins[self.valid_column].to_numpy(bool)
        keys = np.full(len(origins), "*") if self.pooled else origins["ticker"].to_numpy()
        for unit, state in self._units.items():
            mask = valid & (keys == unit)
            if not mask.any():
                continue
            rows = origins[mask]
            _, offset = target_and_offset(rows, self.target)
            dm = xgb.DMatrix(self.design(rows), feature_names=self.columns, nthread=1)
            y_hat = state.booster.predict(dm)
            idx = rows.index
            out.loc[idx, "V"] = inverse(y_hat, offset, state.smear)
            out.loc[idx, "grid_date"] = state.grid_date
            out.loc[idx, "max_depth"] = state.point.max_depth
            out.loc[idx, "min_child_weight"] = state.point.min_child_weight
            out.loc[idx, "learning_rate"] = state.point.learning_rate
            out.loc[idx, "n_rounds"] = state.n_rounds
            out.loc[idx, "smear"] = state.smear
            out.loc[idx, "train_rows_used"] = state.train_rows
        return out


# -- the model set ------------------------------------------------------------------
# (name, role, tier, pooled)
FROZEN = (
    ("xgb_full", PRIMARY, "full", True),
    ("xgb_close", SECONDARY, "close", True),
    ("xgb_ohlc", SECONDARY, "ohlc", True),
    ("xgb_close_asset", SECONDARY, "close", False),
    ("xgb_full_asset", SECONDARY, "full", False),
)


def _common(cfg) -> dict[str, Any]:
    return {
        "xgb_cfg": cfg.models.xgb,
        "seed": cfg.seed,
        "horizon": cfg.target.horizon,
        "tail_sessions": cfg.validation.validation_tail,
        "refit_every": cfg.validation.refit_every,
    }


def target_candidates(cfg) -> list[Xgb]:
    """The two 5.4 candidates (``xgb_full`` with each target form); robustness role."""
    return [
        Xgb(f"xgb_full_{form}", ROBUSTNESS, "full", True, form, **_common(cfg))
        for form in TARGET_FORMS
    ]


def xgb_models(cfg, target: str | None = None) -> list[Xgb]:
    """Frozen XGBoost models and their robustness variants, with the decided target form.

    Before the 5.4 decision (``TARGET_FORM is None``) only the target candidates exist.
    """
    form = target or TARGET_FORM
    if form is None:
        return target_candidates(cfg)
    common = _common(cfg)
    models = [Xgb(n, role, tier, pooled, form, **common) for n, role, tier, pooled in FROZEN]
    models += [
        Xgb(
            "xgb_full_enc",
            ROBUSTNESS,
            "full",
            True,
            form,
            asset_encoding=tuple(cfg.data.tickers),
            **common,
        ),
        Xgb("xgb_full_vixlag", ROBUSTNESS, "full_vixlag", True, form, **common),
        Xgb(
            "xgb_full_rolling",
            ROBUSTNESS,
            "full",
            True,
            form,
            train_window=cfg.validation.rolling_rows,
            **common,
        ),
        *target_candidates(cfg),
    ]
    return models
