"""Secondary robustness models (milestone 3 follow-up). See docs/robustness/LOG_HAR.md.

These never replace the baselines; their predictions are stored under their
own model name with role ``robustness``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from volengine.models.base import ROBUSTNESS
from volengine.models.baselines import Har, _record, _result, har_design, ols

OFFSET_FRACTION = 0.02


def log_design(frame: pd.DataFrame, offset: float) -> np.ndarray:
    """``[ln(x1 + c), ln(x5), ln(x22)]``; non-positive ``x5``/``x22`` give NaN."""
    x = har_design(frame)
    with np.errstate(divide="ignore", invalid="ignore"):
        z5 = np.log(np.where(x["x5"] > 0, x["x5"], np.nan))
        z22 = np.log(np.where(x["x22"] > 0, x["x22"], np.nan))
        z1 = np.log(x["x1"].to_numpy() + offset)
    return np.column_stack([z1, z5, z22])


class HarLog:
    """Per-asset log-HAR with Duan smearing.

    ``ln RVar_t = b0 + b1 ln(x1_t + c) + b5 ln x5_t + b22 ln x22_t + e_t``;
    ``V_t = s * exp(fitted)``, ``s = mean(exp(residuals))`` on the training rows,
    ``c = 0.02 * mean(x1)`` on the training rows. No floor.
    """

    name, role, pooled = "har_log", ROBUSTNESS, False

    def __init__(self, offset_fraction: float = OFFSET_FRACTION) -> None:
        self.offset_fraction = offset_fraction
        self._fits: dict[str, tuple[np.ndarray, float, float]] = {}

    def prepare(self, features: pd.DataFrame) -> None:
        pass

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        self._fits = {}
        records = []
        for ticker, rows in train.groupby("ticker", sort=False):
            offset = self.offset_fraction * float(np.square(rows["abs_ret"].to_numpy()).mean())
            rvar = rows["rvar"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log(np.where(rvar > 0, rvar, np.nan))
            x = np.column_stack([np.ones(len(rows)), log_design(rows, offset)])
            beta, info = ols(x, y)
            coefficients = None
            if beta is not None:
                smearing = float(np.mean(np.exp(y - x @ beta)))
                self._fits[ticker] = (beta, offset, smearing)
                coefficients = {
                    **dict(zip(["b0", "z1", "z5", "z22"], beta.tolist(), strict=True)),
                    "offset": offset,
                    "smearing": smearing,
                }
            records.append(
                _record(
                    self.name,
                    refit_date,
                    ticker,
                    info["status"],
                    len(rows),
                    rank=info["rank"],
                    condition=info["condition"],
                    coefficients=coefficients,
                )
            )
        return records

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        v = np.full(len(origins), np.nan)
        tickers = origins["ticker"].to_numpy()
        for ticker, (beta, offset, smearing) in self._fits.items():
            mine = tickers == ticker
            if mine.any():
                z = log_design(origins[mine], offset)
                v[mine] = smearing * np.exp(beta[0] + z @ beta[1:])
        return _result(origins.index, v)


class HarRolling(Har):
    """``har`` fitted on a rolling window of label-matured sessions (V4, milestone 5).

    The harness restricts the training rows to the last ``train_window`` sessions
    whose labels are known at the refit (``walkforward.window_start``).
    """

    name, role = "har_rolling", ROBUSTNESS

    def __init__(self, train_window: int) -> None:
        super().__init__()
        self.train_window = train_window


def robustness_models(cfg) -> list:
    return [HarLog(), HarRolling(cfg.validation.rolling_rows)]
