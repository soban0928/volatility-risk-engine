"""Baseline models: ``rw``, ``ewma``, ``har``, ``har_pooled`` (specification 4.2).

Units: every forecast ``V_t`` is an annualised five-session variance, the same
units as the target ``RVar_t = (A/5) * sum_{i=1..5} r_{t+i}^2`` with ``A = 252``.
HAR regressors are annualised mean squared returns, read from the feature
table: ``x1 = abs_ret^2 = A r_t^2``, ``x5 = rv_5^2``, ``x22 = rv_22^2``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from volengine.models.base import PRIMARY, SECONDARY

HAR_REGRESSORS = ("x1", "x5", "x22")


def _result(index: pd.Index, v: np.ndarray, floored: np.ndarray | None = None) -> pd.DataFrame:
    floored = np.zeros(len(v), bool) if floored is None else floored
    return pd.DataFrame({"V": v, "floored": floored}, index=index)


class RandomWalk:
    """``V_t = (A/5) * sum_{i=0..4} r_{t-i}^2 = rv_5_t^2``. No parameters."""

    name, role, pooled = "rw", PRIMARY, False

    def prepare(self, features: pd.DataFrame) -> None:
        pass

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        return [_record(self.name, refit_date, "*", "no_parameters", len(train))]

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        return _result(origins.index, np.square(origins["rv_5"].to_numpy()))


def ewma_state(returns: np.ndarray, lam: float, init_rows: int, burn_in: int) -> np.ndarray:
    """EWMA conditional variance of the next return, per origin, for one asset.

    ``returns[t]`` is ``r_t`` (NaN if missing); output ``S[t]`` is the variance
    forecast for ``r_{t+1}`` made at the close of ``t``. Indexing, for a run of
    consecutive valid returns starting at ``s0``:

    - initialisation: ``S[s0+n-1] = mean(r[s0]^2 .. r[s0+n-1]^2)`` with ``n = init_rows``
    - recursion, ``t >= s0+n``: ``S[t] = lam * S[t-1] + (1-lam) * r[t]^2``
    - burn-in: ``S[t]`` is reported only for ``t >= s0 + burn_in - 1``, i.e. once
      ``burn_in`` returns have been observed in the run

    A missing return ends the run (the state is undefined, rule D4); the next
    valid return starts a new run with a fresh initialisation and burn-in.
    The state at ``t`` uses only ``r[..t]``.
    """
    r = np.asarray(returns, dtype="float64")
    out = np.full(len(r), np.nan)
    state, run = np.nan, 0  # run = valid returns seen in the current run
    window: list[float] = []
    for t, value in enumerate(r):
        if np.isnan(value):
            state, run, window = np.nan, 0, []
            continue
        run += 1
        if run < init_rows:
            window.append(value * value)
            continue
        if run == init_rows:
            window.append(value * value)
            state = float(np.mean(window))
        else:
            state = lam * state + (1.0 - lam) * value * value
        if run >= burn_in:
            out[t] = state
    return out


class Ewma:
    """``V_t = (A/5) * sum_{k=1..5} E_t[r_{t+k}^2] = A * S_t``.

    Under the EWMA recursion with no intercept (IGARCH(1,1) with ``omega = 0``),
    ``E_t[S_{t+k}] = S_t`` for every ``k >= 0``, so the variance forecast is
    flat over the five sessions and their sum is ``5 * S_t``.

    The state is updated daily with the return of each origin, independent of
    the 21-session refit schedule; ``fit`` estimates nothing.
    """

    name, role, pooled = "ewma", PRIMARY, False

    def __init__(self, lam: float, init_rows: int, burn_in: int, annualisation: int):
        self.lam, self.init_rows, self.burn_in, self.ann = lam, init_rows, burn_in, annualisation
        self._state: pd.Series | None = None

    def prepare(self, features: pd.DataFrame) -> None:
        state = pd.Series(np.nan, index=features.index)
        for _, group in features.groupby("ticker", sort=False):
            group = group.sort_values("date")
            state.loc[group.index] = ewma_state(
                group["cumret_1"].to_numpy(), self.lam, self.init_rows, self.burn_in
            )
        self._state = state

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        return [_record(self.name, refit_date, "*", "no_parameters", len(train))]

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        if self._state is None:
            raise RuntimeError("prepare() must be called before predict()")
        return _result(origins.index, self.ann * self._state.loc[origins.index].to_numpy())


def har_design(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": np.square(frame["abs_ret"].to_numpy()),
            "x5": np.square(frame["rv_5"].to_numpy()),
            "x22": np.square(frame["rv_22"].to_numpy()),
        },
        index=frame.index,
    )


def ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Least squares with explicit rank and conditioning checks.

    Returns ``(coefficients, diagnostics)``; coefficients are ``None`` when
    the fit is not usable (too few rows, rank deficiency, non-finite values).
    The condition number is computed on unit-norm columns so it reflects
    collinearity rather than units.
    """
    n, p = x.shape
    info: dict[str, Any] = {"n_rows": n, "rank": None, "condition": None}
    if n <= p:
        return None, {**info, "status": "failed: fewer rows than parameters"}
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None, {**info, "status": "failed: non-finite values"}
    norms = np.linalg.norm(x, axis=0)
    if (norms == 0).any():
        return None, {**info, "status": "failed: all-zero regressor"}
    scaled = x / norms
    rank = int(np.linalg.matrix_rank(scaled))
    cond = float(np.linalg.cond(scaled))
    info.update(rank=rank, condition=cond)
    if rank < p:
        return None, {**info, "status": "failed: rank deficient"}
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    if not np.isfinite(beta).all():
        return None, {**info, "status": "failed: non-finite coefficients"}
    return beta, {**info, "status": "ok"}


def _record(model, refit_date, unit, status, n_rows, **extra) -> dict[str, Any]:
    return {
        "model": model,
        "refit_date": refit_date,
        "unit": unit,
        "status": status,
        "n_rows": int(n_rows),
        "rank": extra.get("rank"),
        "condition": extra.get("condition"),
        "floor": extra.get("floor"),
        "coefficients": json.dumps(extra.get("coefficients"))
        if extra.get("coefficients")
        else None,
    }


class Har:
    """Per-asset HAR-RV by OLS: ``RVar_t = b0 + b1 x1_t + b2 x5_t + b3 x22_t + e``.

    Forecasts are floored at the smallest ``RVar`` among the asset's training
    rows (training information only); floored forecasts are flagged. A fit
    that fails gives no forecasts for that asset until the next refit.
    """

    name, role, pooled = "har", PRIMARY, False

    def __init__(self) -> None:
        self._fits: dict[str, tuple[np.ndarray, float]] = {}

    def prepare(self, features: pd.DataFrame) -> None:
        pass

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        self._fits = {}
        records = []
        for ticker, rows in train.groupby("ticker", sort=False):
            x = np.column_stack([np.ones(len(rows)), har_design(rows).to_numpy()])
            y = rows["rvar"].to_numpy()
            beta, info = ols(x, y)
            floor = float(y.min()) if len(y) else None
            if beta is not None:
                self._fits[ticker] = (beta, floor)
            records.append(
                _record(
                    self.name,
                    refit_date,
                    ticker,
                    info["status"],
                    len(rows),
                    rank=info["rank"],
                    condition=info["condition"],
                    floor=floor,
                    coefficients=None
                    if beta is None
                    else dict(zip(["b0", *HAR_REGRESSORS], beta.tolist(), strict=True)),
                )
            )
        return records

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        x = har_design(origins).to_numpy()
        v = np.full(len(origins), np.nan)
        floored = np.zeros(len(origins), bool)
        tickers = origins["ticker"].to_numpy()
        for ticker, (beta, floor) in self._fits.items():
            mine = tickers == ticker
            raw = beta[0] + x[mine] @ beta[1:]
            v[mine] = np.maximum(raw, floor)
            floored[mine] = raw < floor
        floored &= ~np.isnan(v)
        return _result(origins.index, v, floored)


class HarPooled:
    """Pooled HAR: ``RVar_{k,t} = a_k + b1 x1 + b2 x5 + b3 x22 + e`` over active assets.

    One intercept per active asset (dummy for every asset, no common
    intercept, so the design has no perfect collinearity) and shared slopes.
    An asset enters at the first refit at which it is active, with its own
    new intercept. Each asset's forecasts are floored at the smallest ``RVar``
    among its own training rows.
    """

    name, role, pooled = "har_pooled", SECONDARY, True

    def __init__(self) -> None:
        self._beta: np.ndarray | None = None
        self._alpha: dict[str, float] = {}
        self._floor: dict[str, float] = {}

    def prepare(self, features: pd.DataFrame) -> None:
        pass

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        self._beta, self._alpha, self._floor = None, {}, {}
        assets = list(pd.unique(train["ticker"]))
        dummies = (train["ticker"].to_numpy()[:, None] == np.array(assets)[None, :]).astype(float)
        x = np.column_stack([dummies, har_design(train).to_numpy()])
        y = train["rvar"].to_numpy()
        beta, info = ols(x, y)
        coefficients = None
        if beta is not None:
            self._alpha = dict(zip(assets, beta[: len(assets)].tolist(), strict=True))
            self._beta = beta[len(assets) :]
            self._floor = train.groupby("ticker", sort=False)["rvar"].min().to_dict()
            coefficients = {
                **{f"a_{k}": v for k, v in self._alpha.items()},
                **dict(zip(HAR_REGRESSORS, self._beta.tolist(), strict=True)),
            }
        return [
            _record(
                self.name,
                refit_date,
                "*",
                info["status"],
                len(train),
                rank=info["rank"],
                condition=info["condition"],
                coefficients=coefficients,
            )
        ]

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        v = np.full(len(origins), np.nan)
        floored = np.zeros(len(origins), bool)
        if self._beta is not None:
            x = har_design(origins).to_numpy()
            tickers = origins["ticker"].to_numpy()
            for ticker, alpha in self._alpha.items():
                mine = tickers == ticker
                raw = alpha + x[mine] @ self._beta
                v[mine] = np.maximum(raw, self._floor[ticker])
                floored[mine] = raw < self._floor[ticker]
        floored &= ~np.isnan(v)
        return _result(origins.index, v, floored)


def baseline_models(cfg) -> list:
    return [
        RandomWalk(),
        Ewma(
            cfg.models.ewma_lambda,
            cfg.models.ewma_init_rows,
            cfg.models.ewma_burn_in,
            cfg.target.annualisation,
        ),
        Har(),
        HarPooled(),
    ]
