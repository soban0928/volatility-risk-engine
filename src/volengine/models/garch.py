"""GARCH(1,1) with fixed parameters and daily filtering between refits (specification 4.2, M1).

Conventions are in ``docs/GARCH.md``. In brief:

- ``y_t = 100 r_t`` (percent log returns), zero mean, Gaussian QMLE via ``arch``;
  ``h_t = omega + alpha y_{t-1}^2 + beta h_{t-1}`` is the variance of ``y_t``.
- At origin ``t``: ``h_{t+1|t} = omega + alpha y_t^2 + beta h_t``;
  ``h_{t+k|t} = omega + (alpha + beta) h_{t+k-1|t}``;
  ``V_t = (A/5) sum_{k=1..5} h_{t+k|t} / 100^2`` and ``var_1d_t = h_{t+1|t} / 100^2``.
- The estimation sample at refit ``R`` is the contiguous run of returns ending at
  ``R`` (expanding) or its last ``rolling_rows`` returns (rolling). It uses no
  target label, so no forward-label purge applies; it never skips missing returns.
- M1: a failed fit reuses the last valid parameters; with none, no forecast.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from volengine.models.base import PRIMARY, ROBUSTNESS

RETURN_COLUMN = "cumret_1"  # r_t = ln(P_t / P_{t-1}); equals the data layer's log_return
MIN_RETURNS = 756  # default; garch_models passes validation.min_train_rows (V5), also 756
HORIZON = 5
# Numerical boundary tolerance for the sensitivity run ``garch_tol`` only (milestone 4
# close-out, fixed before any sensitivity result was seen; not chosen on performance).
BOUNDARY_TOL = 1e-8
EXTRA_COLUMNS = ("var_1d", "param_date", "params_reused", "param_age", "est_rows")


@dataclass(frozen=True)
class GarchParams:
    omega: float
    alpha: float
    beta: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def backcast(y: np.ndarray) -> float:
    """``arch``'s default backcast: 0.94-weighted mean of the first min(75, n) values of y^2."""
    m = min(75, len(y))
    w = 0.94 ** np.arange(m)
    return float((w * y[:m] ** 2).sum() / w.sum())


def filter_variance(y: np.ndarray, p: GarchParams, start: float) -> np.ndarray:
    """``h_t`` for each ``y_t``; ``h_1 = omega + (alpha + beta) * start`` (``arch`` convention)."""
    h = np.empty(len(y))
    prev_h, prev_e2 = start, start
    for t in range(len(y)):
        h[t] = p.omega + p.alpha * prev_e2 + p.beta * prev_h
        prev_h, prev_e2 = h[t], y[t] ** 2
    return h


def multi_step(h_next: float, p: GarchParams, horizon: int = HORIZON) -> np.ndarray:
    """``h_{t+1|t}, ..., h_{t+horizon|t}`` from ``h_{t+1|t}``."""
    out = np.empty(horizon)
    out[0] = h_next
    for k in range(1, horizon):
        out[k] = p.omega + p.persistence * out[k - 1]
    return out


def five_day_variance(h_next: float, p: GarchParams, scale: float, annualisation: int) -> float:
    """``V = (A/5) sum_{k=1..5} h_{t+k|t} / scale^2`` (annualised five-session variance)."""
    return annualisation / HORIZON * float(multi_step(h_next, p).sum()) / scale**2


def validity_problem(p: GarchParams, h: np.ndarray | None = None, tol: float = 0.0) -> str:
    """Empty string if the parameters (and filtered path) are valid, else the reason.

    ``tol`` > 0 is only for the boundary sensitivity run (``garch_tol``): persistence
    must then satisfy ``alpha + beta < 1 - tol``. The primary rule is ``tol = 0``.
    """
    values = (p.omega, p.alpha, p.beta)
    if not all(math.isfinite(v) for v in values):
        return "non-finite parameters"
    if not p.omega > 0:
        return "omega not positive"
    if p.alpha < 0 or p.beta < 0:
        return "negative alpha or beta"
    if not p.persistence < 1:
        return f"non-stationary persistence {p.persistence:.6f}"
    if tol > 0 and not p.persistence < 1 - tol:
        return f"persistence {p.persistence:.12f} within boundary tolerance {tol:g}"
    if h is not None and not (np.isfinite(h).all() and (h > 0).all()):
        return "non-positive or non-finite filtered variance"
    return ""


def estimate(y: np.ndarray) -> tuple[GarchParams | None, dict[str, Any], str]:
    """Fit GARCH(1,1) by ``arch``; returns ``(params or None, diagnostics, failure reason)``."""
    from arch import arch_model

    diag: dict[str, Any] = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(
                y, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False
            ).fit(disp="off", show_warning=False)
    except Exception as exc:  # any library failure is a recorded failed fit
        return None, diag, f"arch raised {type(exc).__name__}: {exc}"
    values = res.params.to_numpy(dtype="float64")
    p = GarchParams(*map(float, values))
    opt = res.optimization_result
    diag.update(
        loglik=float(res.loglikelihood),
        convergence_flag=int(res.convergence_flag),
        iterations=int(getattr(opt, "nit", -1)),
        message=str(getattr(opt, "message", "")),
    )
    if res.convergence_flag != 0:
        return None, diag, f"optimiser did not converge ({diag['message']})"
    problem = validity_problem(p, np.asarray(res.conditional_volatility, dtype="float64") ** 2)
    if problem:
        return None, diag, problem
    return p, diag, ""


class Garch:
    """``garch`` (expanding, primary) or ``garch_rolling`` (rolling window, robustness)."""

    pooled = False
    extra_columns = EXTRA_COLUMNS

    def __init__(
        self,
        scale: float = 100.0,
        annualisation: int = 252,
        rolling_rows: int | None = None,
        estimator=estimate,
        min_returns: int = MIN_RETURNS,
        persistence_tol: float = 0.0,
    ) -> None:
        self.persistence_tol = persistence_tol
        self.min_returns = min_returns
        self.scale = scale
        self.annualisation = annualisation
        self.rolling_rows = rolling_rows
        self.name = "garch" if rolling_rows is None else "garch_rolling"
        if persistence_tol > 0:  # boundary sensitivity (robustness, never primary)
            self.name += "_tol"
        self.role = PRIMARY if rolling_rows is None and persistence_tol == 0 else ROBUSTNESS
        self._estimate = estimator  # injectable for failure tests
        self._last_valid: dict[str, tuple[GarchParams, pd.Timestamp, int]] = {}
        self._state: dict[str, dict[str, Any]] = {}

    # -- causal inputs ---------------------------------------------------------------
    def prepare(self, features: pd.DataFrame) -> None:
        self._calendar = np.sort(features["date"].unique())
        self._series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ticker, g in features.groupby("ticker", sort=False):
            g = g.sort_values("date")
            self._series[ticker] = (
                g["date"].to_numpy("datetime64[ns]"),
                self.scale * g[RETURN_COLUMN].to_numpy("float64"),
            )
        self._last_valid.clear()
        self._state.clear()

    def _sample(self, ticker: str, refit_date: pd.Timestamp):
        """Indices of the contiguous estimation sample ending at ``R``, or a failure reason."""
        dates, y = self._series[ticker]
        end = int(np.searchsorted(dates, np.datetime64(refit_date), side="right")) - 1
        if end < 0 or dates[end] != np.datetime64(refit_date) or not np.isfinite(y[end]):
            return None, "no return at refit date"
        missing = np.flatnonzero(~np.isfinite(y[: end + 1]))
        start = int(missing[-1]) + 1 if len(missing) else 0
        if self.rolling_rows is not None:
            start = max(start, end + 1 - self.rolling_rows)
        if end + 1 - start < self.min_returns:
            return None, f"insufficient contiguous returns ({end + 1 - start})"
        return (start, end), ""

    # -- model protocol ----------------------------------------------------------------
    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]:
        """Fit each active asset (the assets present in ``train``) on its return history.

        ``train`` (labelled rows) is used only to identify the active assets; the
        likelihood uses returns dated on or before ``refit_date``.
        """
        records = []
        self._state = {}
        for ticker in pd.unique(train["ticker"]):
            records.append(self._fit_one(str(ticker), pd.Timestamp(refit_date)))
        return records

    def _fit_one(self, ticker: str, refit_date: pd.Timestamp) -> dict[str, Any]:
        dates, y = self._series[ticker]
        sample, reason = self._sample(ticker, refit_date)
        diag: dict[str, Any] = {}
        params = None
        if sample is not None:
            start, end = sample
            params, diag, reason = self._estimate(y[start : end + 1])
            if params is not None and (
                problem := validity_problem(params, tol=self.persistence_tol)
            ):
                params, reason = None, problem
        est_rows = 0 if sample is None else sample[1] - sample[0] + 1
        if params is not None:
            self._last_valid[ticker] = (params, refit_date, est_rows)
            used, reused, status = params, False, "ok"
            param_date, param_rows = refit_date, est_rows
        elif ticker in self._last_valid:
            used, param_date, param_rows = self._last_valid[ticker]
            reused = True
            status = f"failed: {reason}; reusing parameters of {param_date.date()}"
        else:
            used, reused, param_date, param_rows = None, False, None, 0
            status = f"failed: {reason}; no valid parameters"
        info: dict[str, Any] = {"reason": reason, **diag}
        if used is not None and sample is not None:
            start, end = sample
            seg = y[start : end + 1]
            b = backcast(seg)
            h = filter_variance(seg, used, b)
            problem = validity_problem(used, h, tol=self.persistence_tol)
            if problem:  # reused parameters on a new sample (cannot happen for a fresh fit)
                used = None
                status = f"failed: {reason or problem}; filter invalid with reused parameters"
            else:
                self._state[ticker] = {
                    "params": used,
                    "param_date": param_date,
                    "reused": reused,
                    "est_rows": param_rows,
                    "pos": end,  # position of R in the asset's rows
                    "h": float(h[-1]),  # h_R
                }
                info.update(backcast=b, h_refit=float(h[-1]))
            info.update(
                sample_start=str(pd.Timestamp(dates[start]).date()),
                sample_end=str(pd.Timestamp(dates[end]).date()),
            )
        if used is not None:
            info.update(
                omega=used.omega,
                alpha=used.alpha,
                beta=used.beta,
                persistence=used.persistence,
                param_date=str(param_date.date()),
                reused=reused,
            )
        return {
            "model": self.name,
            "refit_date": refit_date,
            "unit": ticker,
            "status": status,
            "n_rows": est_rows,
            "rank": math.nan,
            "condition": math.nan,
            "floor": math.nan,
            "coefficients": json.dumps(info, sort_keys=True, default=str),
        }

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame:
        """Advance each asset's filter from ``R`` to each origin with observed returns."""
        out = pd.DataFrame(
            {
                "V": np.nan,
                "floored": False,
                "var_1d": np.nan,
                "param_date": pd.Series(pd.NaT, index=origins.index, dtype="datetime64[ns]"),
                "params_reused": False,
                "param_age": -1,
                "est_rows": 0,
            },
            index=origins.index,
        )
        cal = self._calendar
        for ticker, g in origins.groupby("ticker", sort=False):
            state = self._state.get(ticker)
            if state is None:
                continue
            dates, y = self._series[ticker]
            p = state["params"]
            pos = np.searchsorted(dates, g["date"].to_numpy("datetime64[ns]"))
            if (pos < state["pos"]).any():
                raise ValueError("origin before the refit date")
            order = np.argsort(pos, kind="stable")
            v = np.full(len(g), np.nan)
            v1 = np.full(len(g), np.nan)
            h, s = state["h"], state["pos"]  # h is h_s, the variance of y_s
            for i in order:
                target = int(pos[i])
                while s < target:  # advance h_s -> h_{s+1} with the observed y_s
                    h = p.omega + p.alpha * y[s] ** 2 + p.beta * h
                    s += 1
                if not (np.isfinite(h) and np.isfinite(y[target])):
                    break  # a missing return leaves the state undefined for the block
                h_next = p.omega + p.alpha * y[target] ** 2 + p.beta * h
                v[i] = five_day_variance(h_next, p, self.scale, self.annualisation)
                v1[i] = h_next / self.scale**2
            ok = np.isfinite(v)
            idx = g.index[ok]
            out.loc[idx, "V"] = v[ok]
            out.loc[idx, "var_1d"] = v1[ok]
            out.loc[idx, "param_date"] = state["param_date"]
            out.loc[idx, "params_reused"] = state["reused"]
            base = np.searchsorted(cal, np.datetime64(state["param_date"]))
            out.loc[idx, "param_age"] = np.searchsorted(cal, dates[pos[ok]]) - base
            out.loc[idx, "est_rows"] = state["est_rows"]
        return out


def garch_models(cfg) -> list[Garch]:
    """Primary expanding-window GARCH and the V4 rolling-window robustness run."""
    common = {
        "scale": cfg.models.garch_return_scale,
        "annualisation": cfg.target.annualisation,
        "min_returns": cfg.validation.min_train_rows,
    }
    return [
        Garch(**common),
        Garch(**common, rolling_rows=cfg.validation.rolling_rows),
        Garch(**common, persistence_tol=BOUNDARY_TOL),
    ]
