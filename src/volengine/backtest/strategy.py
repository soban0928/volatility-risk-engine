"""Forecast to target weight, and the single execution-lag shift (section 7.2).

``held_targets`` is the only place the lag is applied: the weight held during
session ``s`` is ``w*_{s-1-lag}`` (``lag = 1``: ``h_s = w*_{s-2}``). See
``docs/BACKTESTING.md`` sections 2 and 4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volengine.backtest.engine import BacktestError

PRIMARY_MODELS = ("rw", "ewma", "har", "garch", "xgb_full")  # frozen 4.2 primary set


def target_weights(v: np.ndarray, target_vol: float, cap: float) -> np.ndarray:
    """``w* = min(target_vol / sqrt(V), cap)``; ``V`` must be finite and positive."""
    v = np.asarray(v, dtype="float64")
    if not np.isfinite(v).all() or (v <= 0).any():
        raise BacktestError("variance forecasts must be finite and positive")
    return np.minimum(target_vol / np.sqrt(v), cap)


def uncapped_weights(v: np.ndarray, target_vol: float) -> np.ndarray:
    return target_vol / np.sqrt(np.asarray(v, dtype="float64"))


@dataclass(frozen=True)
class Schedule:
    """Accounting sessions of one view and which origin feeds each held weight."""

    origins: pd.DatetimeIndex  # common origins t_0 ... t_L (sorted)
    sessions: pd.DatetimeIndex  # accounting sessions s = 1 ... n
    source: np.ndarray  # (n,) index into ``origins`` feeding h_s, -1 if none
    initial_cash: np.ndarray  # (n,) True where s precedes the first executable weight
    lag: int


def schedule(calendar: pd.DatetimeIndex, origins, lag: int) -> Schedule:
    """Accounting sessions ``t_0 + 1 ... t_L + 1 + lag`` on the master calendar.

    Sessions are never dropped: a session whose origin ``s - 1 - lag`` is not
    a common origin has ``source = -1`` (cash before the first origin, no
    signal inside the period).
    """
    if lag < 0:
        raise BacktestError("lag must be non-negative")
    origins = pd.DatetimeIndex(sorted(pd.DatetimeIndex(origins)))
    if len(origins) == 0:
        raise BacktestError("no common origins")
    pos = calendar.get_indexer(origins)
    if (pos < 0).any():
        raise BacktestError("an origin is not on the master calendar")
    first, last = int(pos[0]), int(pos[-1])
    end = last + 1 + lag
    if end >= len(calendar):
        raise BacktestError("the last held session is beyond the loaded data")
    session_pos = np.arange(first + 1, end + 1)
    feed = session_pos - 1 - lag  # calendar position of the origin feeding h_s
    lookup = pd.Series(np.arange(len(origins)), index=pos)
    source = lookup.reindex(feed).fillna(-1).to_numpy(dtype="int64")
    return Schedule(
        origins=origins,
        sessions=calendar[session_pos],
        source=source,
        initial_cash=feed < first,
        lag=lag,
    )


def held_targets(sched: Schedule, wstar: np.ndarray) -> np.ndarray:
    """Engine targets ``(n,)``: ``targets[k]`` is the weight to hold in session ``k + 1``.

    ``w*`` is aligned with ``sched.origins``. Before the first executable
    weight the target is 0 (all cash, S4). Inside the period a missing origin
    gives NaN: no trade, the drifted weight is kept (no forward fill).
    """
    wstar = np.asarray(wstar, dtype="float64")
    if len(wstar) != len(sched.origins):
        raise BacktestError("w* is not aligned with the origins")
    out = np.where(sched.source >= 0, wstar[np.maximum(sched.source, 0)], np.nan)
    out[sched.initial_cash] = 0.0
    return out


def constant_targets(sched: Schedule, level: float) -> np.ndarray:
    """Benchmark targets: cash before the first executable weight, then ``level``."""
    out = np.full(len(sched.sessions), float(level))
    out[sched.initial_cash] = 0.0
    return out
