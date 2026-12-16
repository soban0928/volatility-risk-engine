"""Section 7.3 portfolio accounting (``docs/BACKTESTING.md`` sections 3 and 4).

The engine is vectorised across columns: each column is one portfolio (a
strategy, a benchmark or a sensitivity cell) sharing the same accounting
sessions. Rows are accounting sessions ``s = 1 ... n``; the close of session 0
(``t_0``) is the starting point, all cash with NAV 1.

Inputs are *held-weight targets*: ``targets[k]`` is the weight to hold during
session ``k + 1``, decided before the trade at the close of session ``k``
(``k = 0 ... n - 1``). NaN means no signal: the portfolio does not trade and
keeps its drifted weight (never a forward-filled forecast). There is no trade
at the close of the last session (terminal mark to market).

Only simple returns enter the accounting; NAV compounds by product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class BacktestError(ValueError):
    """Invalid input to the accounting engine."""


@dataclass(frozen=True)
class Accounts:
    """Per-session accounting, each array ``(n, k)`` (``nav0`` is ``(k,)``)."""

    h: np.ndarray  # weight held during s
    g: np.ndarray  # gross return (interest and financing, before transaction cost)
    d: np.ndarray  # drifted weight at close s, before trading
    tau: np.ndarray  # turnover at close s
    cost: np.ndarray  # transaction cost as a fraction of NAV_{s-1}: c·τ·(1+g)
    n_ret: np.ndarray  # net return N_s
    nav: np.ndarray  # NAV at close s, after the trade
    gross_nav: np.ndarray  # Π(1 + g)
    cash_interest: np.ndarray  # max(1 - h, 0)·rf
    borrow_interest: np.ndarray  # max(h - 1, 0)·rf
    spread: np.ndarray  # max(h - 1, 0)·b
    no_signal: np.ndarray  # True if h_s was not set by a target (drifted weight kept)
    nav0: np.ndarray  # NAV after the trade at the close of t_0
    ruined: np.ndarray  # (k,) bool
    ruin_index: np.ndarray  # (k,) first ruined row, -1 if none


def _columns(x, n: int, k: int, name: str) -> np.ndarray:
    a = np.asarray(x, dtype="float64")
    if a.ndim == 0:
        a = np.full((n, k), float(a))
    elif a.ndim == 1:
        if len(a) != n:
            raise BacktestError(f"{name} has {len(a)} rows, expected {n}")
        a = np.repeat(a[:, None], k, axis=1)
    if a.shape != (n, k):
        raise BacktestError(f"{name} has shape {a.shape}, expected {(n, k)}")
    if not np.isfinite(a).all():
        raise BacktestError(f"{name} contains non-finite values on an accounting session")
    return a


def run_accounts(
    targets: np.ndarray,
    simple_return: np.ndarray,
    rf: np.ndarray,
    borrow: np.ndarray,
    cost: float | np.ndarray,
) -> Accounts:
    """Run the 7.3 recursion for ``k`` portfolios over ``n`` sessions.

    ``targets`` is ``(n, k)`` (or ``(n,)``); ``simple_return``, ``rf`` and
    ``borrow`` are per-session (``(n,)`` or ``(n, k)``); ``cost`` is the
    proportional cost ``c`` (scalar or ``(k,)``).
    """
    t = np.asarray(targets, dtype="float64")
    if t.ndim == 1:
        t = t[:, None]
    n, k = t.shape
    if n == 0:
        raise BacktestError("no accounting sessions")
    finite = t[np.isfinite(t)]
    if np.isinf(t).any():
        raise BacktestError("targets contain infinite values")
    if (finite < 0).any():
        raise BacktestError("negative target weights are not part of the strategy")
    r = _columns(simple_return, n, k, "simple_return")
    if (r <= -1).any():
        raise BacktestError("a simple return of -100% or less")
    rf_ = _columns(rf, n, k, "rf")
    b = _columns(borrow, n, k, "borrow")
    c = np.broadcast_to(np.asarray(cost, dtype="float64"), (k,)).copy()
    if (c < 0).any() or (c >= 1).any():
        raise BacktestError("cost must be in [0, 1)")

    out = {
        name: np.full((n, k), np.nan)
        for name in (
            "h",
            "g",
            "d",
            "tau",
            "cost",
            "n_ret",
            "nav",
            "gross_nav",
            "cash_interest",
            "borrow_interest",
            "spread",
        )
    }
    no_signal = np.zeros((n, k), dtype=bool)
    ruined = np.zeros(k, dtype=bool)
    ruin_index = np.full(k, -1)

    # Close of t_0: all cash, trade to the first target if there is one.
    d_prev = np.zeros(k)
    first = t[0]
    has = np.isfinite(first)
    tau0 = np.where(has, np.abs(np.where(has, first, 0.0) - d_prev), 0.0)
    h = np.where(has, first, d_prev)
    nav0 = 1.0 - c * tau0
    nav = nav0.copy()
    gnav = np.ones(k)
    no_signal[0] = ~has

    for s in range(n):
        alive = ~ruined
        g = h * r[s] + (1.0 - h) * rf_[s] - np.maximum(h - 1.0, 0.0) * b[s]
        bad = alive & (1.0 + g <= 0)
        d = np.where(1.0 + g > 0, h * (1.0 + r[s]) / np.where(1.0 + g > 0, 1.0 + g, 1.0), np.nan)
        if s + 1 < n:
            nxt = t[s + 1]
            has = np.isfinite(nxt)
            tau = np.where(has, np.abs(np.where(has, nxt, 0.0) - d), 0.0)
            h_next = np.where(has, nxt, d)
            no_signal[s + 1] = ~has
        else:
            tau = np.zeros(k)  # terminal: no trade, marked to market
            h_next = np.full(k, np.nan)
        n_s = (1.0 + g) * (1.0 - c * tau) - 1.0
        bad |= alive & (1.0 + n_s <= 0)
        new_nav = nav * (1.0 + n_s)
        # Record live columns only.
        live = alive & ~bad
        for name, value in (
            ("h", h),
            ("g", g),
            ("d", d),
            ("tau", tau),
            ("cost", c * tau * (1.0 + g)),
            ("n_ret", n_s),
            ("cash_interest", np.maximum(1.0 - h, 0.0) * rf_[s]),
            ("borrow_interest", np.maximum(h - 1.0, 0.0) * rf_[s]),
            ("spread", np.maximum(h - 1.0, 0.0) * b[s]),
        ):
            out[name][s] = np.where(live, value, np.nan)
        gnav = np.where(live, gnav * (1.0 + g), np.nan)
        out["gross_nav"][s] = gnav
        nav = np.where(live, new_nav, 0.0)
        out["nav"][s] = nav
        newly = bad & alive
        ruin_index[newly] = s
        ruined |= newly
        h = np.where(ruined, 0.0, h_next)
    return Accounts(**out, no_signal=no_signal, nav0=nav0, ruined=ruined, ruin_index=ruin_index)
