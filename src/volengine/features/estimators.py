"""Volatility estimators and window statistics on wide arrays.

Every function takes arrays shaped ``(sessions, assets)`` indexed by consecutive
master-calendar sessions, with NaN where an asset has no data, and returns an
array of the same shape. Column ``k`` of the output depends only on column
``k`` of the input, so nothing crosses asset boundaries.

Windows are trailing and computed exactly from their own contents: the value
at row ``t`` depends only on rows ``t-n+1 .. t``, combined in a fixed order.
There is no running sum carried from earlier rows, so the value does not
depend, even through floating-point rounding, on data outside the window or
on how long the array is. A window containing any NaN
gives NaN (rule D4); nothing is skipped or filled.

Undefined values (log of zero, division by zero) are returned as NaN, never as
infinity.
"""

from __future__ import annotations

import numpy as np

LN2 = float(np.log(2.0))
# Coefficient on ln(C/O)^2 in the Garman-Klass (1980) estimator.
GK_CO_WEIGHT = 2.0 * LN2 - 1.0


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    if a.ndim != 2:
        raise ValueError(f"expected a (sessions, assets) array, got shape {a.shape}")
    return a


def _windows(a: np.ndarray, n: int) -> list[np.ndarray]:
    """The ``n`` aligned slices whose element-wise combination forms each window.

    Slice ``j`` holds, for every window ending at row ``t >= n-1``, the value at
    row ``t - n + 1 + j``. Reductions combine the slices oldest first in a
    fixed order, so a window's value is bit-for-bit identical however long the
    array is (numpy's own reductions may change summation order with array
    length, which would break exact truncation invariance).
    """
    a = _as_2d(a)
    if n < 1:
        raise ValueError("window must be at least 1")
    m = a.shape[0] - n + 1
    return [a[j : j + m] for j in range(n)] if m > 0 else []


def _place(a: np.ndarray, n: int, values: np.ndarray | None) -> np.ndarray:
    out = np.full(np.shape(a), np.nan)
    if values is not None:
        out[n - 1 :] = values
    return out


def window_sum(a: np.ndarray, n: int) -> np.ndarray:
    parts = _windows(a, n)
    total = None
    for part in parts:
        total = part.copy() if total is None else total + part
    return _place(a, n, total)


def window_mean(a: np.ndarray, n: int) -> np.ndarray:
    return window_sum(a, n) / n


def window_max(a: np.ndarray, n: int) -> np.ndarray:
    parts = _windows(a, n)
    top = None
    for part in parts:
        top = part.copy() if top is None else np.maximum(top, part)  # propagates NaN
    return _place(a, n, top)


def window_std(a: np.ndarray, n: int) -> np.ndarray:
    """Sample standard deviation (ddof = 1) over each window, two-pass."""
    if n < 2:
        raise ValueError("a sample standard deviation needs a window of at least 2")
    parts = _windows(a, n)
    if not parts:
        return _place(a, n, None)
    mean = window_sum(a, n)[n - 1 :] / n
    squares = None
    for part in parts:
        dev = np.square(part - mean)
        squares = dev if squares is None else squares + dev
    return _place(a, n, np.sqrt(squares / (n - 1)))


def safe_log(a: np.ndarray) -> np.ndarray:
    """Natural log where the argument is positive; NaN elsewhere."""
    a = np.asarray(a, dtype="float64")
    out = np.full(a.shape, np.nan)
    positive = a > 0
    out[positive] = np.log(a[positive])
    return out


def safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``num / den`` where ``den > 0``; NaN elsewhere."""
    num, den = np.broadcast_arrays(np.asarray(num, "float64"), np.asarray(den, "float64"))
    out = np.full(num.shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def lag(a: np.ndarray, k: int) -> np.ndarray:
    """Value from ``k`` sessions earlier (``k >= 1``); NaN for the first ``k`` rows."""
    a = _as_2d(a)
    if k < 1:
        raise ValueError("lag must be at least 1 session")
    out = np.full(a.shape, np.nan)
    out[k:] = a[:-k]
    return out


# --- volatility estimators --------------------------------------------------------


def realised_vol(log_returns: np.ndarray, n: int, annualisation: int) -> np.ndarray:
    """``sqrt(annualisation / n * sum of the last n squared log returns)``.

    Zero mean, the same convention as the target (specification T1).
    """
    return np.sqrt(annualisation / n * window_sum(np.square(log_returns), n))


def parkinson_vol(high: np.ndarray, low: np.ndarray, n: int, annualisation: int) -> np.ndarray:
    """Parkinson (1980): ``sqrt(annualisation * mean(ln(H/L)^2) / (4 ln 2))``, ``n`` sessions."""
    hl = np.square(safe_log(safe_divide(high, low)))
    return np.sqrt(annualisation * window_mean(hl, n) / (4.0 * LN2))


def garman_klass_vol(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    n: int,
    annualisation: int,
) -> np.ndarray:
    """Garman-Klass (1980):
    ``sqrt(annualisation * mean(0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2))`` over ``n`` sessions.

    With valid bars (``L <= O, C <= H``), ``|ln(C/O)| <= ln(H/L)``, so each daily
    term is at least ``0.114 ln(H/L)^2`` and never negative.
    """
    hl = np.square(safe_log(safe_divide(high, low)))
    co = np.square(safe_log(safe_divide(close, open_)))
    daily = 0.5 * hl - GK_CO_WEIGHT * co
    daily[daily < 0] = np.nan  # only possible for an invalid bar; never clipped to zero
    return np.sqrt(annualisation * window_mean(daily, n))


def downside_share(log_returns: np.ndarray, n: int) -> np.ndarray:
    """Share of the window's squared returns coming from negative returns.

    ``sum(r^2 * 1[r < 0]) / sum(r^2)`` over ``n`` sessions. NaN if every return
    in the window is zero.
    """
    r = _as_2d(log_returns)
    squared = np.square(r)
    negative = np.where(r < 0, squared, 0.0)
    negative[np.isnan(r)] = np.nan  # keep gaps as gaps
    return safe_divide(window_sum(negative, n), window_sum(squared, n))


def drawdown(adj_close: np.ndarray, n: int) -> np.ndarray:
    """``P_t / max(P_{t-n+1} .. P_t) - 1``: zero at a new high, negative below it."""
    return safe_divide(adj_close, window_max(adj_close, n)) - 1.0


def vol_of_vol(
    log_returns: np.ndarray, n_short: int, n_long: int, annualisation: int
) -> np.ndarray:
    """Sample standard deviation of ``ln(RV_short)`` over the last ``n_long`` sessions."""
    log_rv = safe_log(realised_vol(log_returns, n_short, annualisation))
    return window_std(log_rv, n_long)


def log_relative_volume(volume: np.ndarray, n: int) -> np.ndarray:
    """``ln(V_t / mean(V_{t-n+1} .. V_t))``. NaN when ``V_t`` is zero or missing."""
    return safe_log(safe_divide(volume, window_mean(volume, n)))


# --- cross-sectional statistics ---------------------------------------------------


def cross_sectional_mean(a: np.ndarray) -> np.ndarray:
    """Mean across assets per session. NaN if any asset is NaN (no partial averages)."""
    return _as_2d(a).mean(axis=1)


def cross_sectional_std(a: np.ndarray) -> np.ndarray:
    """Sample standard deviation (ddof = 1) across assets per session. NaN if any is NaN."""
    a = _as_2d(a)
    if a.shape[1] < 2:
        raise ValueError("cross-sectional dispersion needs at least two assets")
    return a.std(axis=1, ddof=1)


def mean_pairwise_correlation(log_returns: np.ndarray, n: int) -> np.ndarray:
    """Mean of the Pearson correlations of every asset pair over the last ``n`` sessions.

    Returns one value per session. NaN if any return in the window is missing
    or any asset's returns are constant over the window.
    """
    r = _as_2d(log_returns)
    k = r.shape[1]
    if k < 2:
        raise ValueError("pairwise correlation needs at least two assets")
    out = np.full(r.shape[0], np.nan)
    upper = np.triu_indices(k, 1)
    for t in range(n - 1, r.shape[0]):
        window = r[t - n + 1 : t + 1]
        if np.isnan(window).any():
            continue
        centred = window - window.mean(axis=0)
        scale = np.sqrt(np.square(centred).sum(axis=0))
        if (scale <= 0).any():
            continue
        z = centred / scale
        corr = z.T @ z
        out[t] = corr[upper].mean()
    return out
