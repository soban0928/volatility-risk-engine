"""One-day VaR by filtered historical simulation and its coverage tests.

Implements ``docs/VAR.md`` (frozen specification section 8). Pure functions on
arrays; no data loading. Conventions:

- ``VaR = -sigma * q`` is a positive loss threshold; ``breach = R < -VaR``
  (equality is not a breach).
- Quantiles use ``numpy.quantile(..., method="linear")`` (Hyndman-Fan type 7).
- Log-likelihoods use ``xlogy`` / ``xlog1py`` with ``0 * ln 0 = 0``.
- Calendar positions (integers on the SPY master calendar) define adjacency:
  two sessions are adjacent only if their positions differ by exactly one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import xlog1py, xlogy

ALPHA = 0.05
QUANTILE_METHOD = "linear"
NORMAL_Q = float(stats.norm.ppf(ALPHA))  # -1.6448536269514729
CLAMP = 1e-12  # rounding below zero tolerated, then set to 0 (K1)
ANNUAL = 252


class VarError(ValueError):
    """Invalid input to a VaR calculation."""


# --------------------------------------------------------------------------- variance


def daily_variance_from_annual(v: np.ndarray, annualisation: int = ANNUAL) -> np.ndarray:
    """``V / A``: the average daily variance implied by an annualised five-day forecast.

    Exact one-step variance for ``ewma`` (flat horizon); an approximation for
    ``rw``, ``har`` and ``xgb_full`` (``docs/VAR.md`` section 3.1).
    """
    return np.asarray(v, dtype="float64") / annualisation


def valid_variance(s2: np.ndarray) -> np.ndarray:
    s2 = np.asarray(s2, dtype="float64")
    return np.isfinite(s2) & (s2 > 0)


# --------------------------------------------------------------------------- FHS


def empirical_quantile(sample: np.ndarray, alpha: float = ALPHA) -> float:
    return float(np.quantile(np.asarray(sample, dtype="float64"), alpha, method=QUANTILE_METHOD))


def residuals(next_return: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """``z_u = R_{u+1} / sigma_{u+1}``; NaN where the return is missing."""
    s2 = np.asarray(sigma2, dtype="float64")
    if not valid_variance(s2).all():
        raise VarError("residuals need finite, positive variances")
    return np.asarray(next_return, dtype="float64") / np.sqrt(s2)


@dataclass(frozen=True)
class QuantilePath:
    q: np.ndarray  # NaN where fewer than min_history residuals
    n: np.ndarray  # residuals eligible at each origin


def fhs_quantiles(
    z: np.ndarray,
    observed_at: np.ndarray,
    origins_at: np.ndarray,
    min_history: int,
    alpha: float = ALPHA,
) -> QuantilePath:
    """Expanding-window empirical quantile of past residuals at each origin.

    ``z[i]`` is the residual of origin ``i`` (NaN if none), first observed at
    calendar position ``observed_at[i]`` (the position of session ``u+1``).
    ``origins_at[j]`` is the calendar position of VaR origin ``j``. Residual
    ``i`` is eligible at origin ``j`` iff ``observed_at[i] <= origins_at[j]``.
    """
    z = np.asarray(z, dtype="float64")
    seen = np.asarray(observed_at, dtype="int64")
    at = np.asarray(origins_at, dtype="int64")
    if len(z) != len(seen):
        raise VarError("z and observed_at differ in length")
    if (np.diff(seen) <= 0).any():
        raise VarError("observation positions must be strictly increasing")
    order_ok = np.isfinite(z)
    k = np.searchsorted(seen, at, side="right")
    valid_cum = np.concatenate([[0], np.cumsum(order_ok)])
    n = valid_cum[k]
    q = np.full(len(at), np.nan)
    for j in np.flatnonzero(n >= min_history):
        head = z[: k[j]]
        q[j] = empirical_quantile(head[order_ok[: k[j]]], alpha)
    return QuantilePath(q=q, n=n.astype("int64"))


def historical_var(
    returns: np.ndarray, origins_at: np.ndarray, window: int, alpha: float = ALPHA
) -> np.ndarray:
    """Plain historical simulation: ``-quantile(R_{t-window+1..t})``; NaN if any is missing."""
    r = np.asarray(returns, dtype="float64")
    out = np.full(len(origins_at), np.nan)
    for j, p in enumerate(np.asarray(origins_at, dtype="int64")):
        if p - window + 1 < 0:
            continue
        w = r[p - window + 1 : p + 1]
        if np.isfinite(w).all():
            out[j] = -empirical_quantile(w, alpha)
    return out


def var_from_quantile(sigma2: np.ndarray, q: np.ndarray) -> np.ndarray:
    return -np.sqrt(np.asarray(sigma2, dtype="float64")) * np.asarray(q, dtype="float64")


def breaches(returns: np.ndarray, var: np.ndarray) -> np.ndarray:
    """``R < -VaR`` (strict). Inputs must be finite."""
    r, v = np.asarray(returns, dtype="float64"), np.asarray(var, dtype="float64")
    if not (np.isfinite(r).all() and np.isfinite(v).all()):
        raise VarError("breaches need finite returns and VaR")
    return r < -v


def pinball_loss(returns: np.ndarray, var: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Quantile loss of ``Q = -VaR`` at level ``alpha``: ``(alpha - 1{R < Q})(R - Q)``."""
    r, qv = np.asarray(returns, dtype="float64"), -np.asarray(var, dtype="float64")
    return (alpha - (r < qv)) * (r - qv)


# --------------------------------------------------------------------------- tests


def _clamp(lr: float) -> float:
    if lr < -CLAMP:
        raise VarError(f"likelihood ratio {lr} is materially negative")
    return max(lr, 0.0)


def kupiec(t: int, n: int, p: float = ALPHA) -> dict:
    """Kupiec POF likelihood ratio, chi2(1) (K1)."""
    if t < 0 or n < 0 or n > t:
        raise VarError("need 0 <= N <= T")
    if t == 0:
        return {"lr_pof": np.nan, "p_pof": np.nan, "status_pof": "no_observations"}
    pi = n / t
    ll0 = xlogy(t - n, 1 - p) + xlogy(n, p)
    ll1 = xlog1py(t - n, -pi) + xlogy(n, pi)
    lr = _clamp(float(-2.0 * (ll0 - ll1)))
    return {"lr_pof": lr, "p_pof": float(stats.chi2.sf(lr, 1)), "status_pof": "ok"}


def transition_counts(breach: np.ndarray, positions: np.ndarray) -> dict[str, int]:
    """``n_ij`` over pairs of evaluated sessions that are adjacent on the calendar."""
    b = np.asarray(breach, dtype=bool)
    pos = np.asarray(positions, dtype="int64")
    if len(b) != len(pos):
        raise VarError("breach and positions differ in length")
    if (np.diff(pos) <= 0).any():
        raise VarError("positions must be strictly increasing")
    adj = np.diff(pos) == 1
    a, c = b[:-1][adj], b[1:][adj]
    return {
        "n00": int(np.sum(~a & ~c)),
        "n01": int(np.sum(~a & c)),
        "n10": int(np.sum(a & ~c)),
        "n11": int(np.sum(a & c)),
    }


def christoffersen(n00: int, n01: int, n10: int, n11: int) -> dict:
    """Independence likelihood ratio, chi2(1) (K2), with explicit undefined statuses."""
    n = n00 + n01 + n10 + n11
    nan = {"lr_ind": np.nan, "p_ind": np.nan}
    if n == 0:
        return {**nan, "status_ind": "insufficient_transitions"}
    if n01 + n11 == 0:
        return {**nan, "status_ind": "no_breaches"}
    if n10 + n11 == 0:
        return {**nan, "status_ind": "no_session_after_breach"}
    if n00 + n01 == 0:
        return {**nan, "status_ind": "no_session_after_non_breach"}
    pi01, pi11, pi = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / n
    ll_r = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_u = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = _clamp(float(-2.0 * (ll_r - ll_u)))
    return {"lr_ind": lr, "p_ind": float(stats.chi2.sf(lr, 1)), "status_ind": "ok"}


def conditional_coverage(pof: dict, ind: dict) -> dict:
    """``LR_cc = LR_pof + LR_ind``, chi2(2) (K3); undefined if either part is."""
    if pof["status_pof"] != "ok":
        return {"lr_cc": np.nan, "p_cc": np.nan, "status_cc": pof["status_pof"]}
    if ind["status_ind"] != "ok":
        return {"lr_cc": np.nan, "p_cc": np.nan, "status_cc": ind["status_ind"]}
    lr = pof["lr_pof"] + ind["lr_ind"]
    return {"lr_cc": lr, "p_cc": float(stats.chi2.sf(lr, 2)), "status_cc": "ok"}


def longest_run(breach: np.ndarray, positions: np.ndarray) -> int:
    """Longest run of breaches on calendar-adjacent sessions."""
    b = np.asarray(breach, dtype=bool)
    pos = np.asarray(positions, dtype="int64")
    best = run = 0
    for i in range(len(b)):
        if b[i] and i > 0 and b[i - 1] and pos[i] - pos[i - 1] == 1:
            run += 1
        else:
            run = 1 if b[i] else 0
        best = max(best, run)
    return best


def coverage(
    returns: np.ndarray, var: np.ndarray, positions: np.ndarray, alpha: float = ALPHA
) -> dict:
    """Coverage statistics of one VaR series on its evaluation sessions."""
    r = np.asarray(returns, dtype="float64")
    v = np.asarray(var, dtype="float64")
    b = breaches(r, v)
    t, n = len(b), int(b.sum())
    counts = transition_counts(b, positions)
    pof, ind = kupiec(t, n, alpha), christoffersen(**counts)
    out = {
        "T": t,
        "expected": alpha * t,
        "breaches": n,
        "rate": n / t if t else np.nan,
        **pof,
        **ind,
        **conditional_coverage(pof, ind),
        **counts,
        "longest_run": longest_run(b, positions),
        "pinball": float(np.mean(pinball_loss(r, v, alpha))) if t else np.nan,
        "var_mean": float(np.mean(v)) if t else np.nan,
    }
    if t:
        for qq in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
            out[f"var_q{round(qq * 100):02d}"] = float(np.quantile(v, qq))
        out["var_max"] = float(np.max(v))
    return out
