"""Performance statistics and the S6 stationary bootstrap (``docs/BACKTESTING.md`` section 7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

ANNUAL = 252
ROLLING = 66
TARGET_BAND = (0.08, 0.12)


def max_drawdown(nav: np.ndarray, start: float = 1.0) -> float:
    """``max (1 - NAV_s / running peak)``, with the starting NAV in the running peak."""
    path = np.concatenate([[start], np.asarray(nav, dtype="float64")])
    peak = np.maximum.accumulate(path)
    return float(np.max(1.0 - path / peak))


def sharpe(excess: np.ndarray) -> float:
    x = np.asarray(excess, dtype="float64")
    sd = x.std(ddof=1)
    return float(np.sqrt(ANNUAL) * x.mean() / sd) if sd > 0 else np.nan


def sortino(excess: np.ndarray) -> float:
    x = np.asarray(excess, dtype="float64")
    down = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    return float(ANNUAL * x.mean() / (np.sqrt(ANNUAL) * down)) if down > 0 else np.nan


def moments(x: np.ndarray) -> tuple[float, float]:
    """Population skewness and excess kurtosis (``bias=True``, Fisher)."""
    x = np.asarray(x, dtype="float64")
    z = x - x.mean()
    m2 = np.mean(z**2)
    if m2 == 0:
        return np.nan, np.nan
    return float(np.mean(z**3) / m2**1.5), float(np.mean(z**4) / m2**2 - 3.0)


def rolling_vol(returns: np.ndarray, window: int = ROLLING) -> np.ndarray:
    """Annualised rolling standard deviation (``ddof = 1``) of complete windows."""
    s = pd.Series(np.asarray(returns, dtype="float64"))
    return (s.rolling(window).std(ddof=1) * np.sqrt(ANNUAL)).dropna().to_numpy()


def return_stats(
    n_ret: np.ndarray, rf: np.ndarray, start_nav: float = 1.0, target_vol: float | None = None
) -> dict[str, float]:
    """Return statistics of one series of session returns (net or gross)."""
    n_ret = np.asarray(n_ret, dtype="float64")
    nav = start_nav * np.cumprod(1.0 + n_ret)
    n = len(n_ret)
    excess = n_ret - np.asarray(rf, dtype="float64")
    final = float(nav[-1])
    cagr = final ** (ANNUAL / n) - 1.0 if final > 0 else -1.0
    mdd = max_drawdown(nav, 1.0)
    vol = float(np.sqrt(ANNUAL) * n_ret.std(ddof=1))
    skew, kurt = moments(n_ret)
    out = {
        "sessions": n,
        "cumulative_return": final - 1.0,
        "cagr": cagr,
        "arithmetic_mean_ann": float(ANNUAL * n_ret.mean()),
        "volatility_ann": vol,
        "sharpe": sharpe(excess),
        "sortino": sortino(excess),
        "max_drawdown": mdd,
        "calmar": cagr / mdd if mdd > 0 else np.nan,
        "skewness": skew,
        "excess_kurtosis": kurt,
        "worst_session": float(n_ret.min()),
    }
    if target_vol is not None:
        roll = rolling_vol(n_ret)
        out.update(
            {
                "vol_minus_target": vol - target_vol,
                "rolling_vol_mean": float(roll.mean()) if len(roll) else np.nan,
                "rolling_vol_sd": float(roll.std(ddof=1)) if len(roll) > 1 else np.nan,
                "rolling_vol_q05": float(np.quantile(roll, 0.05)) if len(roll) else np.nan,
                "rolling_vol_q95": float(np.quantile(roll, 0.95)) if len(roll) else np.nan,
                "rolling_vol_rmse": float(np.sqrt(np.mean((roll - target_vol) ** 2)))
                if len(roll)
                else np.nan,
                "rolling_outside_band": float(
                    np.mean((roll < TARGET_BAND[0]) | (roll > TARGET_BAND[1]))
                )
                if len(roll)
                else np.nan,
            }
        )
    return out


def weight_stats(h: np.ndarray) -> dict[str, float]:
    h = np.asarray(h, dtype="float64")
    q = np.quantile(h, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "weight_mean": float(h.mean()),
        **{
            f"weight_q{int(p * 100):02d}": float(v)
            for p, v in zip((0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99), q, strict=True)
        },
        "weight_max": float(h.max()),
        "weight_min": float(h.min()),
    }


def stationary_indices(
    n: int, n_resamples: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices ``(n_resamples, n)``, circular.

    Each position starts a new block with probability ``1 / mean_block``
    (geometric block lengths); otherwise it continues the previous index + 1.
    """
    p = 1.0 / mean_block
    starts = rng.integers(0, n, size=(n_resamples, n))
    new = rng.random((n_resamples, n)) < p
    new[:, 0] = True
    idx = np.empty((n_resamples, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for j in range(1, n):
        idx[:, j] = np.where(new[:, j], starts[:, j], (idx[:, j - 1] + 1) % n)
    return idx


def bootstrap_sharpe(
    excess: np.ndarray,
    names: list[str],
    benchmark: str,
    n_resamples: int,
    mean_block: float,
    seed: int,
    chunk: int = 500,
) -> pd.DataFrame:
    """95% percentile intervals for each Sharpe ratio and its difference to ``benchmark``.

    ``excess`` is ``(n, k)``; every column is resampled with the same indices (paired).
    """
    x = np.asarray(excess, dtype="float64")
    n, k = x.shape
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, k))
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        idx = stationary_indices(n, m, mean_block, rng)
        sample = x[idx]  # (m, n, k)
        mean = sample.mean(axis=1)
        sd = sample.std(axis=1, ddof=1)
        draws[done : done + m] = np.sqrt(ANNUAL) * mean / sd
        done += m
    b = names.index(benchmark)
    rows = []
    for j, name in enumerate(names):
        point = sharpe(x[:, j])
        lo, hi = np.quantile(draws[:, j], [0.025, 0.975])
        diff = draws[:, j] - draws[:, b]
        dlo, dhi = np.quantile(diff, [0.025, 0.975])
        rows.append(
            {
                "series": name,
                "sharpe": point,
                "sharpe_lo": float(lo),
                "sharpe_hi": float(hi),
                "diff_vs_benchmark": point - sharpe(x[:, b]),
                "diff_lo": float(dlo) if j != b else np.nan,
                "diff_hi": float(dhi) if j != b else np.nan,
            }
        )
    return pd.DataFrame(rows)
