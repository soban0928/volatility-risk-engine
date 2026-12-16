"""Monte Carlo calibration of Diebold-Mariano inference (milestone 3 follow-up).

This module compares long-run-variance (LRV) estimators for the DM test on
synthetic loss differentials only. It does not change ``tests_stat``: the
specified test (Bartlett, E2 lag, HLN) stays in force until an amendment is
approved.

Estimators (``h`` = forecast horizon = 5), with their reference distribution:

- ``bartlett_e2``: Bartlett, lag ``max(4, floor(4(n/100)^{2/9}))``; HLN factor,
  t(n-1). The specified test (E2).
- ``rect_h1``: rectangular (truncated) weights, lag ``h-1``; HLN factor, t(n-1).
  The original Diebold-Mariano (1995) estimator, for which HLN (1997) derived
  their correction.
- ``bartlett_and``: Bartlett, Andrews (1991) AR(1) plug-in bandwidth; HLN, t(n-1).
- ``qs_and``: Quadratic Spectral, Andrews (1991) AR(1) plug-in bandwidth; HLN, t(n-1).
- ``ewc``: equal-weighted cosine with ``B = floor(0.4 n^{2/3})`` (Lazarus, Lewis,
  Stock and Watson 2018); t(B), no HLN (fixed-smoothing asymptotics).

Autocovariances are ``gamma_j = (1/n) sum (d_t - dbar)(d_{t-j} - dbar)``.
Bartlett, QS and EWC estimates are non-negative by construction (positive
unless the series is constant). The rectangular estimate can be negative or
zero; such replications are counted as ``undefined`` and as non-rejections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal, stats

H = 5
ESTIMATORS = ("bartlett_e2", "rect_h1", "bartlett_and", "qs_and", "ewc")
DGPS = ("iid", "ma4", "sqerr_ma4", "ar_ma4", "garch_t_ma4")
# Held out from the estimator selection; used only in the confirmation run.
CONFIRMATION_DGPS = (*DGPS, "qlike_garch")
QLIKE_GARCH = (0.02, 0.08, 0.90)  # daily GARCH(1,1), persistence 0.98, unit variance
QLIKE_ERROR = (0.9, 0.3)  # AR(1) coefficient and sd of the log forecast errors
_THETA = np.ones(H) / math.sqrt(H)  # overlap filter: unit variance, MA(h-1)
_BURN = 500
AR_PHI = 0.7
GARCH = (0.05, 0.10, 0.85)  # omega, alpha, beta: unconditional variance 1
T_DF = 5


def long_run_sd(dgp: str) -> float:
    """True long-run standard deviation ``omega`` of each DGP (analytic).

    - iid N(0,1): 1.
    - MA(4) overlap of unit-variance white noise: ``(sum theta)^2 = 5``.
    - AR(1) (phi) then overlap: ``5 / (1 - phi)^2``.
    - GARCH(1,1) with standardised t(5) then overlap: the GARCH series is a
      martingale difference with variance 1, so ``5``.
    - squared-error differential ``u1^2 - u2^2`` with independent Gaussian MA(4)
      errors of unit variance: ``Cov(d_t, d_{t+k}) = 4 rho_k^2`` with
      ``rho_k = (5-k)/5``, so ``omega^2 = 4 (1 + 2 * 1.2) = 13.6``.
    """
    if dgp == "qlike_garch":
        return math.nan  # no closed form; the confirmation run reports size only
    return math.sqrt(
        {"iid": 1.0, "ma4": 5.0, "ar_ma4": 5.0 / (1 - AR_PHI) ** 2, "garch_t_ma4": 5.0}.get(
            dgp, 13.6
        )
    )


def simulate(dgp: str, reps: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """``reps x n`` loss differentials with mean zero (the null)."""
    if dgp == "iid":
        return rng.standard_normal((reps, n))
    if dgp == "ma4":
        e = rng.standard_normal((reps, n + H - 1))
        return signal.lfilter(_THETA, [1.0], e, axis=1)[:, H - 1 :]
    if dgp == "sqerr_ma4":
        e = rng.standard_normal((2, reps, n + H - 1))
        u = signal.lfilter(_THETA, [1.0], e, axis=2)[:, :, H - 1 :]
        return u[0] ** 2 - u[1] ** 2
    if dgp == "ar_ma4":
        e = rng.standard_normal((reps, n + _BURN))
        a = signal.lfilter([1.0], [1.0, -AR_PHI], e, axis=1)
        return signal.lfilter(_THETA, [1.0], a, axis=1)[:, _BURN:]
    if dgp == "garch_t_ma4":
        omega, alpha, beta = GARCH
        z = rng.standard_t(T_DF, (reps, n + _BURN)) / math.sqrt(T_DF / (T_DF - 2))
        x = np.empty_like(z)
        s2 = np.full(reps, omega / (1 - alpha - beta))
        for t in range(z.shape[1]):
            x[:, t] = np.sqrt(s2) * z[:, t]
            s2 = omega + alpha * x[:, t] ** 2 + beta * s2
        return signal.lfilter(_THETA, [1.0], x, axis=1)[:, _BURN:]
    if dgp == "qlike_garch":
        return _qlike_garch(reps, n, rng)
    raise ValueError(f"unknown DGP {dgp!r}")


def garch_rvar_paths(
    reps: int,
    n: int,
    rng: np.random.Generator,
    params: tuple[float, float, float] = QLIKE_GARCH,
    t_df: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Five-day realised variance and its true conditional mean under GARCH(1,1).

    ``r_t = sqrt(h_t) z_t`` with ``z`` standard normal or standardised
    Student t (``t_df``), ``h_{t+1} = omega + alpha r_t^2 + beta h_t``. For
    origin ``t``: ``RVar_t = sum_{i=1..5} r_{t+i}^2`` (overlapping) and
    ``V*_t = sum_{k=1..5} E_t[h_{t+k}] = 5 s2 + (sum_{k=0..4} p^k)(h_{t+1} - s2)``
    with ``p = alpha + beta`` and ``s2 = omega / (1 - p)``. ``h_{t+1}`` is known
    at the close of ``t``. Returns ``(V*, RVar)``, each ``reps x n``.
    """
    omega, alpha, beta = params
    persistence = alpha + beta
    sigma2 = omega / (1 - persistence)
    total = n + _BURN + H
    if t_df is None:
        z = rng.standard_normal((reps, total))
    else:
        z = rng.standard_t(t_df, (reps, total)) / math.sqrt(t_df / (t_df - 2))
    r = np.empty((reps, total))
    h = np.empty((reps, total + 1))
    h[:, 0] = sigma2
    for t in range(total):
        r[:, t] = np.sqrt(h[:, t]) * z[:, t]
        h[:, t + 1] = omega + alpha * r[:, t] ** 2 + beta * h[:, t]
    origins = np.arange(_BURN, _BURN + n)
    v_star = sigma2 * H + (persistence ** np.arange(H)).sum() * (h[:, origins + 1] - sigma2)
    sq = r**2
    rvar = sum(sq[:, origins + i] for i in range(1, H + 1))
    return v_star, rvar


def _qlike_garch(reps: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """QLIKE differentials of two equally accurate forecasts of GARCH realised variance.

    Returns follow a Gaussian GARCH(1,1) (``QLIKE_GARCH``); see
    ``garch_rvar_paths`` for the target and its conditional mean ``V*``.
    Forecasts ``V_a = V* exp(eta_a)`` and ``V_b = V* exp(eta_b)`` have
    independent, identically distributed AR(1) log errors, so ``(V_a, V_b)`` is
    exchangeable given the returns and ``E[d] = 0`` exactly. The differential
    is persistent, heteroskedastic and heavy-tailed: a realistic stress case.
    """
    phi, sd = QLIKE_ERROR
    v_star, rvar = garch_rvar_paths(reps, n, rng)
    eta = signal.lfilter(
        [sd * math.sqrt(1 - phi**2)], [1.0, -phi], rng.standard_normal((2, reps, n + _BURN)), axis=2
    )[:, :, _BURN:]
    va, vb = v_star * np.exp(eta[0]), v_star * np.exp(eta[1])

    def qlike(v):
        x = rvar / v
        return x - np.log(x) - 1

    return qlike(va) - qlike(vb)


def autocovariances(d: np.ndarray) -> np.ndarray:
    """``gamma_j``, ``j = 0..n-1``, for each row, divided by ``n`` (FFT)."""
    n = d.shape[1]
    e = d - d.mean(axis=1, keepdims=True)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(e, size, axis=1)
    return np.fft.irfft(f * np.conj(f), size, axis=1)[:, :n] / n


def e2_lag(n: int) -> int:
    return max(4, math.floor(4 * (n / 100) ** (2 / 9)))


def andrews_rho(gamma: np.ndarray) -> np.ndarray:
    """AR(1) coefficient for the Andrews plug-in, clipped to ``|rho| <= 0.97``."""
    return np.clip(gamma[:, 1] / gamma[:, 0], -0.97, 0.97)


def bartlett_andrews_bandwidth(rho: np.ndarray, n: int) -> np.ndarray:
    """Andrews (1991): ``S = 1.1447 (alpha(1) n)^{1/3}``.

    ``alpha(1) = 4 rho^2 / ((1 - rho)^2 (1 + rho)^2)``.
    """
    a1 = 4 * rho**2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    return 1.1447 * (a1 * n) ** (1 / 3)


def qs_andrews_bandwidth(rho: np.ndarray, n: int) -> np.ndarray:
    """Andrews (1991): ``S = 1.3221 (alpha(2) n)^{1/5}``, ``alpha(2) = 4rho^2/(1-rho)^4``."""
    a2 = 4 * rho**2 / (1 - rho) ** 4
    return 1.3221 * (a2 * n) ** (1 / 5)


def qs_kernel(x: np.ndarray) -> np.ndarray:
    """``k(x) = 25/(12 pi^2 x^2) (sin(6 pi x/5)/(6 pi x/5) - cos(6 pi x/5))``, ``k(0) = 1``."""
    z = 6 * math.pi * x / 5
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 25 / (12 * math.pi**2 * x**2) * (np.sin(z) / z - np.cos(z))
    return np.where(x == 0, 1.0, k)


def ewc_b(n: int) -> int:
    """Lazarus, Lewis, Stock and Watson (2018): ``B = floor(0.4 n^{2/3})``."""
    return max(1, math.floor(0.4 * n ** (2 / 3)))


def ewc_lrv(d: np.ndarray) -> np.ndarray:
    """``(1/B) sum_{j=1..B} Lambda_j^2``.

    ``Lambda_j = sqrt(2/n) sum_t cos(pi j (t - 1/2) / n) d_t``.
    """
    n = d.shape[1]
    b = ewc_b(n)
    t = np.arange(1, n + 1) - 0.5
    basis = math.sqrt(2 / n) * np.cos(math.pi * np.outer(t, np.arange(1, b + 1)) / n)
    lam = (d - d.mean(axis=1, keepdims=True)) @ basis
    return (lam**2).mean(axis=1)


def lrv(name: str, d: np.ndarray, gamma: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """LRV estimates for each row, and the reference t degrees of freedom."""
    n = d.shape[1]
    if name == "ewc":
        return ewc_lrv(d), float(ewc_b(n))
    gamma = autocovariances(d) if gamma is None else gamma
    j = np.arange(n)
    if name == "bartlett_e2":
        w = np.clip(1 - j / (e2_lag(n) + 1), 0, None)[None, :]
    elif name == "rect_h1":
        w = (j <= H - 1).astype(float)[None, :]
    elif name == "bartlett_and":
        s = bartlett_andrews_bandwidth(andrews_rho(gamma), n)[:, None]
        w = np.clip(1 - j[None, :] / np.maximum(s, 1e-12), 0, None)
    elif name == "qs_and":
        s = qs_andrews_bandwidth(andrews_rho(gamma), n)[:, None]
        w = qs_kernel(j[None, :] / np.maximum(s, 1e-12))
    else:
        raise ValueError(f"unknown estimator {name!r}")
    w = np.broadcast_to(w, gamma.shape).copy()
    w[:, 0] = 1.0
    return gamma[:, 0] + 2 * (w[:, 1:] * gamma[:, 1:]).sum(axis=1), float(n - 1)


def hln(n: int, h: int = H) -> float:
    return math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)


def dm_reject(name: str, d: np.ndarray, gamma: np.ndarray, level: float = 0.05):
    """Two-sided rejections at ``level``, undefined (non-positive LRV) flags and ``|stat|``.

    Undefined replications have ``|stat| = 0`` and never reject.
    """
    n = d.shape[1]
    v, df = lrv(name, d, gamma)
    undefined = ~(v > 0)
    stat = d.mean(axis=1) / np.sqrt(np.where(undefined, np.nan, v) / n)
    if name != "ewc":
        stat = stat * hln(n)
    crit = stats.t.ppf(1 - level / 2, df)
    absolute = np.abs(np.nan_to_num(stat, nan=0.0))
    return (absolute > crit) & ~undefined, undefined, absolute


@dataclass(frozen=True)
class Design:
    sizes: tuple[int, ...] = (500, 1200, 2000, 4000)
    seeds: tuple[int, ...] = (20261211, 20261212, 20261213, 20261214, 20261215)
    reps: int = 2000
    effect: float = 2.5  # alternative: mean = effect * omega / sqrt(n)
    level: float = 0.05


CONFIRMATION = Design(seeds=(20261221, 20261222, 20261223, 20261224, 20261225))
CONFIRMATION_ESTIMATORS = ("ewc", "bartlett_e2")


def run(design: Design | None = None, dgps=DGPS, estimators=ESTIMATORS) -> list[dict]:
    """One row per (dgp, n, case, seed, estimator) with counts.

    Null and alternative share the same draws (the alternative adds a constant
    mean), so their comparison uses common random numbers. Size-adjusted power
    uses, as critical value, the ``1 - level`` quantile of ``|stat|`` among the
    same seed's null replications for that estimator.
    """
    design = design or Design()
    rows = []
    for dgp in dgps:
        omega = long_run_sd(dgp)
        for n in design.sizes:
            for seed in design.seeds:
                rng = np.random.default_rng([seed, n, CONFIRMATION_DGPS.index(dgp)])
                d0 = simulate(dgp, design.reps, n, rng)
                gamma = autocovariances(d0)  # demeaned: identical under the shifted alternative
                null_crit = {}
                cases = (("null", 0.0), ("alternative", design.effect * omega / math.sqrt(n)))
                if math.isnan(omega):
                    cases = cases[:1]
                for case, shift in cases:
                    d = d0 + shift
                    for est in estimators:
                        rej, undef, absolute = dm_reject(est, d, gamma, design.level)
                        if case == "null":
                            null_crit[est] = float(np.quantile(absolute, 1 - design.level))
                            adjusted = -1
                        else:
                            adjusted = int((absolute > null_crit[est]).sum())
                        rows.append(
                            {
                                "dgp": dgp,
                                "n": n,
                                "case": case,
                                "seed": seed,
                                "estimator": est,
                                "reps": design.reps,
                                "rejections": int(rej.sum()),
                                "undefined": int(undef.sum()),
                                "size_adjusted_rejections": adjusted,
                            }
                        )
    return rows


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def summarise(results) -> pd.DataFrame:
    """Pool seeds: rate, Wilson 95% interval, per-seed range, undefined count."""
    frame = pd.DataFrame(results)
    out = []
    for key, g in frame.groupby(["dgp", "n", "case", "estimator"], sort=False):
        k, total = int(g["rejections"].sum()), int(g["reps"].sum())
        lo, hi = wilson(k, total)
        per_seed = g["rejections"] / g["reps"]
        row = dict(zip(["dgp", "n", "case", "estimator"], key, strict=True))
        row.update(
            reps=total,
            rate=k / total,
            ci_low=lo,
            ci_high=hi,
            seed_min=float(per_seed.min()),
            seed_max=float(per_seed.max()),
            undefined=int(g["undefined"].sum()),
        )
        if key[2] == "alternative":
            ka = int(g["size_adjusted_rejections"].sum())
            row["size_adjusted_rate"] = ka / total
        out.append(row)
    return pd.DataFrame(out)
