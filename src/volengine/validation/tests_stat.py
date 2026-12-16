"""Mincer-Zarnowitz, Diebold-Mariano and Holm (specification 6, E2, E3; amended 2026-12-11).

All tests take one chronological series (one asset, or a cross-sectional
average by date for pooled comparisons): ticker-date panel rows are never
treated as independent observations.

Every result carries a ``status``. When a statistic is undefined (too few
observations, a constant loss differential, a zero variance estimate, a
singular regression) the status says so and the statistic and p-value are
NaN; no p-value is invented.

Diebold-Mariano inference (amendment approved 2026-12-11, see
``docs/robustness/EWC_DM.md``): the primary test uses the equal-weighted
cosine (EWC) long-run variance with ``B = floor(0.4 n^(2/3))`` basis functions
and Student t(B) critical values (fixed-smoothing). The originally specified
test (Bartlett, E2 lag, HLN factor, t(n-1)) is kept unchanged as
``diebold_mariano_legacy``, a sensitivity comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

HORIZON = 5
MIN_OBS = 30  # below this no test statistic is reported
EWC_CONSTANT = 0.4  # Lazarus, Lewis, Stock and Watson (2018)
# An EWC estimate at or below this multiple of the sample variance is treated
# as zero: the series is (numerically) orthogonal to every cosine used.
ZERO_LRV_RELATIVE = 1e-12


def hac_lag(n: int) -> int:
    """E2: ``max(4, floor(4 * (n/100)^(2/9)))``."""
    return max(4, math.floor(4 * (n / 100) ** (2 / 9)))


def bartlett_weights(lag: int) -> np.ndarray:
    """``w_j = 1 - j/(lag+1)`` for ``j = 0..lag``."""
    return 1.0 - np.arange(lag + 1) / (lag + 1)


def long_run_variance(u: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) long-run variance of a series about its mean.

    ``gamma_j = (1/n) sum_{t=j+1..n} (u_t - ubar)(u_{t-j} - ubar)``,
    ``LRV = gamma_0 + 2 sum_{j=1..lag} w_j gamma_j``. Non-negative by construction.
    """
    u = np.asarray(u, dtype="float64")
    n = len(u)
    e = u - u.mean()
    w = bartlett_weights(lag)
    gammas = [float(e[j:] @ e[: n - j]) / n for j in range(min(lag, n - 1) + 1)]
    return gammas[0] + 2.0 * sum(w[j] * gammas[j] for j in range(1, len(gammas)))


def ewc_basis_count(n: int) -> int:
    """``B = floor(0.4 n^(2/3))``, at least 1 (``n >= 30`` gives ``B >= 3``)."""
    return max(1, math.floor(EWC_CONSTANT * n ** (2 / 3)))


def ewc_basis(n: int, b: int) -> np.ndarray:
    """``n x b`` matrix ``phi[t, j] = sqrt(2/n) cos(pi j (t - 1/2) / n)``, ``t, j >= 1``.

    These are the type-II discrete cosines. For ``1 <= j <= n-1`` each column
    sums to exactly zero and the columns are orthonormal, so the projections
    are unaffected by the mean of the series (Sun 2013, Assumption 1(iv)).
    """
    t = np.arange(1, n + 1) - 0.5
    return math.sqrt(2.0 / n) * np.cos(math.pi * np.outer(t, np.arange(1, b + 1)) / n)


def ewc_long_run_variance(u: np.ndarray, b: int | None = None) -> np.ndarray | float:
    """EWC long-run variance (matrix): ``(1/B) sum_j Lambda_j Lambda_j'``.

    ``Lambda_j = sum_t phi[t, j] u_t`` for a series ``u`` (``n``) or a vector
    series (``n x p``). Non-negative (positive semi-definite) by construction:
    it is a mean of squares (outer products). It is zero whenever ``u`` is
    orthogonal to all ``B`` cosines, which a non-constant series can be, so it
    is not necessarily strictly positive.
    """
    u = np.asarray(u, dtype="float64")
    n = u.shape[0]
    b = ewc_basis_count(n) if b is None else b
    lam = ewc_basis(n, b).T @ u
    if u.ndim == 1:
        return float(lam @ lam) / b
    return lam.T @ lam / b


@dataclass(frozen=True)
class DMResult:
    n: int
    method: str  # "ewc" (primary) or "bartlett_hln" (legacy sensitivity)
    bandwidth: int  # EWC: number of cosines B; legacy: Bartlett lag (E2)
    df: float  # degrees of freedom of the Student t reference
    mean_diff: float  # mean of d_t = loss_a_t - loss_b_t; > 0 means b is more accurate
    statistic: float
    p_value: float  # two-sided
    status: str


def _dm_inputs(loss_a, loss_b):
    d = np.asarray(loss_a, dtype="float64") - np.asarray(loss_b, dtype="float64")
    n = len(d)
    if n < MIN_OBS or not np.isfinite(d).all():
        status = "insufficient observations" if n < MIN_OBS else "non-finite losses"
        return d, status
    if np.ptp(d) == 0:
        return d, "constant loss differential"
    return d, "ok"


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray) -> DMResult:
    """Diebold-Mariano test of equal predictive accuracy, EWC fixed-smoothing (primary).

    - Loss differential ``d_t = L(a)_t - L(b)_t`` in chronological order;
      ``H0: E[d_t] = 0``, two-sided alternative.
    - ``Omega = (1/B) sum_{j=1..B} Lambda_j^2`` with
      ``Lambda_j = sqrt(2/n) sum_t cos(pi j (t - 1/2)/n) d_t`` and
      ``B = floor(0.4 n^(2/3))`` (Lazarus, Lewis, Stock and Watson 2018).
    - ``t = sqrt(n) dbar / sqrt(Omega)``, compared with Student t on ``B``
      degrees of freedom (Sun 2013, Theorem 1, ``p = 1``). No HLN factor.

    Undefined cases (status, NaN statistic and p-value): fewer than
    ``MIN_OBS`` observations, non-finite losses, a constant differential, and
    a zero variance estimate (``Omega <= 1e-12 x`` the sample variance).
    """
    d, status = _dm_inputs(loss_a, loss_b)
    n = len(d)
    mean = float(d.mean()) if n else math.nan
    if status != "ok":
        b = ewc_basis_count(n) if n >= MIN_OBS else 0
        return DMResult(n, "ewc", b, float(b), mean, math.nan, math.nan, status)
    b = ewc_basis_count(n)
    omega = ewc_long_run_variance(d, b)
    if not omega > ZERO_LRV_RELATIVE * float(d.var()):
        return DMResult(n, "ewc", b, float(b), mean, math.nan, math.nan, "zero long-run variance")
    statistic = math.sqrt(n) * mean / math.sqrt(omega)
    p = 2.0 * float(stats.t.sf(abs(statistic), df=b))
    return DMResult(n, "ewc", b, float(b), mean, statistic, p, "ok")


def diebold_mariano_legacy(
    loss_a: np.ndarray, loss_b: np.ndarray, horizon: int = HORIZON
) -> DMResult:
    """The originally specified test, kept as a sensitivity comparison (unchanged).

    - ``DM = dbar / sqrt(LRV(d) / n)`` with Bartlett LRV and lag ``hac_lag(n)`` (E2).
    - Harvey-Leybourne-Newbold: ``DM* = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)``,
      compared with Student t on ``n - 1`` degrees of freedom.

    HLN derived the correction for a rectangular kernel with ``h - 1`` lags.
    The milestone 3 calibration study found this combination oversized
    (about 7%-17% at a nominal 5% under MA(4)-type dependence).
    """
    d, status = _dm_inputs(loss_a, loss_b)
    n = len(d)
    mean = float(d.mean()) if n else math.nan
    if status in ("insufficient observations", "non-finite losses"):
        return DMResult(n, "bartlett_hln", 0, math.nan, mean, math.nan, math.nan, status)
    lag = hac_lag(n)
    if status != "ok":
        return DMResult(n, "bartlett_hln", lag, n - 1.0, mean, math.nan, math.nan, status)
    lrv = long_run_variance(d, lag)
    if not lrv > 0:
        return DMResult(
            n,
            "bartlett_hln",
            lag,
            n - 1.0,
            mean,
            math.nan,
            math.nan,
            "non-positive long-run variance",
        )
    dm = mean / math.sqrt(lrv / n)
    k = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = k * dm
    p = 2.0 * float(stats.t.sf(abs(statistic), df=n - 1))
    return DMResult(n, "bartlett_hln", lag, n - 1.0, mean, statistic, p, "ok")


@dataclass(frozen=True)
class MZResult:
    n: int
    lag: int
    a: float
    b: float
    se_a: float
    se_b: float
    r2: float
    wald: float  # H0: a = 0 and b = 1, HAC covariance
    p_value: float  # chi2(2) (bartlett) or F(2, B-1) of the scaled statistic (ewc_f)
    status: str
    method: str = "bartlett"
    inference: str = "exploratory"  # see docs/robustness/MZ_CALIBRATION.md


def mincer_zarnowitz(
    realised: np.ndarray, forecast: np.ndarray, method: str = "bartlett"
) -> MZResult:
    """``RVar_t = a + b V_t + e_t`` by OLS, HAC covariance, Wald test of ``a = 0, b = 1``.

    Covariance: ``(X'X)^-1 S (X'X)^-1``.

    - ``method="bartlett"`` (as specified): ``S = sum_j w_j sum_t (x_t e_t)(x_{t-j} e_{t-j})'``
      (both directions for ``j > 0``), Bartlett weights, E2 lag, no small-sample
      correction; ``W`` against chi-squared(2).
    - ``method="ewc_f"``: ``S = (n/B) sum_j Lambda_j Lambda_j'`` with
      ``Lambda_j = sum_t phi_j(t) x_t e_t`` (EWC, ``B = floor(0.4 n^(2/3))``);
      ``((B-1)/(2B)) W`` against ``F(2, B-1)`` (Sun 2013, Theorem 1).

    The 2026-12-11 calibration study found both variants oversized under
    realistic designs, so MZ p-values are **exploratory** (``inference``
    field); coefficients and R^2 are reported as estimates. Undefined cases
    return NaN statistics with a status.
    """
    if method not in ("bartlett", "ewc_f"):
        raise ValueError(f"unknown method {method!r}")
    y = np.asarray(realised, dtype="float64")
    v = np.asarray(forecast, dtype="float64")
    n = len(y)
    nan = math.nan
    if n < MIN_OBS:
        return MZResult(
            n, 0, nan, nan, nan, nan, nan, nan, nan, "insufficient observations", method
        )
    if not (np.isfinite(y).all() and np.isfinite(v).all()):
        return MZResult(n, 0, nan, nan, nan, nan, nan, nan, nan, "non-finite values", method)
    x = np.column_stack([np.ones(n), v])
    xtx = x.T @ x
    if np.linalg.matrix_rank(x) < 2 or np.linalg.cond(xtx) > 1e14:
        return MZResult(n, 0, nan, nan, nan, nan, nan, nan, nan, "singular regression", method)
    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ x.T @ y
    e = y - x @ beta
    g = x * e[:, None]
    if method == "bartlett":
        lag = hac_lag(n)
        w = bartlett_weights(lag)
        s = g.T @ g
        for j in range(1, lag + 1):
            cross = g[j:].T @ g[:-j]
            s += w[j] * (cross + cross.T)
    else:
        lag = ewc_basis_count(n)
        s = n * ewc_long_run_variance(g, lag)
    cov = xtx_inv @ s @ xtx_inv
    diff = beta - np.array([0.0, 1.0])
    try:
        wald = float(diff @ np.linalg.solve(cov, diff))
    except np.linalg.LinAlgError:
        return MZResult(n, lag, *beta, nan, nan, nan, nan, nan, "singular covariance", method)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(e @ e) / ss_tot if ss_tot > 0 else nan
    if method == "bartlett":
        p = float(stats.chi2.sf(wald, df=2))
    else:
        p = float(stats.f.sf((lag - 1) / (2 * lag) * wald, 2, lag - 1))
    se = np.sqrt(np.diag(cov))
    return MZResult(
        n,
        lag,
        float(beta[0]),
        float(beta[1]),
        float(se[0]),
        float(se[1]),
        r2,
        wald,
        p,
        "ok",
        method,
    )


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values within one family.

    The family size ``m`` counts every planned test, including those whose
    statistic is undefined (their adjusted value stays NaN). Counting them is
    conservative: an undefined test never makes the others easier to reject.
    """
    p = np.asarray(p_values, dtype="float64")
    m = len(p)
    out = np.full(m, np.nan)
    defined = np.flatnonzero(~np.isnan(p))
    order = defined[np.argsort(p[defined], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()
