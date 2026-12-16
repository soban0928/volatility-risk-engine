"""Monte Carlo calibration of the Mincer-Zarnowitz joint test (milestone 3 close-out).

Design and decision rule: ``docs/robustness/MZ_CALIBRATION.md`` (declared
before the run). Synthetic data only. ``RVar_t = a + b V_t + e_t`` with the
null ``a = 0, b = 1`` true by construction; the alternative replaces the
forecast by ``1.15 V_t``.

Variants (all with OLS coefficients; ``g_t = x_t e_t``, ``Q = X'X/n``,
``delta = (a, b - 1)``, ``W = n delta' (Q^-1 Omega Q^-1)^-1 delta``):

- ``legacy``: Bartlett ``Omega``, E2 lag, ``chi2(2)`` (as specified).
- ``ewc_f``: EWC ``Omega`` with ``B = floor(0.4 n^(2/3))``; ``((B-1)/(2B)) W``
  against ``F(2, B-1)`` (Sun 2013, Theorem 1).
- ``ewc_chi2``: EWC ``Omega`` against ``chi2(2)`` (diagnostic only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal, stats

from volengine.validation import tests_stat
from volengine.validation.calibration import _BURN, H, garch_rvar_paths, wilson

VARIANTS = ("legacy", "ewc_f", "ewc_chi2")
DGPS = ("iid_homo", "persist_ma4", "persist_ma4_het", "garch_rvar", "garch_t_rvar")
LOG_SD, LOG_PHI, NOISE = 0.5, 0.95, 0.5
GARCH_PARAMS = (0.02, 0.08, 0.90)
ALTERNATIVE_SCALE = 1.15
_THETA = np.ones(H) / math.sqrt(H)


def simulate(dgp: str, reps: int, n: int, rng: np.random.Generator):
    """``(V, RVar)``, each ``reps x n``, with ``E[RVar_t | V_t, past] = V_t``."""
    if dgp in ("garch_rvar", "garch_t_rvar"):
        return garch_rvar_paths(
            reps, n, rng, GARCH_PARAMS, t_df=5.0 if dgp == "garch_t_rvar" else None
        )
    if dgp == "iid_homo":
        v = np.exp(LOG_SD * rng.standard_normal((reps, n)))
        return v, v + NOISE * rng.standard_normal((reps, n))
    innov = rng.standard_normal((reps, n + _BURN)) * LOG_SD * math.sqrt(1 - LOG_PHI**2)
    v = np.exp(signal.lfilter([1.0], [1.0, -LOG_PHI], innov, axis=1)[:, _BURN:])
    u = signal.lfilter(_THETA, [1.0], rng.standard_normal((reps, n + H - 1)), axis=1)[:, H - 1 :]
    if dgp == "persist_ma4":
        return v, v + NOISE * u
    if dgp == "persist_ma4_het":
        return v, v + NOISE * v * u
    raise ValueError(f"unknown DGP {dgp!r}")


def _omega_bartlett(g0, g1, lag):
    n = g0.shape[1]
    w = tests_stat.bartlett_weights(lag)
    s00 = (g0 * g0).sum(1) / n
    s11 = (g1 * g1).sum(1) / n
    s01 = (g0 * g1).sum(1) / n
    for j in range(1, lag + 1):
        s00 += 2 * w[j] * (g0[:, j:] * g0[:, :-j]).sum(1) / n
        s11 += 2 * w[j] * (g1[:, j:] * g1[:, :-j]).sum(1) / n
        s01 += w[j] * ((g0[:, j:] * g1[:, :-j]).sum(1) + (g1[:, j:] * g0[:, :-j]).sum(1)) / n
    return s00, s01, s11


def _omega_ewc(g0, g1, b):
    basis = tests_stat.ewc_basis(g0.shape[1], b)
    l0, l1 = g0 @ basis, g1 @ basis
    return (l0 * l0).sum(1) / b, (l0 * l1).sum(1) / b, (l1 * l1).sum(1) / b


def wald_statistics(y: np.ndarray, v: np.ndarray) -> dict[str, np.ndarray]:
    """``W`` per replication for each LRV estimator (``legacy`` Bartlett, ``ewc``)."""
    n = y.shape[1]
    mv, my = v.mean(1, keepdims=True), y.mean(1, keepdims=True)
    vc = v - mv
    b = (vc * (y - my)).sum(1) / (vc * vc).sum(1)
    a = my[:, 0] - b * mv[:, 0]
    e = y - a[:, None] - b[:, None] * v
    g0, g1 = e, v * e
    q00, q01, q11 = np.ones(len(y)), mv[:, 0], (v * v).mean(1)
    det_q = q00 * q11 - q01 * q01
    # Q^-1 = [[q11, -q01], [-q01, q00]] / det
    i00, i01, i11 = q11 / det_q, -q01 / det_q, q00 / det_q
    d0, d1 = a, b - 1.0
    out = {}
    for name, (s00, s01, s11) in {
        "legacy": _omega_bartlett(g0, g1, tests_stat.hac_lag(n)),
        "ewc": _omega_ewc(g0, g1, tests_stat.ewc_basis_count(n)),
    }.items():
        # C = Q^-1 S Q^-1 / n (symmetric 2x2)
        m00 = i00 * s00 + i01 * s01
        m01 = i00 * s01 + i01 * s11
        m10 = i01 * s00 + i11 * s01
        m11 = i01 * s01 + i11 * s11
        c00 = (m00 * i00 + m01 * i01) / n
        c01 = (m00 * i01 + m01 * i11) / n
        c11 = (m10 * i01 + m11 * i11) / n
        det_c = c00 * c11 - c01 * c01
        out[name] = (c11 * d0 * d0 - 2 * c01 * d0 * d1 + c00 * d1 * d1) / det_c
    return out


def p_values(w: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    bb = tests_stat.ewc_basis_count(n)
    return {
        "legacy": stats.chi2.sf(w["legacy"], 2),
        "ewc_f": stats.f.sf((bb - 1) / (2 * bb) * w["ewc"], 2, bb - 1),
        "ewc_chi2": stats.chi2.sf(w["ewc"], 2),
    }


@dataclass(frozen=True)
class Design:
    sizes: tuple[int, ...] = (500, 1200, 2000, 4000)
    seeds: tuple[int, ...] = (20261231, 20261232, 20261233, 20261234, 20261235)
    reps: int = 1000
    level: float = 0.05


def run(design: Design | None = None, dgps=DGPS) -> list[dict]:
    design = design or Design()
    rows = []
    for dgp in dgps:
        for n in design.sizes:
            for seed in design.seeds:
                rng = np.random.default_rng([seed, n, DGPS.index(dgp)])
                v, y = simulate(dgp, design.reps, n, rng)
                null_p = p_values(wald_statistics(y, v), n)
                alt_p = p_values(wald_statistics(y, ALTERNATIVE_SCALE * v), n)
                for variant in VARIANTS:
                    crit = np.quantile(null_p[variant], design.level)  # size-adjusted cut-off
                    for case, p in (("null", null_p[variant]), ("alternative", alt_p[variant])):
                        rows.append(
                            {
                                "dgp": dgp,
                                "n": n,
                                "case": case,
                                "seed": seed,
                                "variant": variant,
                                "reps": design.reps,
                                "rejections": int((p < design.level).sum()),
                                "undefined": int((~np.isfinite(p)).sum()),
                                "size_adjusted_rejections": int((p < crit).sum())
                                if case == "alternative"
                                else -1,
                            }
                        )
    return rows


def summarise(results) -> pd.DataFrame:
    frame = pd.DataFrame(results)
    out = []
    for key, g in frame.groupby(["dgp", "n", "case", "variant"], sort=False):
        k, total = int(g["rejections"].sum()), int(g["reps"].sum())
        lo, hi = wilson(k, total)
        per_seed = g["rejections"] / g["reps"]
        row = dict(zip(["dgp", "n", "case", "variant"], key, strict=True))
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
            row["size_adjusted_rate"] = int(g["size_adjusted_rejections"].sum()) / total
        out.append(row)
    return pd.DataFrame(out)
