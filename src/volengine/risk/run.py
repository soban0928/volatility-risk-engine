"""Development VaR evaluation: forecasts, views, coverage and diagnostics.

Implements ``docs/VAR.md``. Variance forecasts come only from the stored,
verified prediction artifacts; nothing is refitted. Development data only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from volengine.backtest import run as BR
from volengine.backtest.strategy import PRIMARY_MODELS
from volengine.models.baselines import ewma_state
from volengine.risk import var as V

SCALING_DIAGNOSTIC = "garch_5d"  # GARCH's own V/252, diagnostic only (VAR.md 3.1)
MODELS = (*PRIMARY_MODELS, SCALING_DIAGNOSTIC)
HS = "hs"
METHODS = ("fhs", "normal")
CRISIS_WINDOWS = BR.CRISIS_WINDOWS  # specification E4
SPIKE_RATIO = BR.SPIKE_RATIO  # as in milestone 6
POST_SPIKE = 5  # origins after a spike counted as "post-spike"
EWMA_TOLERANCE = 1e-12
VIEW_ORDER = ("A", "B_on_A", "B")


def sigma2_for(model: str, v: np.ndarray, var_1d: np.ndarray | None, ann: int) -> np.ndarray:
    """One-day variance per ``docs/VAR.md`` section 3."""
    if model == "garch":
        if var_1d is None:
            raise V.VarError("garch needs the stored var_1d column")
        return np.asarray(var_1d, dtype="float64")
    return V.daily_variance_from_annual(v, ann)


@dataclass
class AssetResult:
    experiment: str
    ticker: str
    frame: pd.DataFrame  # one row per evaluation origin, model and method
    origins: dict  # eligibility summary
    residual_counts: pd.Series  # n_t at every VaR origin (identical across models)


def asset_var(exp: BR.Experiment, ticker: str) -> AssetResult:
    cfg = exp.cfg
    ann, mh, win = cfg.target.annualisation, cfg.var.min_history, cfg.var.hist_sim_window
    cal = exp.market.calendar
    origins = BR.common_spy(exp, ticker)
    pos = cal.get_indexer(origins)
    if (pos < 0).any():
        raise V.VarError("an origin is not on the master calendar")
    prices = exp.dataset_prices[exp.dataset_prices["ticker"] == ticker].set_index("date")
    r_cal = prices["simple_return"].reindex(cal).to_numpy("float64")
    nxt = pos + 1
    r_next = np.where(nxt < len(cal), r_cal[np.minimum(nxt, len(cal) - 1)], np.nan)

    v = BR.forecasts(exp, ticker, origins)
    g = exp.runs["garch"].predictions
    var1d = g[g["ticker"] == ticker].set_index("date")["var_1d"].reindex(origins).to_numpy()
    s2 = {m: sigma2_for(m, v[m].to_numpy(), var1d, ann) for m in PRIMARY_MODELS}
    s2[SCALING_DIAGNOSTIC] = V.daily_variance_from_annual(v["garch"].to_numpy(), ann)

    ok = np.logical_and.reduce([V.valid_variance(s2[m]) for m in MODELS])
    invalid = int((~ok).sum())
    origins, pos, r_next = origins[ok], pos[ok], r_next[ok]
    s2 = {m: a[ok] for m, a in s2.items()}

    paths = {}
    for m in MODELS:
        z = V.residuals(r_next, s2[m])
        paths[m] = V.fhs_quantiles(z, pos + 1, pos, mh)
    n = paths[MODELS[0]].n
    for m in MODELS[1:]:
        if not np.array_equal(paths[m].n, n):
            raise V.VarError("residual counts differ across models")
    hs = V.historical_var(r_cal, pos, win)

    warm = n >= mh
    has_next = np.isfinite(r_next)
    hs_ok = np.isfinite(hs)
    evaluate = warm & has_next & hs_ok
    first_eval = origins[evaluate][0] if evaluate.any() else pd.NaT
    summary = {
        "experiment": cfg.experiment,
        "ticker": ticker,
        "first_origin": origins[0] if len(origins) else pd.NaT,
        "last_origin": origins[-1] if len(origins) else pd.NaT,
        "var_origins": len(origins),
        "first_eval_origin": first_eval,
        "last_eval_origin": origins[evaluate][-1] if evaluate.any() else pd.NaT,
        "residuals_at_first_eval": int(n[evaluate][0]) if evaluate.any() else 0,
        "residuals_at_last_eval": int(n[evaluate][-1]) if evaluate.any() else 0,
        "evaluated": int(evaluate.sum()),
        "excluded_warm_up": int((~warm).sum()),
        "excluded_missing_next_return": int((warm & ~has_next).sum()),
        "excluded_invalid_variance": invalid,
        "excluded_hs_undefined": int((warm & has_next & ~hs_ok).sum()),
    }

    e = evaluate
    target = cal[pos[e] + 1]
    base = {
        "experiment": cfg.experiment,
        "ticker": ticker,
        "origin": origins[e],
        "target": target,
        "target_pos": pos[e] + 1,
        "n_residuals": n[e],
        "R": r_next[e],
    }
    frames = []
    for m in MODELS:
        sig2 = s2[m][e]
        for method in METHODS:
            q = paths[m].q[e] if method == "fhs" else np.full(int(e.sum()), V.NORMAL_Q)
            var = V.var_from_quantile(sig2, q)
            frames.append(_rows(base, m, method, sig2, q, var))
    frames.append(_rows(base, HS, "hs", np.full(int(e.sum()), np.nan), np.nan, hs[e]))
    frame = pd.concat(frames, ignore_index=True)
    return AssetResult(
        cfg.experiment, ticker, frame, summary, pd.Series(n, index=origins, name="n")
    )


def _rows(base: dict, model: str, method: str, sig2, q, var) -> pd.DataFrame:
    f = pd.DataFrame(base)
    f.insert(2, "model", model)
    f.insert(3, "method", method)
    f["sigma2"] = sig2
    f["q"] = q
    f["var"] = var
    f["breach"] = V.breaches(f["R"].to_numpy(), var)
    f["pinball"] = V.pinball_loss(f["R"].to_numpy(), var)
    return f


def verify_variances(exp: BR.Experiment, ticker: str) -> dict:
    """Check the stored EWMA ``V/252`` against the project's recursion; GARCH units."""
    cfg = exp.cfg
    origins = BR.common_spy(exp, ticker)
    f = exp.features[exp.features["ticker"] == ticker].sort_values("date")
    m = cfg.models
    state = pd.Series(
        ewma_state(f["cumret_1"].to_numpy(), m.ewma_lambda, m.ewma_init_rows, m.ewma_burn_in),
        index=pd.DatetimeIndex(f["date"]),
    ).reindex(origins)
    v = BR.forecasts(exp, ticker, origins)
    diff = float(np.max(np.abs(v["ewma"].to_numpy() / cfg.target.annualisation - state)))
    if not diff <= EWMA_TOLERANCE:
        raise V.VarError(f"{ticker}: stored EWMA V/252 differs from the recursion by {diff}")
    g = exp.runs["garch"].predictions
    var1d = g[g["ticker"] == ticker].set_index("date")["var_1d"].reindex(origins)
    ratio = cfg.target.annualisation * var1d.to_numpy() / v["garch"].to_numpy()
    return {
        "experiment": cfg.experiment,
        "ticker": ticker,
        "ewma_max_abs_diff": diff,
        "garch_var_1d_invalid": int((~V.valid_variance(var1d.to_numpy())).sum()),
        "garch_ratio_mean": float(np.nanmean(ratio)),
        "garch_ratio_q05": float(np.nanquantile(ratio, 0.05)),
        "garch_ratio_median": float(np.nanmedian(ratio)),
        "garch_ratio_q95": float(np.nanquantile(ratio, 0.95)),
        "garch_ratio_max": float(np.nanmax(ratio)),
    }


# --------------------------------------------------------------------------- views


def make_views(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A, B, and B's continuous series sliced to A's evaluation sessions."""
    a, b = frames["A"], frames["B"]
    key = ["ticker", "target"]
    a_dates = a[key].drop_duplicates()
    b_dates = b[key].drop_duplicates()
    both = a_dates.merge(b_dates, on=key, how="inner")
    sliced = b.merge(both, on=key, how="inner")
    excl = (
        a_dates.merge(b_dates, on=key, how="left", indicator=True)
        .query("_merge == 'left_only'")
        .groupby("ticker")
        .size()
        .rename("A_sessions_not_in_B")
        .reset_index()
    )
    out = pd.concat(
        [a.assign(view="A"), sliced.assign(view="B_on_A"), b.assign(view="B")], ignore_index=True
    )
    return out, excl


def coverage_table(forecasts: pd.DataFrame, extra_keys: tuple[str, ...] = ()) -> pd.DataFrame:
    keys = ["view", *extra_keys, "ticker", "model", "method"]
    rows = []
    for k, grp in forecasts.groupby(keys, sort=False):
        grp = grp.sort_values("target_pos")
        cov = V.coverage(grp["R"].to_numpy(), grp["var"].to_numpy(), grp["target_pos"].to_numpy())
        cov["q_nonnegative"] = int((grp["q"] >= 0).sum())
        rows.append({**dict(zip(keys, k, strict=True)), **cov})
    return pd.DataFrame(rows)


def cut_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    f = forecasts
    labels = []
    t = f["target"]
    crisis = np.zeros(len(f), bool)
    for name, (lo, hi) in CRISIS_WINDOWS.items():
        inside = (t >= lo) & (t <= hi)
        crisis |= inside.to_numpy()
        labels.append(f[inside.to_numpy()].assign(cut=name))
    labels.append(f[~crisis].assign(cut="excluding crisis windows"))
    labels.append(f.assign(cut="year " + t.dt.year.astype(str)))
    cuts = pd.concat(labels, ignore_index=True)
    out = coverage_table(cuts, ("cut",))
    keep = [
        "view", "cut", "ticker", "model", "method", "T", "expected", "breaches", "rate",
        "lr_pof", "p_pof", "status_pof", "lr_ind", "p_ind", "status_ind", "n11",
        "longest_run", "pinball", "var_mean",
    ]  # fmt: skip
    return out[keep]


# --------------------------------------------------------------------------- diagnostics


def spike_table(forecasts: pd.DataFrame, exps: dict[str, BR.Experiment]) -> pd.DataFrame:
    """``xgb_full`` against ``garch`` on spike, post-spike and other origins (FHS)."""
    rows = []
    for (view, ticker), grp in forecasts.groupby(["view", "ticker"], sort=False):
        exp = exps["A" if view == "A" else "B"]
        feats = exp.features[exp.features["ticker"] == ticker].set_index("date")["rv_22"]
        x = grp[(grp["model"] == "xgb_full") & (grp["method"] == "fhs")].set_index("origin")
        rv22 = feats.reindex(x.index).to_numpy()
        spike = np.sqrt(V.ANNUAL * x["sigma2"].to_numpy()) >= SPIKE_RATIO * rv22
        post = np.zeros(len(spike), bool)
        pos = x["target_pos"].to_numpy()
        for i in np.flatnonzero(spike):
            later = (pos > pos[i]) & (pos <= pos[i] + POST_SPIKE)
            post |= later
        post &= ~spike
        group = np.where(spike, "spike", np.where(post, "post_spike", "other"))
        labels = pd.Series(group, index=x.index)
        for model in ("xgb_full", "garch", "har", "ewma", "rw"):
            m = grp[(grp["model"] == model) & (grp["method"] == "fhs")].set_index("origin")
            for g_name in ("spike", "post_spike", "other"):
                sel = m[labels.reindex(m.index).to_numpy() == g_name]
                t = len(sel)
                rows.append(
                    {
                        "view": view,
                        "ticker": ticker,
                        "group": g_name,
                        "model": model,
                        "origins": t,
                        "breaches": int(sel["breach"].sum()),
                        "rate": float(sel["breach"].mean()) if t else np.nan,
                        "var_mean": float(sel["var"].mean()) if t else np.nan,
                        "abs_q_mean": float(sel["q"].abs().mean()) if t else np.nan,
                        "sigma_mean": float(np.sqrt(sel["sigma2"]).mean()) if t else np.nan,
                        "pinball": float(sel["pinball"].mean()) if t else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def qlike_on(exp: BR.Experiment, ticker: str, origins: pd.DatetimeIndex) -> dict[str, float]:
    common = exp.common[exp.common["ticker"] == ticker].set_index("date")["rvar"]
    rvar = common.reindex(origins).to_numpy("float64")
    v = BR.forecasts(exp, ticker, origins)
    out = {}
    for m in PRIMARY_MODELS:
        x = rvar / v[m].to_numpy()
        out[m] = float(np.mean(x - np.log(x) - 1.0))
    return out


def ranking_table(
    coverage: pd.DataFrame,
    forecasts: pd.DataFrame,
    exps: dict[str, BR.Experiment],
    backtest_stats: pd.DataFrame | None,
    ticker: str = "SPY",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-model metrics on SPY and Spearman correlations of their rankings (descriptive)."""
    rows = []
    for view in VIEW_ORDER:
        exp = exps["A" if view == "A" else "B"]
        sel = forecasts[
            (forecasts["view"] == view)
            & (forecasts["ticker"] == ticker)
            & (forecasts["model"] == "rw")
            & (forecasts["method"] == "fhs")
        ]
        if sel.empty:
            continue
        ql = qlike_on(exp, ticker, pd.DatetimeIndex(sel["origin"]))
        for m in PRIMARY_MODELS:
            c = coverage[
                (coverage["view"] == view)
                & (coverage["ticker"] == ticker)
                & (coverage["model"] == m)
                & (coverage["method"] == "fhs")
            ].iloc[0]
            row = {
                "view": view,
                "model": m,
                "qlike": ql[m],
                "breach_rate_error": abs(c["rate"] - V.ALPHA),
                "lr_cc": c["lr_cc"],
                "pinball": c["pinball"],
            }
            if backtest_stats is not None:
                s = backtest_stats.set_index(["view", "series"])
                if (view, m) in s.index:
                    row["m6_tracking_rmse"] = float(s.loc[(view, m), "rolling_vol_rmse"])
                    row["m6_sharpe"] = float(s.loc[(view, m), "sharpe"])
            rows.append(row)
    table = pd.DataFrame(rows)
    # Lower is better for every metric except Sharpe.
    better_low = ["qlike", "breach_rate_error", "lr_cc", "pinball", "m6_tracking_rmse"]
    corr = []
    for view, grp in table.groupby("view", sort=False):
        ranks = {c: grp[c].rank() for c in better_low if c in grp}
        if "m6_sharpe" in grp:
            ranks["m6_sharpe"] = (-grp["m6_sharpe"]).rank()
        names = list(ranks)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                rho = stats.spearmanr(ranks[a], ranks[b]).statistic
                corr.append({"view": view, "metric_a": a, "metric_b": b, "spearman": float(rho)})
    return table, pd.DataFrame(corr)
