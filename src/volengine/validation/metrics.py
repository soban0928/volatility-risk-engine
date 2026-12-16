"""Forecast losses on a common origin set (specification 6).

Point losses for a forecast ``V`` (annualised five-session variance) of a
realised ``RVar`` (same units), ``RV = sqrt(RVar)``:

    squared volatility error   (RV - sqrt(V))^2        -> RMSE = sqrt(mean)
    absolute volatility error  |RV - sqrt(V)|          -> MAE  = mean
    squared variance error     (RVar - V)^2            -> MSE  = mean
    QLIKE                      RVar/V - ln(RVar/V) - 1 -> QLIKE = mean

QLIKE takes the realised variance in the numerator and the forecast in the
denominator. It is zero only when ``V = RVar`` and penalises under-forecasts
more than over-forecasts. Outcomes are joined to predictions only here.

Aggregate convention: each metric is computed per asset on that asset's
common origins, then averaged with equal weight across assets.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from volengine.validation import tests_stat
from volengine.validation.walkforward import ModelRun

METRICS = ("rmse_vol", "mae_vol", "mse_var", "qlike")
LOSSES = ("qlike", "se_var")  # losses used for Diebold-Mariano (E1)


def point_losses(rvar: np.ndarray, v: np.ndarray) -> pd.DataFrame:
    rvar = np.asarray(rvar, dtype="float64")
    v = np.asarray(v, dtype="float64")
    if (v <= 0).any() or (rvar <= 0).any():
        raise ValueError("losses need strictly positive forecasts and realised variances")
    ratio = rvar / v
    vol_err = np.sqrt(rvar) - np.sqrt(v)
    return pd.DataFrame(
        {
            "se_vol": vol_err**2,
            "ae_vol": np.abs(vol_err),
            "se_var": (rvar - v) ** 2,
            "qlike": ratio - np.log(ratio) - 1.0,
        }
    )


def summarise(losses: pd.DataFrame) -> dict[str, float]:
    return {
        "rmse_vol": float(np.sqrt(losses["se_vol"].mean())),
        "mae_vol": float(losses["ae_vol"].mean()),
        "mse_var": float(losses["se_var"].mean()),
        "qlike": float(losses["qlike"].mean()),
    }


def evaluable(targets: pd.DataFrame) -> pd.DataFrame:
    """Evaluation eligibility: the target was subsequently observed (status ``ok``)."""
    ok = targets[targets["status"] == "ok"]
    return ok[["ticker", "date", "rvar"]].reset_index(drop=True)


def coverage_table(runs: list[ModelRun], targets: pd.DataFrame) -> pd.DataFrame:
    """Per model and asset: forecasts, dates, evaluable count, and why rows lack a forecast."""
    ok = evaluable(targets).set_index(["ticker", "date"]).index
    rows = []
    tickers = list(pd.unique(targets["ticker"]))
    for run in runs:
        reasons = run.no_forecast.groupby(["ticker", "reason"]).size()
        for ticker in tickers:
            group = run.predictions[run.predictions["ticker"] == ticker]
            keys = pd.MultiIndex.from_frame(group[["ticker", "date"]])
            rows.append(
                {
                    "model": run.model,
                    "ticker": ticker,
                    "forecasts": len(group),
                    "first": group["date"].min(),
                    "last": group["date"].max(),
                    "evaluable": int(keys.isin(ok).sum()),
                    "floored": int(group["floored"].sum()),
                    **{
                        f"none_{r}": int(reasons.get((ticker, r), 0))
                        for r in (
                            "before_first_refit",
                            "asset_not_eligible",
                            "fit_failed",
                            "inputs_missing",
                        )
                    },
                }
            )
    return pd.DataFrame(rows)


def common_origins(
    runs: list[ModelRun], targets: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The identical ticker-date set on which every model in ``runs`` is scored (V6).

    The universe is every feature-table row from the first refit date on.
    A row is kept if every model forecast it and its target is ``ok``.
    Returns ``(common, exclusions)``; exclusions count dropped rows by cause:
    the target status if it is not ``ok``, otherwise the models without a
    forecast and their reasons. Stored predictions are never discarded; the
    set is recomputed whenever the list of models changes.
    """
    first = min(run.predictions["date"].min() for run in runs if len(run.predictions))
    universe = targets[targets["date"] >= first][["ticker", "date", "status", "rvar"]].reset_index(
        drop=True
    )
    key = pd.MultiIndex.from_frame(universe[["ticker", "date"]])
    missing = []
    for run in runs:
        has = key.isin(pd.MultiIndex.from_frame(run.predictions[["ticker", "date"]]))
        why = (
            run.no_forecast.set_index(["ticker", "date"])["reason"]
            .reindex(key)
            .fillna("")
            .to_numpy()
        )
        missing.append(np.where(has, "", run.model + ":" + why.astype(str)))
    gaps = np.array(["; ".join(m for m in row if m) for row in zip(*missing, strict=True)])
    target_ok = universe["status"].to_numpy() == "ok"
    cause = np.where(~target_ok, "target " + universe["status"].astype(str).to_numpy(), gaps)
    keep = cause == ""
    common = universe.loc[keep, ["ticker", "date", "rvar"]].reset_index(drop=True)
    exclusions = (
        pd.Series(cause[~keep], name="cause")
        .value_counts()
        .rename_axis("cause")
        .reset_index(name="rows")
    )
    return common, exclusions


def loss_panel(runs: list[ModelRun], common: pd.DataFrame) -> pd.DataFrame:
    """Long table of point losses: one row per model and common origin."""
    parts = []
    for run in runs:
        joined = common.merge(
            run.predictions[["ticker", "date", "V"]], on=["ticker", "date"], how="left"
        )
        if joined["V"].isna().any():
            raise AssertionError(f"{run.model} lacks a forecast on the common set")
        if len(joined) != len(common):
            raise AssertionError(f"{run.model} has duplicate forecasts on the common set")
        losses = point_losses(joined["rvar"].to_numpy(), joined["V"].to_numpy())
        parts.append(
            pd.concat([joined[["ticker", "date"]], losses], axis=1).assign(model=run.model)
        )
    return pd.concat(parts, ignore_index=True)


def metric_table(losses: pd.DataFrame) -> pd.DataFrame:
    """Per model and asset, an equal-weight ``all`` row per model, and QLIKE rank per asset."""
    rows = [
        {"model": model, "ticker": ticker, "n": len(group), **summarise(group)}
        for (model, ticker), group in losses.groupby(["model", "ticker"], sort=False)
    ]
    table = pd.DataFrame(rows)
    overall = (
        table.groupby("model", sort=False)[list(METRICS)].mean().reset_index().assign(ticker="all")
    )
    overall["n"] = table.groupby("model", sort=False)["n"].sum().to_numpy()
    table = pd.concat([table, overall[table.columns]], ignore_index=True)
    table["qlike_rank"] = table.groupby("ticker")["qlike"].rank(method="min").astype(int)
    return table


DM_METHODS = {"ewc": tests_stat.diebold_mariano, "bartlett_hln": tests_stat.diebold_mariano_legacy}


# Frozen DM families (specification E3). Pair (a, b): d = L(a) - L(b), so a positive
# mean favours b, the model named first in E3 ("b against a").
E3_FAMILIES: dict[str, list[tuple[str, str]]] = {
    "primary": [
        ("rw", "xgb_full"),
        ("ewma", "xgb_full"),
        ("har", "xgb_full"),
        ("garch", "xgb_full"),
    ],
    "ablation": [("xgb_close", "xgb_ohlc"), ("xgb_ohlc", "xgb_full"), ("xgb_close", "xgb_full")],
    "pooling": [
        ("har", "har_pooled"),
        ("xgb_close_asset", "xgb_close"),
        ("xgb_full_asset", "xgb_full"),
        ("har", "xgb_close_asset"),
        ("har_pooled", "xgb_close"),
        ("garch", "xgb_close_asset"),
    ],
}
# Robustness variants against their reference model (separate evaluations only).
ROBUSTNESS_PAIRS: list[tuple[str, str]] = [
    ("xgb_full", "xgb_full_enc"),
    ("xgb_full", "xgb_full_vixlag"),
    ("xgb_full", "xgb_full_rolling"),
    ("xgb_full", "xgb_full_log_rv"),
    ("har", "har_rolling"),
    ("har", "har_log"),
    ("garch", "garch_rolling"),
    ("garch", "garch_tol"),
]
ALL_PAIRS = "all_pairs"


def dm_families(models: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Families for an evaluation of ``models``.

    With every E3 model present: the E3 families, a ``robustness`` family of any
    robustness variant against its reference, and all pairs (reported separately,
    never used for the E3 conclusions). Otherwise (development evaluations before
    XGBoost): all pairs, as before.
    """
    present = set(models)
    all_pairs = {ALL_PAIRS: list(combinations(models, 2))}
    if not all(a in present and b in present for f in E3_FAMILIES.values() for a, b in f):
        return all_pairs
    families = {name: list(pairs) for name, pairs in E3_FAMILIES.items()}
    robust = [(a, b) for a, b in ROBUSTNESS_PAIRS if a in present and b in present]
    if robust:
        families["robustness"] = robust
    return {**families, **all_pairs}


def dm_table(
    losses: pd.DataFrame,
    models: list[str],
    families: dict[str, list[tuple[str, str]]] | None = None,
) -> pd.DataFrame:
    """Diebold-Mariano per family, pair, scope (asset or pooled), loss and method.

    ``d_t = L(model_a)_t - L(model_b)_t``; positive mean favours ``model_b``.
    Per asset, ``d`` is that asset's chronological series. Pooled: ``d`` is
    the equal-weight cross-sectional mean of the asset differentials on each
    date (assets present in the common set on that date), and the test runs
    on that date series. Holm adjustment is within one (method, family,
    scope, loss). ``method = "ewc"`` is the primary inference;
    ``"bartlett_hln"`` is the original test, reported as a sensitivity
    comparison on the same differentials, Holm-adjusted separately.
    """
    families = families or {ALL_PAIRS: list(combinations(models, 2))}
    rows = []
    for loss in LOSSES:
        wide = losses.pivot_table(index=["ticker", "date"], columns="model", values=loss)
        scopes = [(t, wide.xs(t, level="ticker")) for t in wide.index.get_level_values(0).unique()]
        for family, pairs in families.items():
            for scope, frame in [*scopes, ("pooled", None)]:
                series = []
                for a, b in pairs:
                    if frame is None:
                        d = (wide[a] - wide[b]).groupby(level="date").mean().sort_index()
                        pair = (d.to_numpy(), np.zeros(len(d)))
                    else:
                        ordered = frame.sort_index()
                        pair = (ordered[a].to_numpy(), ordered[b].to_numpy())
                    series.append((a, b, pair))
                for test in DM_METHODS.values():
                    rows_f = [
                        {
                            "family": family,
                            "loss": loss,
                            "scope": scope,
                            "model_a": a,
                            "model_b": b,
                            **test(*pair).__dict__,
                        }
                        for a, b, pair in series
                    ]
                    adjusted = tests_stat.holm([r["p_value"] for r in rows_f])
                    for r, adj in zip(rows_f, adjusted, strict=True):
                        r["p_holm"] = adj
                    rows.extend(rows_f)
    return pd.DataFrame(rows)


def mz_table(losses_input: pd.DataFrame) -> pd.DataFrame:
    """Mincer-Zarnowitz per model, asset and method, on the asset's chronological common origins.

    Both covariance methods are reported; all MZ p-values are exploratory
    (``docs/robustness/MZ_CALIBRATION.md``).
    """
    rows = []
    for (model, ticker), group in losses_input.groupby(["model", "ticker"], sort=False):
        g = group.sort_values("date")
        for method in ("bartlett", "ewc_f"):
            res = tests_stat.mincer_zarnowitz(g["rvar"].to_numpy(), g["V"].to_numpy(), method)
            rows.append({"model": model, "ticker": ticker, **res.__dict__})
    return pd.DataFrame(rows)


def forecasts_on(runs: list[ModelRun], common: pd.DataFrame) -> pd.DataFrame:
    """Forecast and realised values on the common set, long by model (for MZ)."""
    parts = [
        common.merge(run.predictions[["ticker", "date", "V"]], on=["ticker", "date"]).assign(
            model=run.model
        )
        for run in runs
    ]
    return pd.concat(parts, ignore_index=True)
