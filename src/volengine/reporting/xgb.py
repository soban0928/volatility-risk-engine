"""Report sections for XGBoost fits and the E4 reporting cuts (milestone 5)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from volengine.data.quality import md_table
from volengine.reporting.garch import CRISES
from volengine.validation import metrics


def _fmt(frame: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}")
    return out


def fit_table(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per fitted unit and refit, parsed from the fit records."""
    rows = []
    for _, f in fits.iterrows():
        info = json.loads(f["coefficients"])
        sel = info.get("selected") or {}
        rows.append(
            {
                "model": f["model"],
                "refit_date": f["refit_date"],
                "unit": f["unit"],
                "status": f["status"],
                "final_rows": f["n_rows"],
                "reselected": info.get("reselected"),
                "grid_points": len(info.get("candidates", [])),
                "max_depth": sel.get("max_depth"),
                "min_child_weight": sel.get("min_child_weight"),
                "learning_rate": sel.get("learning_rate"),
                "n_rounds": info.get("n_rounds"),
                "smear": info.get("smear"),
                "tail_qlike": info.get("tail_qlike"),
                "at_cap": any(c.get("at_cap") for c in info.get("candidates", [])),
                "importance": info.get("importance", {}),
            }
        )
    return pd.DataFrame(rows)


def importance_table(t: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Mean normalised total-gain share per feature over fits; the ``top`` features."""
    ok = t[t["status"] == "ok"]
    shares = pd.DataFrame(list(ok["importance"])).fillna(0.0)
    mean = shares.mean().sort_values(ascending=False)
    return pd.DataFrame({"feature": mean.index[:top], "mean_gain_share": mean.to_numpy()[:top]})


def xgb_section(ev) -> list[str]:
    runs = [r for r in ev.runs if r.model.startswith("xgb_")]
    if not runs:
        return []
    lines = [
        "### XGBoost fits and tuning",
        "",
        "Target form `log_ratio` (5.4 decision; `docs/XGBOOST.md` section 12). Per fit: grid "
        "reselection (12 points) every 12th refit and at a unit's first refit, otherwise the "
        "kept point is re-early-stopped. `n_rounds` is the early-stopped count used by the "
        "final model; `smear` is Duan's factor from the inner model on the validation tail.",
        "",
    ]
    summary, selections, importances = [], [], []
    for run in runs:
        t = fit_table(run.fits)
        ok = t[t["status"] == "ok"]
        resel = ok[ok["reselected"].astype(bool)]
        summary.append(
            {
                "model": run.model,
                "role": run.role,
                "fits": len(t),
                "failed": int((t["status"] != "ok").sum()),
                "reselections": len(resel),
                "inner_fits": int(ok["grid_points"].sum()),
                "rounds_median": float(ok["n_rounds"].median()),
                "rounds_max": int(ok["n_rounds"].max()),
                "cap_hits": int(ok["at_cap"].sum()),
                "smear_min": float(ok["smear"].min()),
                "smear_median": float(ok["smear"].median()),
                "smear_max": float(ok["smear"].max()),
                "seconds": run.seconds,
            }
        )
        counts = (
            resel.groupby(["max_depth", "min_child_weight", "learning_rate"])
            .size()
            .rename(run.model)
        )
        selections.append(counts)
        imp = importance_table(t).assign(model=run.model)
        importances.append(imp)
    sel = pd.concat(selections, axis=1).fillna(0).astype(int).reset_index()
    imp = pd.concat(importances, ignore_index=True)
    imp_wide = imp.assign(rank=imp.groupby("model").cumcount() + 1).pivot(
        index="rank", columns="model", values="feature"
    )
    lines += [
        md_table(_fmt(pd.DataFrame(summary))),
        "",
        "Selected grid points at reselection refits (count of fitted units):",
        "",
        md_table(sel),
        "",
        "Feature importance: the features with the largest mean share of total gain in the "
        "final models, averaged over refits (and assets for per-asset models). This is "
        "**predictive** importance in the training sample, not a causal effect; correlated "
        "features (the realised, Parkinson and Garman-Klass volatilities) share credit "
        "arbitrarily. Full shares per fit are in the fit records.",
        "",
        md_table(imp_wide.reset_index()),
        "",
    ]
    decomposition = _decomposition(ev)
    if decomposition is not None:
        lines += [
            "Pooling decomposition (specification 4.2), aggregate QLIKE on the common origins. "
            "Across a row: pooling effect; down a column: algorithm effect (which also includes "
            "feature richness: XGBoost uses 11 close-derived features, HAR 3):",
            "",
            md_table(_fmt(decomposition)),
            "",
        ]
    return lines


def _decomposition(ev) -> pd.DataFrame | None:
    need = {"har", "har_pooled", "xgb_close_asset", "xgb_close"}
    if not need <= set(ev.models):
        return None
    q = ev.metrics[ev.metrics["ticker"] == "all"].set_index("model")["qlike"]
    return pd.DataFrame(
        {
            "": ["Linear (HAR)", "XGBoost"],
            "per asset": [q["har"], q["xgb_close_asset"]],
            "pooled": [q["har_pooled"], q["xgb_close"]],
        }
    )


def cuts_section(ev) -> list[str]:
    """E4 reporting cuts: calendar year, excluding stress windows, every fifth origin."""
    losses = ev.losses
    stress = np.zeros(len(losses), dtype=bool)
    for lo, hi in CRISES.values():
        stress |= ((losses["date"] >= lo) & (losses["date"] <= hi)).to_numpy()

    def aggregate(sub: pd.DataFrame) -> pd.Series:
        t = metrics.metric_table(sub)
        return t[t["ticker"] == "all"].set_index("model")["qlike"].reindex(list(ev.models))

    by_year = pd.DataFrame({y: aggregate(g) for y, g in losses.groupby(losses["date"].dt.year)}).T
    by_year.index = by_year.index.astype(str)
    by_year.index.name = "year"
    dates = np.sort(losses["date"].unique())
    fifth = set(dates[::5])
    cuts = pd.DataFrame(
        {
            "all origins": aggregate(losses),
            "stress windows only": aggregate(losses[stress]) if stress.any() else np.nan,
            "excluding stress windows": aggregate(losses[~stress]),
            "every fifth origin": aggregate(losses[losses["date"].isin(fifth)]),
        }
    )
    return [
        "### Reporting cuts (E4): aggregate QLIKE",
        "",
        "Stress windows: 2008-09-01 to 2009-03-31 and 2020-02-20 to 2020-04-30. "
        "'Every fifth origin' is the non-overlapping subsample (targets do not overlap).",
        "",
        md_table(_fmt(cuts.reset_index(names="model"))),
        "",
        "By calendar year:",
        "",
        md_table(_fmt(by_year.reset_index())),
        "",
    ]
