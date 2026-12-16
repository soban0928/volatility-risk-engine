"""Report sections for GARCH fits and for crisis windows (milestone 4)."""

from __future__ import annotations

import json

import pandas as pd

from volengine.data.quality import md_table
from volengine.validation import metrics

GARCH_MODELS = ("garch", "garch_rolling")
# Specification E4 exclusion windows, used here as stress-period cuts.
CRISES = {
    "2008-09 to 2009-03": (pd.Timestamp("2008-09-01"), pd.Timestamp("2009-03-31")),
    "2020-02-20 to 2020-04-30": (pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30")),
}


def _fmt(frame: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}g}")
    return out


def fit_table(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per fit with parameters and outcome parsed from the fit records."""
    rows = []
    for _, f in fits.iterrows():
        info = json.loads(f["coefficients"])
        status = str(f["status"])
        rows.append(
            {
                "refit_date": f["refit_date"],
                "ticker": f["unit"],
                "status": status,
                "outcome": "ok"
                if status == "ok"
                else ("reused" if "reusing parameters" in status else "no parameters"),
                "reason": info.get("reason", ""),
                "est_rows": f["n_rows"],
                "omega": info.get("omega"),
                "alpha": info.get("alpha"),
                "beta": info.get("beta"),
                "persistence": info.get("persistence"),
                "iterations": info.get("iterations"),
            }
        )
    return pd.DataFrame(rows)


def garch_section(ev) -> list[str]:
    runs = [r for r in ev.runs if r.model in GARCH_MODELS]
    if not runs:
        return []
    lines = ["### GARCH(1,1) fits", ""]
    for run in runs:
        t = fit_table(run.fits)
        ok = t[t["outcome"] == "ok"]
        p = run.predictions
        q = (
            ok[["omega", "alpha", "beta", "persistence"]]
            .astype(float)
            .quantile([0.0, 0.05, 0.5, 0.95, 1.0])
        )
        q.index = ["min", "5%", "median", "95%", "max"]
        per_asset = (
            t.groupby("ticker")
            .agg(
                fits=("status", "size"),
                failed=("outcome", lambda s: int((s != "ok").sum())),
                reused=("outcome", lambda s: int((s == "reused").sum())),
                no_params=("outcome", lambda s: int((s == "no parameters").sum())),
                median_alpha=("alpha", "median"),
                median_beta=("beta", "median"),
                median_persistence=("persistence", "median"),
                max_persistence=("persistence", "max"),
            )
            .reset_index()
        )
        reused_forecasts = p.groupby("ticker")["params_reused"].sum().astype(int)
        per_asset["forecasts_reusing"] = (
            per_asset["ticker"].map(reused_forecasts).fillna(0).astype(int)
        )
        reasons = t[t["outcome"] != "ok"]["reason"].value_counts()
        lines += [
            f"#### `{run.model}` ({'expanding' if run.model == 'garch' else 'rolling 1,260'})",
            "",
            f"- Fits: {len(t):,}; successful {len(ok):,}; failed {len(t) - len(ok):,} "
            f"(reused earlier parameters {int((t['outcome'] == 'reused').sum())}, "
            f"no valid parameters {int((t['outcome'] == 'no parameters').sum())}).",
            f"- Forecasts: {len(p):,}; made with reused parameters "
            f"{int(p['params_reused'].sum()):,}; largest parameter age "
            f"{int(p['param_age'].max()) if len(p) else 0} sessions.",
            "- Failure reasons: "
            + (", ".join(f"{k} ({v})" for k, v in reasons.items()) if len(reasons) else "none")
            + ".",
            f"- Estimation sample: {int(t['est_rows'].min()):,} to {int(t['est_rows'].max()):,} "
            "returns. Units: omega in percent² per session.",
            "",
            "Parameter distribution over successful fits (all assets and refits):",
            "",
            md_table(_fmt(q.reset_index(names="quantile"))),
            "",
            md_table(_fmt(per_asset)),
            "",
        ]
    return lines


def crisis_section(ev) -> list[str]:
    lines = []
    for label, (lo, hi) in CRISES.items():
        sub = ev.losses[(ev.losses["date"] >= lo) & (ev.losses["date"] <= hi)]
        if sub.empty:
            continue
        table = metrics.metric_table(sub)
        agg = table[table["ticker"].isin(["SPY", "all"])][
            ["ticker", "model", "n", *metrics.METRICS, "qlike_rank"]
        ]
        lines += [
            f"### Stress window {label} (common origins inside it)",
            "",
            md_table(_fmt(agg)),
            "",
        ]
    return lines
