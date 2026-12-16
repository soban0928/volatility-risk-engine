"""Feature quality report for one experiment's feature set.

Every number is computed from the stored features, targets and the clean
input data. Nothing about predictive performance is computed here: no model
is fitted and no feature is related to a target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volengine.config import Config
from volengine.data.quality import md_table
from volengine.data.store import Dataset
from volengine.features.build import ALL_FEATURES, FEATURE_NAMES, MODEL_TIERS, TIERS, FeatureSet
from volengine.features.target import STATUSES

MAX_EXAMPLES = 40
_SPEC = {f.name: f for f in ALL_FEATURES}
_VOLUME = {"log_volume_rel_22"}
_VIX = {
    "vix",
    "vix_rv22_ratio",
    "vix_change_5",
    "vix_lag1",
    "vix_rv22_ratio_lag1",
    "vix_change_5_lag1",
}
_MARKET = {"spy_rv_22"}  # depends on SPY only
_CROSS = {"xs_mean_rv_22", "xs_dispersion_5", "xs_mean_corr_66"}  # the fixed nine only


def definitions_table() -> pd.DataFrame:
    rows = []
    for f in ALL_FEATURES:
        rows.append(
            {
                "feature": f"`{f.name}`",
                "group": f.group,
                "definition": f.definition,
                "window": f.window,
                "first_valid_offset": "" if f.first_valid_offset is None else f.first_valid_offset,
                **{tier: f.name in cols for tier, cols in TIERS.items()},
            }
        )
    return pd.DataFrame(rows)


def first_valid_table(features: pd.DataFrame) -> pd.DataFrame:
    """First date each feature is defined, per ticker (rows = features)."""
    out = {}
    for ticker, group in features.groupby("ticker", sort=False):
        dates = group["date"]
        out[ticker] = {name: dates[group[name].notna()].min() for name in FEATURE_NAMES}
    table = pd.DataFrame(out).reindex(FEATURE_NAMES)
    return table.rename_axis("feature").reset_index()


def _reason(
    name: str, row_present: bool, window_missing: bool, volume_zero: bool, vix_missing: bool
) -> str:
    if name in _MARKET:
        return "missing SPY data within the window"
    if name in _CROSS:
        return "missing data for one of the nine cross-section ETFs within the window"
    if name in _VIX and vix_missing:
        return "VIX missing within the window"
    if not row_present:
        return "no valid price on session t"
    if name in _VOLUME and volume_zero:
        return "zero volume on session t"
    if window_missing:
        return "missing price within the feature window"
    return "undefined value (zero denominator or constant series)"


def missing_tables(features: pd.DataFrame, dataset: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Missing-value counts per feature, and explained examples after warm-up.

    Warm-up NaNs are those before the feature's first valid date for the
    ticker (insufficient history since the experiment start or inception).
    Any NaN after that point is explained individually.
    """
    prices = dataset.prices.set_index(["ticker", "date"]).sort_index()
    vix = dataset.vix.set_index("date")["vix_close"]
    calendar = dataset.calendar
    counts, examples = [], []
    for name in FEATURE_NAMES:
        window = max(_SPEC[name].window, 1)
        total = warmup = after = 0
        for ticker, group in features.groupby("ticker", sort=False):
            isnan = group[name].isna().to_numpy()
            valid_dates = group["date"][~isnan]
            first = valid_dates.min() if len(valid_dates) else None
            dates = group["date"].to_numpy()
            before = np.ones(len(group), bool) if first is None else dates < np.datetime64(first)
            total += int(isnan.sum())
            warmup += int((isnan & before).sum())
            late = isnan & ~before
            after += int(late.sum())
            if not late.any():
                continue
            asset = prices.loc[ticker]
            for day in group["date"][late]:
                pos = calendar.get_loc(day)
                span = calendar[max(0, pos - window) : pos + 1]
                in_window = asset.reindex(span)
                examples.append(
                    {
                        "feature": name,
                        "ticker": ticker,
                        "date": day,
                        "reason": _reason(
                            name,
                            bool(asset.loc[day, "present"]) if day in asset.index else False,
                            bool((~in_window["present"].fillna(False).astype(bool)).any()),
                            bool(asset.loc[day, "volume"] == 0) if day in asset.index else False,
                            bool(vix.reindex(span).isna().any()),
                        ),
                    }
                )
        counts.append(
            {
                "feature": name,
                "rows": len(features),
                "missing": total,
                "warm_up": warmup,
                "after_warm_up": after,
            }
        )
    return pd.DataFrame(counts), pd.DataFrame(
        examples, columns=["feature", "ticker", "date", "reason"]
    )


def distribution_table(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in FEATURE_NAMES:
        values = features[name]
        valid = values.dropna()
        lo, hi = valid.idxmin(), valid.idxmax()
        rows.append(
            {
                "feature": name,
                "count": len(valid),
                "mean": valid.mean(),
                "std": valid.std(),
                "min": valid.min(),
                "p01": valid.quantile(0.01),
                "median": valid.median(),
                "p99": valid.quantile(0.99),
                "max": valid.max(),
                "min_at": f"{features.at[lo, 'ticker']} {features.at[lo, 'date'].date()}",
                "max_at": f"{features.at[hi, 'ticker']} {features.at[hi, 'date'].date()}",
            }
        )
    return pd.DataFrame(rows)


def target_tables(
    targets: pd.DataFrame, calendar: pd.DatetimeIndex, horizon: int
) -> dict[str, pd.DataFrame]:
    status = (
        targets.groupby(["ticker", "status"], sort=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=list(STATUSES), fill_value=0)
        .reset_index()
    )
    ok = targets[targets["status"] == "ok"]
    maturity = (
        ok.groupby("ticker", sort=False)
        .agg(
            first_origin=("date", "min"),
            last_origin=("date", "max"),
            last_maturity=("target_end_date", "max"),
        )
        .reset_index()
    )
    end_pos = calendar.get_indexer(ok["target_end_date"])
    start_pos = calendar.get_indexer(ok["date"])
    offsets = pd.Series(end_pos - start_pos).value_counts().rename_axis("sessions").reset_index()
    if not (end_pos - start_pos == horizon).all():
        raise AssertionError("a target maturity is not exactly horizon sessions after its origin")
    rv = ok["rv"]
    dist = pd.DataFrame(
        [
            {
                "count": len(rv),
                "min": rv.min(),
                "p01": rv.quantile(0.01),
                "median": rv.median(),
                "p99": rv.quantile(0.99),
                "max": rv.max(),
                "max_at": f"{ok.at[rv.idxmax(), 'ticker']} {ok.at[rv.idxmax(), 'date'].date()}",
            }
        ]
    )
    return {"status": status, "maturity": maturity, "offsets": offsets, "distribution": dist}


def usable_rows_table(feature_set: FeatureSet) -> pd.DataFrame:
    """Rows with a complete tier and an available target, per ticker."""
    f, t = feature_set.features, feature_set.targets
    ok = t["status"].to_numpy() == "ok"
    rows = []
    for ticker in f["ticker"].unique():
        mine = f["ticker"].to_numpy() == ticker
        rows.append(
            {
                "ticker": ticker,
                "rows": int(mine.sum()),
                "target_ok": int((mine & ok).sum()),
                **{tier: int((mine & ok & f[f"valid_{tier}"].to_numpy()).sum()) for tier in TIERS},
            }
        )
    frame = pd.DataFrame(rows)
    total = frame.drop(columns="ticker").sum()
    return pd.concat(
        [frame, pd.DataFrame([{"ticker": "all", **total.to_dict()}])], ignore_index=True
    )


def build_feature_report(cfg: Config, dataset: Dataset, feature_set: FeatureSet) -> str:
    features, targets = feature_set.features, feature_set.targets
    values = features[FEATURE_NAMES].to_numpy()
    n_inf = int(np.isinf(values).sum())
    counts, examples = missing_tables(features, dataset)
    tt = target_tables(targets, dataset.calendar, cfg.target.horizon)
    mode = (
        "holdout included"
        if dataset.includes_holdout
        else "development only (no holdout rows loaded)"
    )

    out = [
        f"# Feature quality report: experiment {cfg.experiment}",
        "",
        "Generated automatically. No model has been fitted and no feature has been related to "
        "the target: this report describes inputs only.",
        "",
        "## 1. Provenance",
        "",
        f"- Snapshot: `{dataset.snapshot_id}`",
        f"- Config hash: `{cfg.config_hash()}`",
        f"- Mode: {mode}",
        f"- Experiment start: {dataset.dates.start.date()}",
        f"- Sessions: {len(dataset.calendar):,}, from {dataset.calendar[0].date()} to "
        f"{dataset.calendar[-1].date()}",
        f"- Holdout start `H`: {dataset.dates.holdout_start.date()}",
        f"- Rows (session, ticker): {len(features):,}",
        "",
        "## 2. Definitions and tiers",
        "",
        "`r` is the daily log return of the adjusted close, `P` the adjusted close, `H`, `L`, `O`, "
        "`C` the adjusted high, low, open and close, `V` volume, `A` = "
        f"{cfg.target.annualisation}. Every window ends at session `t` and is counted in "
        "master-calendar sessions. `window` is the number of sessions of input the feature reads. "
        "`first_valid_offset` is the number of sessions after an asset's first price before the "
        "feature can be defined; blank when it depends on VIX history or other assets.",
        "",
        md_table(definitions_table()),
        "",
        "Model to tier: "
        + ", ".join(f"`{m}` -> {t}" for m, t in MODEL_TIERS.items())
        + ". `full_vixlag` is the VIX-lagged robustness variant of `full` (specification F2).",
        "",
        "## 3. First valid observation by feature and asset",
        "",
        md_table(first_valid_table(features)),
        "",
        "## 4. Missing values",
        "",
        "`warm_up` counts missing values before the feature's first valid date for the ticker "
        "(not enough history since the experiment start or the ETF's inception). "
        "`after_warm_up` counts missing values after it; each is explained below.",
        "",
        md_table(counts),
        "",
        "### Missing values after warm-up",
        "",
        md_table(examples.head(MAX_EXAMPLES)),
    ]
    if len(examples) > MAX_EXAMPLES:
        summary = examples.groupby(["feature", "reason"]).size().rename("count").reset_index()
        out += [
            f"\n_First {MAX_EXAMPLES} of {len(examples):,} shown. All, by reason:_",
            "",
            md_table(summary),
        ]
    out += [
        "",
        "## 5. Non-finite values",
        "",
        f"Infinite values in the feature table: **{n_inf}**. Undefined values (log of zero, "
        "division by zero) are stored as missing, never as infinity.",
        "",
        "## 6. Targets",
        "",
        f"`RVar_t = ({cfg.target.annualisation}/{cfg.target.horizon}) * "
        f"sum_(i=1..{cfg.target.horizon}) r_(t+i)^2`, `rv = sqrt(rvar)`, `log_rv = ln(rv)`. "
        "The return at `t` is excluded. "
        "`target_end_date` is the session at which the label becomes known.",
        "",
        "Statuses: `ok`; `beyond_data_end` (the window runs past the last loaded session, which in "
        "development mode is the session before `H`); `missing_return` (a return in the window is "
        "missing); `zero_variance` (all five returns are zero; log undefined).",
        "",
        md_table(tt["status"]),
        "",
        "### Maturity",
        "",
        md_table(tt["maturity"]),
        "",
        "Sessions between origin and maturity for every available target:",
        "",
        md_table(tt["offsets"]),
        "",
        "### Distribution of `rv` (available targets)",
        "",
        md_table(tt["distribution"]),
        "",
        "## 7. Usable observations",
        "",
        "Rows with every feature of the tier defined and an available target. These are the rows "
        "the walk-forward harness can use, before its own purge and minimum-history rules.",
        "",
        md_table(usable_rows_table(feature_set)),
        "",
        "## 8. Distribution summaries and extreme values",
        "",
        md_table(distribution_table(features)),
        "",
        "## 9. Limitations",
        "",
        "- Features at the start of the experiment window are missing until enough history has "
        "accumulated inside the window. Every observation dated on or after the start is "
        "visible, including the return dated at the first session: by the indexing rule "
        "(specification 7.2) it is that session's observation, computed in the data layer from "
        "the previous close. No other value dated before the start enters any feature.",
        "- The 66-session windows read 66 returns, which span 67 closing prices.",
        "- Invalid OHLC bars (none in the pinned snapshot) give missing Parkinson and "
        "Garman-Klass values for every window containing them; they are not repaired.",
        "- Parkinson and Garman-Klass measure intraday range only and ignore overnight moves.",
        "- The VIX close is struck fifteen minutes after the ETF close (specification F2); the "
        "`_lag1` columns are the robustness variant.",
        "- Market features (14 to 17) are identical for every ticker on a session. Feature 14 "
        "depends on SPY only; features 15 to 17 depend on the fixed nine sector ETFs only.",
        "- Distribution summaries pool all tickers and sessions; they describe ranges, not "
        "stationarity.",
        "",
    ]
    return "\n".join(out)
