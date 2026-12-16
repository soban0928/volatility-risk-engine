"""Development-period evaluation of stored predictions, rendered to Markdown.

Reads only stored artifacts: the development feature set (outcomes come from
its target table) and the stored predictions of each model. Nothing here
loads holdout data or fits a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from volengine.config import Config
from volengine.data.quality import md_table
from volengine.data.store import (
    _parquet_bytes,
    _write_new,
    file_sha256,
    frame_content_sha256,
    load_dataset,
)
from volengine.features.build import (
    _git_state,
    feature_set_id,
    load_feature_set,
    read_feature_manifest,
)
from volengine.holdout import restrict_run
from volengine.reporting.garch import crisis_section, garch_section
from volengine.reporting.xgb import cuts_section, xgb_section
from volengine.validation import metrics
from volengine.validation.splits import schedule_for, validation_split
from volengine.validation.walkforward import load_model_run, read_model_manifest

# The ten frozen models: primary set, then secondary (ablation, pooling).
MODEL_ORDER = (
    "rw",
    "ewma",
    "har",
    "garch",
    "xgb_full",
    "xgb_close",
    "xgb_ohlc",
    "har_pooled",
    "xgb_close_asset",
    "xgb_full_asset",
)
# Version of the statistical inference in an evaluation directory's name.
# "ewc": DM by EWC/t(B) (legacy shown alongside), MZ p-values exploratory
# (amendments of 2026-12-11). Directories without a suffix predate them.
INFERENCE_VERSION = "ewc"
DM_COLUMNS = [
    "family",
    "loss",
    "model_a",
    "model_b",
    "n",
    "bandwidth",
    "mean_diff",
    "statistic",
    "p_value",
    "p_holm",
    "status",
]


@dataclass
class ExperimentEvaluation:
    cfg: Config
    calendar: pd.DatetimeIndex
    runs: list
    targets: pd.DataFrame
    features: pd.DataFrame
    common: pd.DataFrame
    exclusions: pd.DataFrame
    losses: pd.DataFrame
    metrics: pd.DataFrame
    coverage: pd.DataFrame
    dm: pd.DataFrame
    mz: pd.DataFrame
    models: tuple[str, ...] = MODEL_ORDER
    period: str = "development"


def evaluate_experiment(
    cfg: Config, models: tuple[str, ...] = MODEL_ORDER, period: str = "development"
) -> ExperimentEvaluation:
    """Evaluate stored forecasts. ``period="holdout"`` reads the full-calendar run and scores
    holdout origins ``t >= H`` only (H1, ``docs/HOLDOUT_PROTOCOL.md`` section 2)."""
    if period not in ("development", "holdout"):
        raise ValueError(f"unknown period {period!r}")
    holdout = period == "holdout"
    dataset = load_dataset(cfg, include_holdout=holdout)  # development data only by default
    fs = load_feature_set(cfg, include_holdout=holdout)
    runs = [load_model_run(cfg, m, holdout) for m in models]
    # ``scored`` is the target table origins are scored on. ``fs`` keeps the full,
    # row-aligned features and targets, which the schedule sections of the report rebuild.
    scored = fs.targets
    if holdout:
        start = dataset.dates.holdout_start
        runs = [restrict_run(r, start) for r in runs]
        scored = scored[scored["date"] >= start].reset_index(drop=True)
    common, exclusions = metrics.common_origins(runs, scored)
    losses = metrics.loss_panel(runs, common)
    return ExperimentEvaluation(
        cfg=cfg,
        calendar=dataset.calendar,
        runs=runs,
        targets=fs.targets,
        features=fs.features,
        common=common,
        exclusions=exclusions,
        losses=losses,
        metrics=metrics.metric_table(losses),
        coverage=metrics.coverage_table(runs, scored),
        dm=metrics.dm_table(losses, list(models), metrics.dm_families(list(models))),
        mz=metrics.mz_table(metrics.forecasts_on(runs, common)),
        models=tuple(models),
        period=period,
    )


def _fmt(frame: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(
                lambda v: (
                    ""
                    if pd.isna(v)
                    else f"{v:.{digits}g}"
                    if abs(v) < 1e-3 or abs(v) >= 1e4
                    else f"{v:.{digits}f}"
                )
            )
        elif pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.date.astype(str)
    return out


def split_examples(ev: ExperimentEvaluation, picks=(0, 1, -1)) -> pd.DataFrame:
    cfg = ev.cfg
    refits = schedule_for(cfg, ev.features, ev.targets, ev.calendar)
    rows = []
    for i in picks:
        refit = refits[i]
        split = validation_split(
            ev.features,
            ev.targets,
            refit,
            ev.calendar,
            cfg.validation.validation_tail,
            cfg.target.horizon,
        )
        train_end = ev.targets.loc[
            (ev.targets["target_end_date"] <= refit.date)
            & ev.features["valid_full"]
            & (ev.targets["status"] == "ok"),
            "date",
        ].max()
        fit_dates = ev.features.loc[split.fit, "date"]
        rows.append(
            {
                "refit": i if i >= 0 else len(refits) + i,
                "R": refit.date,
                "block": f"{refit.block[0].date()} to {refit.block[-1].date()}",
                "active": len(refit.active),
                "last train origin": train_end,
                "fit origins": f"{fit_dates.min().date()} to {fit_dates.max().date()}",
                "tail origins": (
                    f"{split.tail_first_origin.date()} to {split.tail_last_origin.date()}"
                ),
                "SPY eligible rows": refit.eligible_rows.get("SPY", 0),
            }
        )
    return pd.DataFrame(rows)


def activation_table(ev: ExperimentEvaluation) -> pd.DataFrame:
    refits = schedule_for(ev.cfg, ev.features, ev.targets, ev.calendar)
    first = {}
    for refit in refits:
        for t in refit.active:
            first.setdefault(t, refit.date)
    return pd.DataFrame(
        [{"ticker": t, "first refit as active asset": first.get(t)} for t in ev.cfg.data.tickers]
    )


def _metric_wide(ev: ExperimentEvaluation, metric: str) -> pd.DataFrame:
    wide = ev.metrics.pivot(index="ticker", columns="model", values=metric)
    order = [*ev.cfg.data.tickers, "all"]
    return wide.reindex(
        index=[t for t in order if t in wide.index], columns=list(ev.models)
    ).reset_index()


def experiment_section(ev: ExperimentEvaluation) -> list[str]:
    cfg = ev.cfg
    holdout = ev.period == "holdout"
    fs_manifest = read_feature_manifest(cfg, feature_set_id(cfg, holdout))
    manifests = {r.model: read_model_manifest(cfg, r.model, holdout) for r in ev.runs}
    m = ev.metrics
    fits = pd.concat([r.fits for r in ev.runs], ignore_index=True)
    har_fits = fits[fits["model"].isin(["har", "har_pooled"])]
    floors = ev.coverage.groupby("model")["floored"].sum()
    evaluated_floor = (
        ev.losses.merge(
            pd.concat([r.predictions[["model", "ticker", "date", "floored"]] for r in ev.runs]),
            on=["model", "ticker", "date"],
        )
        .groupby("model")["floored"]
        .sum()
    )
    per_ticker_common = (
        ev.common.groupby("ticker")
        .agg(origins=("date", "size"), first=("date", "min"), last=("date", "max"))
        .reset_index()
    )
    spy = (
        m[m["ticker"] == "SPY"]
        .set_index("model")
        .loc[list(ev.models), ["n", *metrics.METRICS, "qlike_rank"]]
        .reset_index()
    )
    agg = (
        m[m["ticker"] == "all"]
        .set_index("model")
        .loc[list(ev.models), ["n", *metrics.METRICS, "qlike_rank"]]
        .reset_index()
    )
    ranks = m[m["ticker"] != "all"].pivot(index="ticker", columns="model", values="qlike_rank")
    best = ranks.idxmin(axis=1).value_counts().reindex(list(ev.models), fill_value=0)
    dm = _shown(ev.dm)
    primary = dm[dm["method"] == "ewc"]
    runtime = pd.DataFrame(
        [
            {
                "model": k,
                "seconds": v["runtime_seconds"],
                "forecasts": v["rows"]["predictions"],
                "predictions sha256": v["content_sha256"]["predictions"][:16],
            }
            for k, v in manifests.items()
        ]
    )
    lines = [
        f"## Experiment {cfg.experiment}",
        "",
        f"- Feature set `{fs_manifest['feature_set_id']}` "
        f"(content `{fs_manifest['dataset_sha256'][:16]}…`), "
        f"snapshot `{fs_manifest['snapshot_id']}`, config hash `{cfg.config_hash()[:16]}…`.",
        (
            f"- Development sessions: {ev.calendar[0].date()} to {ev.calendar[-1].date()} "
            f"({len(ev.calendar):,}). No holdout row was loaded."
            if not holdout
            else f"- Full calendar loaded: {ev.calendar[0].date()} to "
            f"{ev.calendar[-1].date()} ({len(ev.calendar):,} sessions); scored origins are "
            f"holdout origins only ({ev.common['date'].min().date()} to "
            f"{ev.common['date'].max().date()})."
        ),
        "",
        "### Walk-forward schedule (examples with actual dates)",
        "",
        md_table(_fmt(split_examples(ev))),
        "",
        md_table(_fmt(activation_table(ev))),
        "",
        "### Coverage per model",
        "",
        md_table(_fmt(ev.coverage)),
        "",
        "### Common evaluation origins",
        "",
        md_table(_fmt(per_ticker_common)),
        "",
        "Rows excluded from the common set, by cause (from the first refit date on):",
        "",
        md_table(ev.exclusions),
        "",
        "### SPY",
        "",
        md_table(_fmt(spy)),
        "",
        "### Aggregate (equal-weight mean of per-asset metrics)",
        "",
        md_table(_fmt(agg)),
        "",
        "Assets on which each model has the lowest QLIKE: "
        + ", ".join(f"`{k}` {v}" for k, v in best.items())
        + ".",
        "",
    ]
    for metric in metrics.METRICS:
        lines += [f"### Per asset: {metric}", "", md_table(_fmt(_metric_wide(ev, metric))), ""]
    lines += [
        "### HAR fits",
        "",
        f"- Fits: {len(har_fits):,}; "
        f"failed: {int(har_fits['status'].str.startswith('failed').sum())}. "
        f"Largest condition number (unit-norm columns): {har_fits['condition'].max():.1f}.",
        f"- Floor activations among all forecasts: `har` {int(floors.get('har', 0))}, "
        f"`har_pooled` {int(floors.get('har_pooled', 0))}; on the common set: "
        f"`har` {int(evaluated_floor.get('har', 0))}, "
        f"`har_pooled` {int(evaluated_floor.get('har_pooled', 0))}.",
        "",
        *garch_section(ev),
        *xgb_section(ev),
        *crisis_section(ev),
        *cuts_section(ev),
        "### Mincer-Zarnowitz (`RVar = a + b V`; p-values exploratory)",
        "",
        "Coefficients and R² are estimates. The joint Wald test of a = 0, b = 1 is shown with "
        "two covariance estimators, the specified Bartlett/E2 with chi2(2) (`p_bartlett`) and "
        "EWC with the F(2, B-1) reference (`p_ewc_f`). Both were materially oversized in the "
        "2026-12-11 calibration study (`docs/robustness/MZ_CALIBRATION.md`), so neither "
        "p-value is a confirmatory test.",
        "",
        md_table(_fmt(_mz_wide(ev.mz))),
        "",
        "### Diebold-Mariano, pooled across assets",
        "",
        "Primary inference: EWC long-run variance, B = floor(0.4 n^(2/3)) cosines (`bandwidth`), "
        "Student t(B), no HLN factor (amendment of 2026-12-11, `docs/robustness/EWC_DM.md`). "
        "The pooled loss differential on each date is the equal-weight mean of `d` over the "
        "assets with a common origin on that date; the test runs on that single date series, "
        "so panel rows are never treated as independent.",
        "",
        md_table(_fmt(primary[primary["scope"] == "pooled"][DM_COLUMNS])),
        "",
        "### Diebold-Mariano, SPY",
        "",
        md_table(_fmt(primary[primary["scope"] == "SPY"][DM_COLUMNS])),
        "",
        f"Diebold-Mariano results for every asset and both methods are stored in "
        f"`{cfg.experiment}_dm.parquet`. "
        "Counts of Holm-adjusted rejections at 5% across the 12 assets (QLIKE, EWC):",
        "",
        md_table(_rejections(primary)),
        "",
        "### Diebold-Mariano: legacy sensitivity comparison",
        "",
        "Same loss differentials tested with the originally specified Bartlett/E2/HLN test "
        "(oversized in calibration). Holm-adjusted rejections at 5%, QLIKE, per method:",
        "",
        md_table(_method_comparison(dm)),
        "",
        "### Runtime",
        "",
        md_table(_fmt(runtime)),
        "",
    ]
    return lines


def _shown(dm: pd.DataFrame) -> pd.DataFrame:
    """The E3 (and robustness) families when present; otherwise the all-pairs family."""
    families = dm[dm["family"] != metrics.ALL_PAIRS]
    return families if len(families) else dm


def _mz_wide(mz: pd.DataFrame) -> pd.DataFrame:
    base = mz[mz["method"] == "bartlett"].set_index(["model", "ticker"])
    ewc = mz[mz["method"] == "ewc_f"].set_index(["model", "ticker"])
    out = base[["n", "a", "b", "se_a", "se_b", "r2", "status"]].copy()
    out.insert(out.columns.get_loc("status"), "p_bartlett", base["p_value"])
    out.insert(out.columns.get_loc("status"), "p_ewc_f", ewc["p_value"])
    return out.reset_index()


def _method_comparison(dm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["family", "model_a", "model_b"]
    for (family, a, b), g in dm[dm["loss"] == "qlike"].groupby(keys, sort=False):
        row = {"family": family, "pair": f"{a} vs {b}"}
        for method, label in (("ewc", "EWC"), ("bartlett_hln", "legacy")):
            m = g[g["method"] == method]
            assets = m[m["scope"] != "pooled"]
            pooled = m[m["scope"] == "pooled"]["p_holm"]
            row[f"{label} assets rejected"] = int((assets["p_holm"] < 0.05).sum())
            row[f"{label} pooled p_holm"] = float(pooled.iloc[0]) if len(pooled) else float("nan")
        rows.append(row)
    return _fmt(pd.DataFrame(rows))


def _rejections(dm: pd.DataFrame) -> pd.DataFrame:
    per = dm[(dm["scope"] != "pooled") & (dm["loss"] == "qlike")].copy()
    per["pair"] = per["model_a"] + " vs " + per["model_b"]
    out = per.groupby(["family", "pair"], sort=False).agg(
        tests=("p_holm", "size"),
        defined=("p_holm", lambda s: int(s.notna().sum())),
        rejected=("p_holm", lambda s: int((s < 0.05).sum())),
        b_better=("mean_diff", lambda s: int((s > 0).sum())),
    )
    return out.reset_index()


def view2(a: ExperimentEvaluation, b: ExperimentEvaluation) -> dict[str, pd.DataFrame]:
    """View 2 (5.2): experiment B restricted to the origins shared with A; metrics, DM, MZ."""
    keys = a.common[["ticker", "date"]].merge(b.common[["ticker", "date"]], on=["ticker", "date"])
    losses = b.losses.merge(keys, on=["ticker", "date"])
    common = b.common.merge(keys, on=["ticker", "date"])
    models = list(b.models)
    return {
        "metrics": metrics.metric_table(losses),
        "dm": metrics.dm_table(losses, models, metrics.dm_families(models)),
        "mz": metrics.mz_table(metrics.forecasts_on(b.runs, common)),
    }


def identical_dates_section(a: ExperimentEvaluation, b: ExperimentEvaluation) -> list[str]:
    """View 2 of specification 5.2: both experiments on the same ticker-date origins."""
    shared = a.common.merge(b.common[["ticker", "date"]], on=["ticker", "date"])
    rows = []
    for ev in (a, b):
        subset = ev.losses.merge(shared[["ticker", "date"]], on=["ticker", "date"])
        table = metrics.metric_table(subset)
        for _, r in table[table["ticker"].isin(["SPY", "all"])].iterrows():
            rows.append({"experiment": ev.cfg.experiment, **r.to_dict()})
    frame = pd.DataFrame(rows).sort_values(["ticker", "model", "experiment"])
    rvar_diff = float(
        a.common.merge(b.common, on=["ticker", "date"]).eval("rvar_x - rvar_y").abs().max()
    )
    return [
        "## Experiments A and B on identical origins",
        "",
        f"Shared ticker-date origins: {len(shared):,} "
        f"({shared['date'].min().date()} to {shared['date'].max().date()}). "
        "Largest difference between the two experiments' realised targets on them: "
        f"{rvar_diff:.3g} "
        "(both read the same snapshot). Only the training history differs.",
        "",
        md_table(
            _fmt(frame[["ticker", "model", "experiment", "n", *metrics.METRICS, "qlike_rank"]])
        ),
        "",
        *_view2_inference(a, b),
    ]


def _view2_inference(a: ExperimentEvaluation, b: ExperimentEvaluation) -> list[str]:
    v = view2(a, b)
    dm = _shown(v["dm"])
    primary = dm[dm["method"] == "ewc"]
    return [
        "### View 2: Diebold-Mariano, experiment B on the shared origins (EWC, pooled)",
        "",
        md_table(_fmt(primary[primary["scope"] == "pooled"][DM_COLUMNS])),
        "",
        "SPY:",
        "",
        md_table(_fmt(primary[primary["scope"] == "SPY"][DM_COLUMNS])),
        "",
        "Holm-adjusted rejections at 5% across assets (QLIKE, EWC):",
        "",
        md_table(_rejections(primary)),
        "",
        f"Experiment B on the shared origins: all DM rows (both methods), metrics and "
        f"Mincer-Zarnowitz (exploratory) are stored in `{b.cfg.experiment}_on_"
        f"{a.cfg.experiment}_{{dm,metrics,mz}}.parquet`. Experiment A on these origins is "
        "view 1 restricted to them; A's common origins are almost all shared.",
        "",
    ]


PERIOD_NOTE = {
    "development": "Development data only: no holdout row was loaded, and these are not "
    "holdout findings.",
    "holdout": "**Holdout period** (origins on or after H, `docs/HOLDOUT_PROTOCOL.md`): the "
    "single logged run of the frozen walk-forward over the full snapshot. Only the SPY, "
    "experiment A, QLIKE comparison of `xgb_full` against `garch` and `har` (5.5) is "
    "confirmatory; everything else is secondary.",
}


def build_report(
    evaluations: list[ExperimentEvaluation],
    title: str = "Development-period evaluation",
    preamble: str = "",
) -> str:
    models = evaluations[0].models
    pairs = len(models) * (len(models) - 1) // 2
    family = {6: "six", 10: "ten", 15: "fifteen", 21: "twenty-one"}.get(pairs, str(pairs))
    if metrics.dm_families(list(models)).keys() != {metrics.ALL_PAIRS}:
        holm = (
            "Holm adjustment within each frozen E3 family (primary: `xgb_full` against `rw`, "
            "`ewma`, `har`, `garch`; feature ablation: three tests; pooling decomposition: six "
            "tests), separately per scope (asset or pooled), loss and method; robustness "
            "variants against their reference model form their own family. The table of all "
            f"{pairs} pairs (family `all_pairs`, Holm over all of them) is stored but not used "
            "for conclusions."
        )
    else:
        holm = (
            f"Holm adjustment within each (scope, loss) family of {family} pairs. "
            "These pairwise comparisons are a development diagnostic, not the E3 families, "
            "which need XGBoost."
        )
    lines = [
        f"# {title}",
        "",
        f"Generated {datetime.now(UTC).date()} at commit `{_git_state()['commit']}`. "
        + PERIOD_NOTE[evaluations[0].period],
        "",
        "Conventions: `V` and `RVar` are annualised five-session variances. Metrics are "
        "computed per asset on that asset's common origins (every model forecast it and its "
        "target is known); the aggregate is the equal-weight mean across assets. "
        "QLIKE = mean(RVar/V - ln(RVar/V) - 1). Diebold-Mariano: `d = L(model_a) - L(model_b)`, "
        "two-sided, EWC long-run variance with Student t(B) reference (primary; the original "
        "Bartlett/HLN test is shown as a sensitivity comparison); positive `mean_diff` favours "
        "`model_b`. Mincer-Zarnowitz p-values are exploratory. " + holm,
        "",
    ]
    if preamble:
        lines += [preamble, ""]
    for ev in evaluations:
        lines += experiment_section(ev)
    if len(evaluations) == 2:
        lines += identical_dates_section(*evaluations)
    return "\n".join(lines)


def write_evaluation(
    evaluations: list[ExperimentEvaluation], root: Path, robustness: bool = False, **report_args
) -> Path:
    """Write the report and its tables to a new directory; refuses to overwrite.

    The primary evaluation goes to ``evaluation/dev-<models>-<A>-<B>-<inference>``;
    a robustness evaluation to ``robustness/evaluation-<models>-<A>-<B>-<inference>``.
    Directories written before the 2026-12-11 amendments have no model list or
    inference suffix and are never touched.
    """
    stamp = "-".join(f"{ev.cfg.experiment}{ev.cfg.config_hash()[:8]}" for ev in evaluations)
    names = list(evaluations[0].models)
    if set(MODEL_ORDER) <= set(names):  # keep the directory name short
        names = ["ten", *[m for m in names if m not in MODEL_ORDER]]
    models = "-".join(names)
    period = evaluations[0].period
    if any(ev.period != period for ev in evaluations):
        raise ValueError("evaluations of different periods cannot share a directory")
    prefix = "dev" if period == "development" else "holdout"
    if robustness:
        mode = "" if period == "development" else "holdout-"
        directory = root / "robustness" / f"evaluation-{mode}{models}-{stamp}-{INFERENCE_VERSION}"
    else:
        directory = root / "evaluation" / f"{prefix}-{models}-{stamp}-{INFERENCE_VERSION}"
    if directory.exists():
        raise FileExistsError(f"{directory} exists; remove it by hand to regenerate")
    directory.mkdir(parents=True)
    files = {}
    for ev in evaluations:
        for name in ("metrics", "dm", "mz", "coverage", "exclusions"):
            path = directory / f"{ev.cfg.experiment}_{name}.parquet"
            frame = getattr(ev, name)
            _write_new(path, _parquet_bytes(frame, index=False))
            files[path.name] = {
                "sha256": file_sha256(path),
                "content_sha256": frame_content_sha256(frame),
            }
    if len(evaluations) == 2:
        a, b = evaluations
        for name, frame in view2(a, b).items():
            path = directory / f"{b.cfg.experiment}_on_{a.cfg.experiment}_{name}.parquet"
            _write_new(path, _parquet_bytes(frame, index=False))
            files[path.name] = {
                "sha256": file_sha256(path),
                "content_sha256": frame_content_sha256(frame),
            }
    report = directory / "report.md"
    _write_new(report, build_report(evaluations, **report_args).encode())
    files["report.md"] = {"sha256": file_sha256(report)}
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "code": _git_state(),
        "files": files,
        "includes_holdout": period == "holdout",
        "period": period,
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    )
    return directory
