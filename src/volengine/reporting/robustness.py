"""Write-once robustness artifacts (milestone 3 follow-up).

Everything here lives under ``artifacts/robustness/`` and never touches the
original prediction or evaluation artifacts.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from volengine.data.quality import md_table
from volengine.data.store import _parquet_bytes, _write_new, file_sha256, frame_content_sha256
from volengine.features.build import _git_state
from volengine.reporting.tables import _fmt
from volengine.validation import calibration as cal

DGP_TEXT = {
    "iid": "independent N(0, 1)",
    "ma4": "MA(4) overlap of N(0, 1), equal weights",
    "sqerr_ma4": "u1² - u2², independent Gaussian MA(4) errors (equal squared-error accuracy)",
    "ar_ma4": f"AR(1), phi = {cal.AR_PHI}, then MA(4) overlap (persistent)",
    "garch_t_ma4": (
        f"GARCH(1,1) (omega, alpha, beta) = {cal.GARCH} with standardised t({cal.T_DF}) shocks, "
        "then MA(4) overlap (heteroskedastic, heavy-tailed)"
    ),
}


def _directory(root: Path, prefix: str, payload: dict) -> Path:
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    directory = root / "robustness" / f"{prefix}-{digest}"
    if directory.exists():
        raise FileExistsError(f"{directory} exists; remove it by hand to regenerate")
    return directory


def _write_frames(directory: Path, frames: dict[str, pd.DataFrame]) -> dict:
    files = {}
    for name, frame in frames.items():
        path = directory / f"{name}.parquet"
        _write_new(path, _parquet_bytes(frame, index=False))
        files[path.name] = {
            "sha256": file_sha256(path),
            "content_sha256": frame_content_sha256(frame),
        }
    return files


def _finish(directory: Path, report: str, files: dict, extra: dict) -> None:
    path = directory / "report.md"
    _write_new(path, report.encode())
    files["report.md"] = {"sha256": file_sha256(path)}
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "code": _git_state(),
        "files": files,
        "includes_holdout": False,
        **extra,
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
    )


def _rate(row) -> str:
    return f"{100 * row['rate']:.2f} [{100 * row['ci_low']:.1f}, {100 * row['ci_high']:.1f}]"


def dm_calibration_report(design: cal.Design, summary: pd.DataFrame, seconds: float) -> str:
    est = list(cal.ESTIMATORS)
    lines = [
        "# Diebold-Mariano calibration study (synthetic data only)",
        "",
        f"Generated {datetime.now(UTC).date()} at commit `{_git_state()['commit']}`. "
        f"Runtime {seconds:.0f} s. No model output or market data is used.",
        "",
        "## Design",
        "",
        f"- Sample sizes {', '.join(map(str, design.sizes))}; "
        f"{len(design.seeds)} independent seeds "
        f"({', '.join(map(str, design.seeds))}) x {design.reps:,} replications = "
        f"{len(design.seeds) * design.reps:,} per cell. "
        f"Nominal level {design.level:.0%}, two-sided.",
        "- Null: the loss differential has mean zero. Alternative: mean "
        f"`{design.effect} * omega / sqrt(n)`, where omega is the DGP's true long-run "
        "standard deviation, so an "
        "oracle test would have the same power at every n. Null and alternative share draws.",
        "- Size-adjusted power uses the seed's own null 95% quantile of |statistic| "
        "as critical value.",
        "- Rates in percent with 95% Wilson intervals over the pooled replications; the seed range "
        "shows variation between independent seeds.",
        "",
        "| DGP | description | omega^2 |",
        "|---|---|---|",
        *[f"| `{g}` | {DGP_TEXT[g]} | {cal.long_run_sd(g) ** 2:.3g} |" for g in cal.DGPS],
        "",
        "| estimator | LRV | reference |",
        "|---|---|---|",
        "| `bartlett_e2` | Bartlett, lag max(4, floor(4(n/100)^{2/9})) (specified, E2) "
        "| HLN, t(n-1) |",
        "| `rect_h1` | rectangular weights, lag h - 1 = 4 | HLN, t(n-1) |",
        "| `bartlett_and` | Bartlett, Andrews (1991) AR(1) plug-in bandwidth | HLN, t(n-1) |",
        "| `qs_and` | Quadratic Spectral, Andrews (1991) AR(1) plug-in bandwidth | HLN, t(n-1) |",
        "| `ewc` | equal-weighted cosine, B = floor(0.4 n^{2/3}) | t(B), no HLN |",
        "",
        "EWC degrees of freedom: "
        f"{', '.join(f'n = {n}: B = {cal.ewc_b(n)}' for n in design.sizes)}. "
        f"E2 lags: {', '.join(f'n = {n}: {cal.e2_lag(n)}' for n in design.sizes)}.",
        "",
    ]
    for case, title in (("null", "Size (target 5%)"), ("alternative", "Power")):
        lines += [f"## {title}", ""]
        for dgp in cal.DGPS:
            part = summary[(summary["dgp"] == dgp) & (summary["case"] == case)]
            rows = []
            for n in design.sizes:
                cell = part[part["n"] == n].set_index("estimator")
                row = {"n": n}
                for e in est:
                    r = cell.loc[e]
                    row[e] = _rate(r)
                    if case == "alternative":
                        row[e] += f"; adj {100 * r['size_adjusted_rate']:.1f}"
                rows.append(row)
            lines += [f"### `{dgp}`", "", md_table(pd.DataFrame(rows)), ""]
        if case == "null":
            spread = summary[summary["case"] == "null"][
                ["dgp", "n", "estimator", "seed_min", "seed_max", "undefined"]
            ]
            lines += [
                "### Seed ranges and undefined estimates under the null",
                "",
                md_table(_fmt(spread)),
                "",
            ]
    return "\n".join(lines)


def write_dm_calibration(root: Path, design: cal.Design | None = None) -> Path:
    design = design or cal.Design()
    directory = _directory(root, "dm-calibration", asdict(design))
    start = time.perf_counter()
    results = pd.DataFrame(cal.run(design))
    summary = cal.summarise(results)
    seconds = time.perf_counter() - start
    directory.mkdir(parents=True)
    files = _write_frames(directory, {"results": results, "summary": summary})
    _finish(
        directory,
        dm_calibration_report(design, summary, seconds),
        files,
        {"design": asdict(design), "runtime_seconds": round(seconds, 1)},
    )
    return directory


def _size_power_tables(summary, key, keys, groups, sizes, labels) -> list[str]:
    """Markdown size and power tables: one row per (group, n), one column per ``key`` value."""
    lines = []
    for case, title in (("null", "Size (nominal 5%)"), ("alternative", "Power")):
        part = summary[summary["case"] == case]
        if part.empty:
            continue
        rows = []
        for g in groups:
            for n in sizes:
                cell = part[(part["dgp"] == g) & (part["n"] == n)].set_index(key)
                if cell.empty:
                    continue
                row = {"design": g, "n": n}
                for k in keys:
                    r = cell.loc[k]
                    row[labels.get(k, k)] = _rate(r) + (
                        f" (seeds {100 * r['seed_min']:.1f}-{100 * r['seed_max']:.1f})"
                        if case == "null"
                        else f"; adj {100 * r['size_adjusted_rate']:.1f}"
                    )
                rows.append(row)
        lines += [f"## {title}", "", md_table(pd.DataFrame(rows)), ""]
    return lines


def write_dm_confirmation(root: Path, design: cal.Design | None = None) -> Path:
    """Confirmation run of the adopted EWC test on seeds not used to select it."""
    design = design or cal.CONFIRMATION
    payload = {"design": asdict(design), "dgps": cal.CONFIRMATION_DGPS}
    directory = _directory(root, "dm-confirmation", payload)
    start = time.perf_counter()
    results = pd.DataFrame(cal.run(design, cal.CONFIRMATION_DGPS, cal.CONFIRMATION_ESTIMATORS))
    summary = cal.summarise(results)
    seconds = time.perf_counter() - start
    criterion = summary[(summary["case"] == "null") & summary["dgp"].isin(cal.DGPS)]
    passed = {
        e: int(((g["rate"] >= 0.03) & (g["rate"] <= 0.08)).sum())
        for e, g in criterion.groupby("estimator")
    }
    cells = len(cal.DGPS) * len(design.sizes)
    report = [
        "# Diebold-Mariano confirmation run (synthetic data only)",
        "",
        f"Generated {datetime.now(UTC).date()} at commit `{_git_state()['commit']}`. "
        f"Runtime {seconds:.0f} s. Seeds {', '.join(map(str, design.seeds))} were not used to "
        f"select the method. {design.reps:,} replications per seed and cell. "
        "Design and criterion: `docs/robustness/EWC_DM.md` section 5.",
        "",
        "- `ewc`: adopted primary test (EWC, B = floor(0.4 n^(2/3)), t(B)).",
        "- `bartlett_e2`: legacy test (Bartlett, E2 lag, HLN, t(n-1)).",
        "- `qlike_garch` was never used in the selection; size only.",
        "",
        "Criterion (pooled size in [3%, 8%] in every cell of the five selection designs): "
        + "; ".join(
            f"`{e}` {passed.get(e, 0)} of {cells} cells" for e in cal.CONFIRMATION_ESTIMATORS
        )
        + ".",
        "",
        *_size_power_tables(
            summary,
            "estimator",
            cal.CONFIRMATION_ESTIMATORS,
            cal.CONFIRMATION_DGPS,
            design.sizes,
            {},
        ),
        f"Undefined (non-positive) variance estimates: {int(summary['undefined'].sum())}.",
        "",
    ]
    directory.mkdir(parents=True)
    files = _write_frames(directory, {"results": results, "summary": summary})
    _finish(
        directory,
        "\n".join(report),
        files,
        {**payload, "runtime_seconds": round(seconds, 1), "cells_in_band": passed},
    )
    return directory


def write_mz_calibration(root: Path, design=None) -> Path:
    """Mincer-Zarnowitz calibration study (``docs/robustness/MZ_CALIBRATION.md``)."""
    from volengine.validation import mz_calibration as mz

    design = design or mz.Design()
    payload = {"design": asdict(design), "dgps": mz.DGPS}
    directory = _directory(root, "mz-calibration", payload)
    start = time.perf_counter()
    results = pd.DataFrame(mz.run(design))
    summary = mz.summarise(results)
    seconds = time.perf_counter() - start
    report = [
        "# Mincer-Zarnowitz calibration study (synthetic data only)",
        "",
        f"Generated {datetime.now(UTC).date()} at commit `{_git_state()['commit']}`. "
        f"Runtime {seconds:.0f} s. Seeds {', '.join(map(str, design.seeds))} x "
        f"{design.reps:,} replications per cell. Designs, variants and the decision rule: "
        "`docs/robustness/MZ_CALIBRATION.md`. Alternative: forecast scaled by "
        f"{mz.ALTERNATIVE_SCALE}.",
        "",
        "- `legacy`: Bartlett, E2 lag, chi2(2) (as specified).",
        "- `ewc_f`: EWC, B = floor(0.4 n^(2/3)), ((B-1)/(2B)) W against F(2, B-1).",
        "- `ewc_chi2`: EWC against chi2(2) (diagnostic).",
        "",
        *_size_power_tables(summary, "variant", mz.VARIANTS, mz.DGPS, design.sizes, {}),
        f"Undefined statistics: {int(summary['undefined'].sum())}.",
        "",
    ]
    directory.mkdir(parents=True)
    files = _write_frames(directory, {"results": results, "summary": summary})
    _finish(directory, "\n".join(report), files, {**payload, "runtime_seconds": round(seconds, 1)})
    return directory


# --- HAR instability diagnostics (retrospective; original results unchanged) ---------

FOCUS = pd.Timestamp("2020-03-27")


def _hat_share(x: np.ndarray, new: np.ndarray) -> float:
    """Share of total leverage (trace of the hat matrix = p) held by ``new`` rows."""
    q, _ = np.linalg.qr(x)
    h = (q**2).sum(axis=1)
    return float(h[new].sum() / h.sum())


def har_diagnostics(a, b, focus: pd.Timestamp = FOCUS) -> tuple[dict[str, pd.DataFrame], str]:
    """Diagnostics of experiment A's ``har`` refit at ``focus``; ``a``, ``b`` are evaluations."""
    from volengine.models.baselines import har_design
    from volengine.validation.splits import schedule_for, training_mask

    refits = schedule_for(a.cfg, a.features, a.targets, a.calendar)
    pos = next(i for i, r in enumerate(refits) if r.date == focus)
    before, at, after = refits[pos - 1], refits[pos], refits[pos + 1]
    fits = next(r for r in a.runs if r.model == "har").fits
    pooled = next(r for r in a.runs if r.model == "har_pooled").fits

    coef_rows = []
    for refit in (before, at, after):
        for _, f in fits[fits["refit_date"] == refit.date].iterrows():
            c = json.loads(f["coefficients"])
            coef_rows.append(
                {
                    "refit": refit.date,
                    "ticker": f["unit"],
                    "n_rows": f["n_rows"],
                    "rank": f["rank"],
                    "condition": f["condition"],
                    "floor": f["floor"],
                    **c,
                }
            )
        p = pooled[pooled["refit_date"] == refit.date].iloc[0]
        c = json.loads(p["coefficients"])
        coef_rows.append(
            {
                "refit": refit.date,
                "ticker": "pooled slopes",
                "n_rows": p["n_rows"],
                "rank": p["rank"],
                "condition": p["condition"],
                "floor": np.nan,
                "b0": np.nan,
                **{k: c[k] for k in ("x1", "x5", "x22")},
            }
        )
    coefficients = pd.DataFrame(coef_rows)

    train_frame = a.features.join(a.targets[["rvar", "target_end_date", "status"]])
    mask = training_mask(a.features, a.targets, at)
    train = train_frame[mask]
    new = (train["target_end_date"] > before.date).to_numpy()
    dist_rows = []
    for ticker, rows in train.groupby("ticker", sort=False):
        is_new = new[train.index.get_indexer(rows.index)]
        x = har_design(rows)
        x["rvar"] = rows["rvar"]
        design = np.column_stack([np.ones(len(rows)), x[["x1", "x5", "x22"]].to_numpy()])
        row = {"ticker": ticker, "rows": len(rows), "new_rows": int(is_new.sum())}
        for col in ("x22", "rvar"):
            old = x.loc[~is_new, col]
            row[f"{col}_old_median"] = float(old.median())
            row[f"{col}_old_max"] = float(old.max())
            row[f"{col}_new_max"] = float(x.loc[is_new, col].max())
        row["new_rows_leverage_share"] = _hat_share(design, is_new)
        dist_rows.append(row)
    distributions = pd.DataFrame(dist_rows)

    har_pred = next(r for r in a.runs if r.model == "har").predictions
    block = har_pred[har_pred["refit_date"] == at.date].merge(
        a.common[["ticker", "date", "rvar"]], on=["ticker", "date"], how="left"
    )
    block["ratio"] = block["rvar"] / block["V"]
    forecasts = (
        block.groupby("ticker", sort=False)
        .agg(
            forecasts=("V", "size"),
            evaluated=("rvar", lambda s: int(s.notna().sum())),
            floored=("floored", "sum"),
            V_min=("V", "min"),
            V_max=("V", "max"),
            rvar_max=("rvar", "max"),
            ratio_max=("ratio", "max"),
            ratio_min=("ratio", "min"),
        )
        .reset_index()
    )

    in_block = a.losses["date"].between(at.block[0], at.block[-1])
    contrib_rows = []
    for model, g in a.losses.groupby("model", sort=False):
        blk = in_block[g.index]
        per_all = g.groupby("ticker")["qlike"].mean()
        per_ex = g[~blk].groupby("ticker")["qlike"].mean()
        share = g[blk].groupby("ticker")["qlike"].sum() / g.groupby("ticker")["qlike"].sum()
        contrib_rows.append(
            {
                "model": model,
                "qlike_all": float(per_all.mean()),
                "qlike_excluding_block": float(per_ex.mean()),
                "block_origins": int(blk.sum()),
                "XLF_loss_share_from_block": float(share.get("XLF", np.nan)),
                "max_asset_loss_share_from_block": float(share.max()),
            }
        )
    contribution = pd.DataFrame(contrib_rows)
    per_asset = (
        a.losses[a.losses["model"] == "har"]
        .assign(block=in_block)
        .groupby("ticker")
        .apply(
            lambda g: pd.Series(
                {
                    "qlike_all": g["qlike"].mean(),
                    "qlike_excluding_block": g.loc[~g["block"], "qlike"].mean(),
                    "block_share_of_total_loss": g.loc[g["block"], "qlike"].sum()
                    / g["qlike"].sum(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    keys = block[["ticker", "date"]]
    rows = []
    for ev in (a, b):
        sub = ev.losses.merge(keys, on=["ticker", "date"])
        sub = sub[sub["model"].isin(["har", "har_pooled", "ewma"])]
        for (model, ticker), g in sub.groupby(["model", "ticker"]):
            rows.append(
                {
                    "experiment": ev.cfg.experiment,
                    "model": model,
                    "ticker": ticker,
                    "n": len(g),
                    "qlike": g["qlike"].mean(),
                }
            )
    vs = pd.DataFrame(rows).pivot_table(
        index=["ticker"], columns=["model", "experiment"], values="qlike"
    )
    vs.columns = [f"{m}_{e}" for m, e in vs.columns]
    vs = vs.reset_index()
    b_har = next(r for r in b.runs if r.model == "har")
    b_rows = b_har.predictions.merge(keys, on=["ticker", "date"])
    b_refits = sorted(b_rows["refit_date"].unique())
    b_fits = b_har.fits[b_har.fits["refit_date"].isin(b_refits)]
    b_coef = pd.DataFrame(
        [
            {
                "refit": f["refit_date"],
                "ticker": f["unit"],
                "n_rows": f["n_rows"],
                "condition": f["condition"],
                **json.loads(f["coefficients"]),
            }
            for _, f in b_fits.iterrows()
        ]
    )
    b_floored = int(b_rows["floored"].sum())

    tables = {
        "coefficients": coefficients,
        "distributions": distributions,
        "block_forecasts": forecasts,
        "contribution": contribution,
        "per_asset_har": per_asset,
        "a_vs_b_block": vs,
        "b_coefficients": b_coef,
    }
    report = "\n".join(
        [
            "# HAR instability diagnostics: experiment A, refit of "
            f"{at.date.date()} (retrospective)",
            "",
            f"Generated {datetime.now(UTC).date()} at commit `{_git_state()['commit']}`. "
            "Development data only. The original `har` predictions and the original evaluation "
            "are read, not changed. Figures that exclude the block are a retrospective "
            "diagnostic and do not replace the primary `har` result.",
            "",
            f"- Refit `R` = {at.date.date()}; block {at.block[0].date()} to "
            f"{at.block[-1].date()} ({len(at.block)} sessions). Previous refit "
            f"{before.date.date()}; next {after.date.date()}.",
            f"- Training rows added at `R` (labels maturing after {before.date.date()}): "
            f"{int(new.sum())} across {len(at.active)} assets "
            f"({int(new.sum()) // max(len(at.active), 1)} per asset).",
            "",
            "## Fits before, at and after the refit (per-asset `har`; pooled slopes for reference)",
            "",
            md_table(_fmt(coefficients)),
            "",
            "## Training sample at the refit: old rows versus the rows added at R",
            "",
            "Variance units are annualised. `new_rows_leverage_share` is the share of the "
            "hat-matrix trace (= 4 parameters) held by the new rows; with no influence it "
            "would be about new_rows / rows.",
            "",
            md_table(_fmt(distributions)),
            "",
            "## Forecasts of the block",
            "",
            "`ratio` = RVar / V on evaluated origins; QLIKE grows roughly linearly in "
            "large ratios.",
            "",
            md_table(_fmt(forecasts)),
            "",
            "## Contribution of the block to aggregate QLIKE (equal-weight across assets)",
            "",
            "The same block of origins is removed for every model, so the comparison is "
            "symmetric. Retrospective diagnostic only.",
            "",
            md_table(_fmt(contribution)),
            "",
            md_table(_fmt(per_asset)),
            "",
            "## Experiment B on the same origins",
            "",
            "B forecasts these origins from refit(s) "
            f"{', '.join(str(pd.Timestamp(d).date()) for d in b_refits)}; "
            f"floored B `har` forecasts on them: {b_floored}. Mean QLIKE on the block's origins:",
            "",
            md_table(_fmt(vs)),
            "",
            md_table(_fmt(b_coef)),
            "",
        ]
    )
    return tables, report


def write_har_diagnostics(a, b, root: Path) -> Path:
    payload = {
        "a": a.cfg.config_hash(),
        "b": b.cfg.config_hash(),
        "focus": str(FOCUS.date()),
        "predictions": {
            ev.cfg.experiment: {r.model: frame_content_sha256(r.predictions) for r in ev.runs}
            for ev in (a, b)
        },
    }
    directory = _directory(root, "har-diagnostics", payload)
    tables, report = har_diagnostics(a, b)
    directory.mkdir(parents=True)
    files = _write_frames(directory, tables)
    _finish(directory, report, files, {"inputs": payload})
    return directory


# --- log-HAR section of the robustness evaluation ----------------------------------


def _qlike(rvar: np.ndarray, v: np.ndarray) -> np.ndarray:
    ratio = rvar / v
    return ratio - np.log(ratio) - 1


def log_har_section(evaluations) -> str:
    """Fit health, offsets, smearing and the uncorrected diagnostic for ``har_log``."""
    lines = [
        "## Log-HAR (`har_log`, robustness model)",
        "",
        "Specification: `docs/robustness/LOG_HAR.md` (written before implementation). "
        "`har` and `har_pooled` are unchanged; their predictions are the original stored ones. "
        "The uncorrected forecast `V / s` (no smearing) is a diagnostic only.",
        "",
    ]
    rows, coef_rows = [], []
    for ev in evaluations:
        run = next((r for r in ev.runs if r.model == "har_log"), None)
        if run is None:
            continue
        fits = run.fits
        ok = fits[fits["status"] == "ok"]
        params = pd.DataFrame([json.loads(c) for c in ok["coefficients"]], index=ok.index)
        params["ticker"], params["refit_date"] = ok["unit"].to_numpy(), ok["refit_date"].to_numpy()
        pred = run.predictions.merge(
            params[["ticker", "refit_date", "smearing"]], on=["ticker", "refit_date"]
        ).merge(ev.common[["ticker", "date", "rvar"]], on=["ticker", "date"])
        q = _qlike(pred["rvar"].to_numpy(), pred["V"].to_numpy())
        q_raw = _qlike(pred["rvar"].to_numpy(), (pred["V"] / pred["smearing"]).to_numpy())
        pred = pred.assign(q=q, q_raw=q_raw)
        per = pred.groupby("ticker")[["q", "q_raw"]].mean()
        rows.append(
            {
                "experiment": ev.cfg.experiment,
                "fits": len(fits),
                "failed": int((fits["status"] != "ok").sum()),
                "max_condition": float(fits["condition"].max()),
                "smearing_min": float(params["smearing"].min()),
                "smearing_median": float(params["smearing"].median()),
                "smearing_max": float(params["smearing"].max()),
                "qlike_SPY": float(per.loc["SPY", "q"]),
                "qlike_SPY_uncorrected": float(per.loc["SPY", "q_raw"]),
                "qlike_all": float(per["q"].mean()),
                "qlike_all_uncorrected": float(per["q_raw"].mean()),
            }
        )
        spy = params[params["ticker"] == "SPY"]
        for i in (0, len(spy) // 2, len(spy) - 1):
            r = spy.iloc[i]
            coef_rows.append(
                {
                    "experiment": ev.cfg.experiment,
                    "refit": r["refit_date"],
                    **{k: r[k] for k in ("b0", "z1", "z5", "z22", "offset", "smearing")},
                }
            )
    lines += [
        "Fit health and the effect of the smearing correction (QLIKE on common origins):",
        "",
        md_table(_fmt(pd.DataFrame(rows))),
        "",
        "SPY coefficients at the first, middle and last refit:",
        "",
        md_table(_fmt(pd.DataFrame(coef_rows))),
    ]
    return "\n".join(lines)
