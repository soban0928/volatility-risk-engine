"""Milestone 7 development VaR: results, report, charts and write-once storage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from volengine.backtest import run as BR
from volengine.backtest.strategy import PRIMARY_MODELS
from volengine.config import Config
from volengine.data.quality import md_table
from volengine.data.store import _parquet_bytes, _write_new, file_sha256, frame_content_sha256
from volengine.features.build import _git_state
from volengine.reporting import svg
from volengine.reporting.tables import _fmt
from volengine.risk import run as VR
from volengine.risk import var as V
from volengine.validation.walkforward import read_model_manifest

VIEW_LABELS = {
    "A": "View 1: experiment A",
    "B_on_A": "View 2: experiment B (continuous B history) on A's evaluation sessions",
    "B": "View 3: experiment B",
}
PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "xgboost", "arch")
HEADLINE = "SPY"
VARIANCE_SCALING = {
    "garch": "stored var_1d = h_{t+1|t} / 100^2 (native one-step, daily log-return variance)",
    "ewma": "V/252 = S_t (native one-step under the flat-horizon EWMA definition; exact)",
    "rw": "V/252 (flat five-day approximation)",
    "har": "V/252 (flat five-day approximation)",
    "xgb_full": "V/252 (flat five-day approximation)",
    "garch_5d": "garch V/252 (diagnostic of the five-day approximation; not primary)",
}
TEST_DEFINITIONS = {
    "kupiec": "LR_pof = -2[(T-N)ln(1-p)+N ln p-(T-N)ln(1-N/T)-N ln(N/T)], chi2(1), xlogy",
    "christoffersen": "LR_ind from n00,n01,n10,n11 on calendar-adjacent sessions, chi2(1)",
    "conditional_coverage": "LR_cc = LR_pof + LR_ind, chi2(2)",
    "pinball": "(alpha - 1{R < -VaR})(R + VaR), alpha = 0.05, descriptive",
    "breach": "R_{t+1} < -VaR_{t+1} (strict; equality is not a breach)",
}


CUT_COLUMNS = [
    "view", "cut", "model", "T", "expected", "breaches", "rate", "p_pof", "n11",
    "longest_run", "var_mean", "pinball",
]  # fmt: skip
SCALING_COLUMNS = [
    "view", "model", "method", "T", "breaches", "rate", "p_pof", "p_ind", "p_cc",
    "n11", "longest_run", "pinball", "var_mean",
]  # fmt: skip


@dataclass
class VarResults:
    cfgs: tuple[Config, Config]
    tables: dict[str, pd.DataFrame]
    charts: dict[str, str]
    provenance: dict


def _backtest_stats(cfg_a: Config, cfg_b: Config) -> tuple[pd.DataFrame | None, dict | None]:
    root = Path(cfg_a.paths.artifacts_dir) / "backtest"
    found = sorted(root.glob(f"dev-A{cfg_a.config_hash()[:8]}-B{cfg_b.config_hash()[:8]}-*"))
    if len(found) != 1:
        return None, None
    d = found[0]
    manifest = json.loads((d / "manifest.json").read_text())
    if file_sha256(d / "stats.parquet") != manifest["files"]["stats.parquet"]:
        raise V.VarError(f"{d}/stats.parquet does not match its manifest")
    info = {
        "directory": d.name,
        "commit": manifest["code"]["commit"],
        "stats_sha256": manifest["files"]["stats.parquet"],
    }
    return pd.read_parquet(d / "stats.parquet"), info


def build_results(cfg_a: Config, cfg_b: Config) -> VarResults:
    exps = {
        "A": BR.load_experiment(cfg_a, extra_models=()),
        "B": BR.load_experiment(cfg_b, extra_models=()),
    }
    frames, origins, verification = {}, [], []
    for key, exp in exps.items():
        parts = []
        tickers = [t for t in exp.cfg.data.tickers if (exp.common["ticker"] == t).any()]
        for ticker in tickers:
            verification.append(VR.verify_variances(exp, ticker))
            res = VR.asset_var(exp, ticker)
            parts.append(res.frame)
            origins.append(res.origins)
        frames[key] = pd.concat(parts, ignore_index=True)
    forecasts, b_on_a_excl = VR.make_views(frames)
    coverage = VR.coverage_table(forecasts)
    bt_stats, bt_info = _backtest_stats(cfg_a, cfg_b)
    ranking, corr = VR.ranking_table(coverage, forecasts, exps, bt_stats)
    tables = {
        "forecasts": forecasts,
        "coverage": coverage,
        "cuts": VR.cut_table(forecasts),
        "origins": pd.DataFrame(origins),
        "b_on_a_exclusions": b_on_a_excl,
        "verification": pd.DataFrame(verification),
        "spikes": VR.spike_table(forecasts, exps),
        "ranking": ranking,
        "ranking_correlation": corr,
    }
    return VarResults(
        cfgs=(cfg_a, cfg_b),
        tables=tables,
        charts=_charts(forecasts),
        provenance=_provenance(cfg_a, cfg_b, exps, bt_info),
    )


def _provenance(
    cfg_a: Config, cfg_b: Config, exps: dict, bt_info: dict | None, holdout: bool = False
) -> dict:
    preds = {}
    for cfg in (cfg_a, cfg_b):
        for m in PRIMARY_MODELS:
            man = read_model_manifest(cfg, m, holdout)
            preds[f"{cfg.experiment}/{m}"] = {
                "feature_set_id": man["feature_set_id"],
                "role": man["role"],
                "commit": man["code"]["commit"],
                "dirty": man["code"]["dirty"],
                "content_sha256": man["content_sha256"],
            }
    return {
        "config_hash": {"A": cfg_a.config_hash(), "B": cfg_b.config_hash()},
        "snapshot_id": {e: exps[e].snapshot_id for e in ("A", "B")},
        "var": {"A": cfg_a.var.model_dump(), "B": cfg_b.var.model_dump()},
        "alpha": V.ALPHA,
        "quantile": f"numpy.quantile(z, {V.ALPHA}, method={V.QUANTILE_METHOD!r})",
        "normal_quantile": V.NORMAL_Q,
        "residual_window": "expanding, all past out-of-sample residuals, minimum min_history",
        "variance_scaling": VARIANCE_SCALING,
        "tests": TEST_DEFINITIONS,
        "diagnostic_constants": {
            "crisis_windows": VR.CRISIS_WINDOWS,
            "spike_ratio": VR.SPIKE_RATIO,
            "post_spike_origins": VR.POST_SPIKE,
            "ewma_tolerance": VR.EWMA_TOLERANCE,
        },
        "conventions": "docs/VAR.md",
        "predictions": preds,
        "backtest_artifact": bt_info,
        "includes_holdout": holdout,
    }


# --------------------------------------------------------------------------- charts


def _charts(forecasts: pd.DataFrame) -> dict[str, str]:
    out = {}
    for view in VR.VIEW_ORDER:
        sel = forecasts[
            (forecasts["view"] == view) & (forecasts["ticker"] == HEADLINE)
            & (forecasts["method"] == "fhs")
        ]  # fmt: skip
        if sel.empty:
            continue
        for m in PRIMARY_MODELS:
            f = sel[sel["model"] == m].set_index("target").sort_index()
            series = {"return": f["R"], "-VaR (FHS)": -f["var"]}
            br = f.loc[f["breach"], "R"]
            out[f"{view}_{m}.svg"] = svg.line_chart(
                f"{HEADLINE} {VIEW_LABELS[view].split(':')[0]}: {m}, one-day 95% VaR "
                f"({int(f['breach'].sum())} breaches of {len(f)})",
                series,
                y_format="{:.0%}",
                markers={"breach": br},
                max_points=5000,
            )
    return out


# --------------------------------------------------------------------------- report


def _pct(x, d=2):
    return "" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def _table(frame: pd.DataFrame, pct: tuple[str, ...] = (), digits: int = 4) -> str:
    f = frame.copy()
    if "pinball" in f:  # mean quantile loss is shown in units of 1e-4
        f["pinball"] = f["pinball"] * 1e4
        f = f.rename(columns={"pinball": "pinball x1e4"})
    for c in pct:
        if c in f:
            f[c] = f[c].map(_pct)
    return md_table(_fmt(f, digits))


def _cov_view(cov: pd.DataFrame, view: str, ticker: str = HEADLINE) -> pd.DataFrame:
    f = cov[(cov["view"] == view) & (cov["ticker"] == ticker)].copy()
    f["series"] = np.where(f["method"] == "hs", "hs", f["model"] + " / " + f["method"])
    cols = [
        "series", "T", "expected", "breaches", "rate", "lr_pof", "p_pof", "lr_ind", "p_ind",
        "status_ind", "lr_cc", "p_cc", "n11", "longest_run", "pinball", "var_mean",
    ]  # fmt: skip
    return f[cols]


def build_report(res: VarResults) -> str:
    t = res.tables
    cov, cuts, spikes = t["coverage"], t["cuts"], t["spikes"]
    a, b = res.cfgs
    lines = [
        "# Development VaR and risk backtest (milestone 7)",
        "",
        f"Experiments A (`{a.config_hash()[:12]}`) and B (`{b.config_hash()[:12]}`). "
        "Development data only; no holdout row was loaded. Conventions: `docs/VAR.md`. "
        f"One-day {int(100 * (1 - V.ALPHA))}% VaR of each asset's simple return, formed at the "
        "close of `t` for session `t+1` (no execution delay). Filtered historical simulation "
        f"with an expanding window of past out-of-sample residuals (minimum {a.var.min_history}), "
        f"`numpy.quantile(method='{V.QUANTILE_METHOD}')`. Breach: `R < -VaR` (strict). "
        "Baselines: normal quantile with each model's variance, and plain historical simulation "
        f"over {a.var.hist_sim_window} sessions. `garch_5d` is a labelled diagnostic (GARCH's own "
        "`V/252`), never a primary model.",
        "",
        "A failure to reject a coverage hypothesis is not evidence of correct calibration; "
        "p-values are asymptotic chi-squared references.",
        "",
        "## 1. Evaluation origins and exclusions",
        "",
        _table(t["origins"]),
        "",
        "Experiment B on A's evaluation sessions: A sessions not in B's evaluation set "
        "(excluded from view 2):",
        "",
        _table(t["b_on_a_exclusions"]),
        "",
        "## 2. Variance verification",
        "",
        "`ewma_max_abs_diff`: stored `V/252` against the project's EWMA recursion. "
        "`garch_ratio_*`: `252 var_1d / V` for GARCH (one-step against five-day average).",
        "",
        _table(t["verification"], digits=4),
        "",
    ]
    n = 3
    for view in VR.VIEW_ORDER:
        lines += [
            f"## {n}. {HEADLINE} coverage: {VIEW_LABELS[view]}",
            "",
            _table(_cov_view(cov, view), pct=("rate", "var_mean"), digits=3),
            "",
        ]
        n += 1
    for view in VR.VIEW_ORDER:
        fhs = cov[(cov["view"] == view) & (cov["method"] == "fhs")]
        if fhs.empty:
            continue
        wide = fhs.pivot_table(index="ticker", columns="model", values="rate")
        pv = fhs.pivot_table(index="ticker", columns="model", values="p_cc")
        wide.columns = [f"rate {c}" for c in wide.columns]
        pv.columns = [f"p_cc {c}" for c in pv.columns]
        tt = fhs.groupby("ticker")["T"].first().rename("T")
        lines += [
            f"## {n}. All assets, FHS: {VIEW_LABELS[view]}",
            "",
            _table(
                pd.concat([tt, wide, pv], axis=1).reset_index(),
                pct=tuple(wide.columns),
                digits=3,
            ),
            "",
        ]
        n += 1
    pin = cov[cov["ticker"] == HEADLINE].pivot_table(
        index=["view", "model"], columns="method", values="pinball"
    )
    lines += [
        f"## {n}. {HEADLINE} mean quantile (pinball) loss, x 1e4 (descriptive)",
        "",
        "Identical evaluation sessions within each view. Lower is better; no test is applied.",
        "",
        _table((pin * 1e4).reset_index(), digits=4),
        "",
    ]
    n += 1
    c = cuts[(cuts["ticker"] == HEADLINE) & (cuts["method"] == "fhs")]
    c = c[~c["cut"].str.startswith("year")]
    lines += [
        f"## {n}. {HEADLINE} crisis and non-crisis cuts (FHS)",
        "",
        "A crisis window appears only if it contains evaluated target sessions. Experiment B's "
        "evaluation starts after its 250-residual warm-up (2009), and A's after its own (2021), "
        "so the 2008-09 to 2009-03 window is not evaluated in any view and the 2020 window "
        "only in view 3.",
        "",
        _table(
            c[CUT_COLUMNS],
            pct=("rate", "var_mean"),
            digits=3,
        ),
        "",
    ]
    n += 1
    y = cuts[
        (cuts["ticker"] == HEADLINE)
        & (cuts["method"] == "fhs")
        & cuts["cut"].str.startswith("year")
    ]
    yw = (
        y.pivot_table(index=["view", "cut"], columns="model", values="breaches")
        .astype("int64")
        .reset_index()
    )
    yt = y.groupby(["view", "cut"])["T"].first().reset_index()
    lines += [
        f"## {n}. {HEADLINE} breaches by calendar year (FHS)",
        "",
        _table(yt.merge(yw, on=["view", "cut"])),
        "",
    ]
    n += 1
    s = spikes[spikes["ticker"] == HEADLINE]
    lines += [
        f"## {n}. XGBoost spikes ({HEADLINE}, FHS)",
        "",
        f"Spike origin: `sqrt(V_xgb_full) >= {VR.SPIKE_RATIO} x rv_22`. Post-spike: the "
        f"{VR.POST_SPIKE} sessions after a spike that are not spikes themselves.",
        "",
        _table(s, pct=("rate", "var_mean", "sigma_mean"), digits=3),
        "",
    ]
    n += 1
    sc = cov[(cov["ticker"] == HEADLINE) & cov["model"].isin(["garch", "garch_5d"])]
    lines += [
        f"## {n}. Five-day-to-one-day scaling ({HEADLINE}): garch native against garch_5d",
        "",
        _table(
            sc[SCALING_COLUMNS],
            pct=("rate", "var_mean"),
            digits=3,
        ),
        "",
    ]
    sc_cut = cuts[
        (cuts["ticker"] == HEADLINE)
        & cuts["model"].isin(["garch", "garch_5d"])
        & (cuts["method"] == "fhs")
        & ~cuts["cut"].str.startswith("year")
    ]
    lines += [
        _table(
            sc_cut[["view", "cut", "model", "T", "breaches", "rate", "n11", "pinball"]],
            pct=("rate",),
            digits=3,
        ),
        "",
    ]
    n += 1
    lines += [
        f"## {n}. Ranking consistency ({HEADLINE}, descriptive)",
        "",
        "QLIKE on the VaR evaluation origins; milestone 6 rolling tracking RMSE and Sharpe on "
        "the full backtest views (stored artifact); VaR: |breach rate - 5%|, LR_cc and pinball "
        "loss (FHS). Spearman correlations of model ranks (five models; lower is better except "
        "Sharpe, ranked descending).",
        "",
        _table(t["ranking"], digits=4),
        "",
        "`pinball x1e4` is the mean quantile loss times 10^4.",
        "",
        _table(t["ranking_correlation"], digits=2),
        "",
    ]
    n += 1
    lines += [f"## {n}. Charts", ""]
    for name in res.charts:
        lines.append(f"- [{name}]({name})")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- storage


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def write_var(res: VarResults, root: Path, report: str, prefix: str = "dev") -> tuple[Path, bool]:
    """Write once to ``root/var/dev-A<a>-B<b>-<predictions>``; a rerun must match."""
    a, b = res.cfgs
    pred_hash = frame_content_sha256(
        pd.DataFrame(
            [
                {"key": k, "hash": json.dumps(v["content_sha256"], sort_keys=True)}
                for k, v in sorted(res.provenance["predictions"].items())
            ]
        )
    )[:10]
    directory = root / "var" / f"{prefix}-A{a.config_hash()[:8]}-B{b.config_hash()[:8]}-{pred_hash}"
    content = {
        **{f"{k}.parquet": frame_content_sha256(v) for k, v in res.tables.items()},
        "report.md": _sha(report.encode()),
        **{k: _sha(v.encode()) for k, v in res.charts.items()},
    }
    if directory.exists():
        stored = json.loads((directory / "manifest.json").read_text())["content_sha256"]
        if stored != content:
            raise FileExistsError(f"{directory} exists with different content; remove it by hand")
        return directory, False
    directory.mkdir(parents=True)
    files = {}
    for k, v in res.tables.items():
        path = directory / f"{k}.parquet"
        _write_new(path, _parquet_bytes(v, index=False))
        files[path.name] = file_sha256(path)
    for name, text in {"report.md": report, **res.charts}.items():
        path = directory / name
        _write_new(path, text.encode())
        files[name] = file_sha256(path)
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "code": _git_state(),
        "environment": {
            "python": __import__("platform").python_version(),
            **{p: version(p) for p in PACKAGES},
        },
        "content_sha256": content,
        "files": files,
        **res.provenance,
    }
    _write_new(
        directory / "manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n").encode(),
    )
    return directory, True
