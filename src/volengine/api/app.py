"""Read-only FastAPI application over the stored research artifacts (``docs/API.md``).

No request trains a model, regenerates a forecast, downloads data or runs an
experiment. The API package imports no model-fitting module.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from volengine.api import dashboard, findings
from volengine.api import schemas as S
from volengine.api.artifacts import (
    PRIMARY_MODELS,
    ArtifactError,
    ArtifactSet,
    discover,
    verify_all,
)
from volengine.api.data import (
    STRATEGY_SERIES,
    BadRequest,
    NotFound,
    ResearchData,
    clean,
    paginate,
    records,
)
from volengine.config import load_config
from volengine.demo import is_synthetic

log = logging.getLogger(__name__)

LIMIT_DEFAULT, LIMIT_MAX = 10_000, 50_000
Limit = Query(LIMIT_DEFAULT, ge=1, le=LIMIT_MAX, description="Maximum rows returned")
Offset = Query(0, ge=0, description="Rows to skip")

METRIC_NOTES = [
    "QLIKE and variance MSE rank models (E1); RMSE on volatility is reported but not ranked.",
    "Diebold-Mariano: EWC (method 'ewc') is primary; 'bartlett_hln' is the legacy comparison.",
    "Mincer-Zarnowitz Wald p-values are exploratory (amended 2026-12-11).",
]
BACKTEST_NOTES = [
    "Constant-exposure benchmarks use each strategy's mean weight, known only ex post.",
]
# A recorded finding about the real development run: never shown for the holdout or the demo.
BACKTEST_DEV_FINDING = (
    "In the development period, strategies had lower volatility and drawdowns but lower "
    "CAGR than their constant exposure (docs/BACKTESTING.md 12.2)."
)


def sharpe_note(bootstrap: pd.DataFrame) -> str:
    """State what the stored paired Sharpe intervals show, per period and view.

    Built from the bootstrap rows themselves so the sentence can never contradict them; it
    reads stored interval bounds and computes nothing.
    """
    rows = bootstrap.dropna(subset=["diff_lo", "diff_hi"])
    below = sorted(rows.loc[rows["diff_hi"] < 0, "series"])
    above = sorted(rows.loc[rows["diff_lo"] > 0, "series"])
    if not below and not above:
        return (
            "No Sharpe difference from buy-and-hold is statistically significant: every paired "
            "95% interval for the difference contains zero."
        )
    parts = []
    if below:
        parts.append(
            f"lies entirely below zero for {', '.join(below)} (Sharpe lower than buy-and-hold)"
        )
    if above:
        parts.append(
            f"lies entirely above zero for {', '.join(above)} (Sharpe higher than buy-and-hold)"
        )
    rest = sorted(set(rows["series"]) - set(below) - set(above))
    tail = f"; it contains zero for {', '.join(rest)}" if rest else ""
    return f"The paired 95% interval for the Sharpe difference {' and '.join(parts)}{tail}."


FORECAST_COVERAGE_NOTES = [
    "forecasts: stored forecasts; evaluable: origins with a realised five-session target.",
    "Model comparisons use common origins only: rows where every compared model has a "
    "forecast and the target is observed.",
]
SENSITIVITY_NOTES = [
    "The 7.6 grid is defined on the development period and is never used to choose "
    "parameters (docs/BACKTESTING.md 8); the holdout run does not recompute it.",
    "Lag 0 is not executable (the forecast exists only after the close); it is a "
    "diagnostic sensitivity, not a strategy.",
    "Publication-lagged financing uses the cash rate from two sessions earlier; everything "
    "else is unchanged.",
]


def var_conventions(manifest: dict) -> dict:
    """The stored VaR conventions (level, breach rule, tests), copied from the manifest."""
    keys = ("alpha", "normal_quantile", "residual_window", "tests", "variance_scaling")
    return {k: manifest[k] for k in keys if k in manifest}


COVERAGE_NOTES = [
    "Failure to reject a coverage hypothesis is not evidence of correct calibration.",
    "p-values use asymptotic chi-squared references; status explains every null.",
    "Conditional coverage LR_cc = LR_pof + LR_ind, chi2(2).",
]


def create_app(artifacts: ArtifactSet, holdout: ArtifactSet | None = None) -> FastAPI:
    """The API over one development artifact set and, optionally, the holdout set.

    Every endpoint takes ``period`` (default ``development``, the milestone 8 behaviour);
    ``period=holdout`` is served only when the holdout artifacts were found and verified.
    """
    if artifacts.period != "development":
        raise ArtifactError("the first artifact set must be the development period")
    if holdout is not None and holdout.period != "holdout":
        raise ArtifactError("the second artifact set must be the holdout period")
    sets = {"development": (artifacts, ResearchData(artifacts))}
    if holdout is not None:
        sets["holdout"] = (holdout, ResearchData(holdout))
    # Synthetic demonstration artifacts are recognised from their snapshot, never from a flag,
    # and the two periods must agree (docs/DEMO.md).
    demo = is_synthetic(artifacts.snapshot.manifest)
    if holdout is not None and is_synthetic(holdout.snapshot.manifest) != demo:
        raise ArtifactError("development and holdout artifacts disagree on synthetic data")
    integrity: dict[str, dict] = {}
    app = FastAPI(
        title="Volatility research API",
        description=(
            "Read-only access to stored research artifacts. Every endpoint takes "
            "`period=development` (default) or `period=holdout` (the single logged holdout "
            "run, if available). Not a live forecasting or trading service."
        ),
        version="0.2.0",
    )
    # Transport compression only (JSON and static assets); response bodies are unchanged.
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.state.data = sets["development"][1]
    app.state.periods = sets

    def pick(period: str) -> tuple[ArtifactSet, ResearchData]:
        if period not in sets:
            raise NotFound(f"period {period!r} is not available", list(sets))
        return sets[period]

    # ------------------------------------------------------------------ errors

    @app.exception_handler(NotFound)
    async def _nf(_: Request, exc: NotFound):
        return JSONResponse(status_code=404, content={"detail": str(exc), "allowed": exc.allowed})

    @app.exception_handler(BadRequest)
    async def _br(_: Request, exc: BadRequest):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ArtifactError)
    async def _ae(_: Request, exc: ArtifactError):
        return JSONResponse(status_code=503, content={"detail": str(exc), "artifact": exc.artifact})

    @app.exception_handler(Exception)
    async def _other(_: Request, exc: Exception):  # pragma: no cover - defensive
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    # ------------------------------------------------------------------ helpers

    def prov(a: ArtifactSet, artifact, experiments=("A", "B")) -> S.Provenance:
        return S.Provenance(
            artifact=artifact,
            snapshot_id=a.snapshot_id,
            config_hash={e: a.config_hash(e) for e in experiments},
            period=a.period,
            development_only=a.period == "development",
            note=S.PERIOD_NOTE[a.period],
        )

    def view_experiments(view: str) -> tuple[str, ...]:
        return ("A",) if view == "A" else ("B",) if view == "B" else ("A", "B")

    # ------------------------------------------------------------------ status

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/dashboard")

    @app.get("/health", response_model=S.Health, tags=["status"])
    def health(period: S.Period = "development"):
        a, data = pick(period)
        return S.Health(
            status="ok",
            snapshot_id=a.snapshot_id,
            snapshot_date=a.snapshot.manifest["dates"]["d_end"],
            development_end={e: str(data.development_end(e).date()) for e in ("A", "B")},
            config_hash={e: a.config_hash(e) for e in ("A", "B")},
            period=a.period,
            periods_available=list(sets),
            note=S.PERIOD_NOTE[a.period],
            market_asset=a.cfgs["A"].strategy.asset,
            demo=demo,
            available={
                "predictions": True,
                "evaluation": a.evaluation is not None,
                "robustness_evaluation": bool(a.robustness),
                "backtest": a.backtest is not None,
                "var": a.var is not None,
            },
        )

    @app.get("/experiments", response_model=list[S.ExperimentInfo], tags=["status"])
    def experiments(period: S.Period = "development"):
        a, data = pick(period)
        out = []
        for e in ("A", "B"):
            d = data.dates[e]
            out.append(
                S.ExperimentInfo(
                    experiment=e,
                    description=a.cfgs[e].description,
                    config_hash=a.config_hash(e),
                    snapshot_id=a.snapshot_id,
                    first_session=d["first_session"],
                    development_end=d["last_session"],
                    holdout_start=d["holdout_start"],
                    holdout_served="holdout" in sets,
                )
            )
        return out

    @app.get("/assets", response_model=list[S.AssetInfo], tags=["status"])
    def assets(period: S.Period = "development"):
        _a, data = pick(period)
        return records(data.assets())

    @app.get("/models", response_model=list[S.ModelInfo], tags=["status"])
    def models(period: S.Period = "development"):
        a, _data = pick(period)
        out = []
        for m, role in sorted(a.roles.items(), key=lambda kv: (S_ROLE[kv[1]], kv[0])):
            exps = [e for e in ("A", "B") if m in a.predictions[e]]
            out.append(
                S.ModelInfo(
                    model=m,
                    role=role,
                    experiments=exps,
                    used_in_strategy_and_var=m in PRIMARY_MODELS,
                )
            )
        return out

    @app.get("/findings", response_model=S.FindingsReport, tags=["status"])
    def get_findings(period: S.Period = "development"):
        a, _data = pick(period)
        if demo:  # the research narrative is never served beside synthetic artifacts
            raise NotFound("no research findings are served with the synthetic demonstration", [])
        return findings.resolve(findings.ALL[period], findings.loaded_ids(a))

    @app.get("/provenance", response_model=S.ProvenanceReport, tags=["status"])
    def provenance(period: S.Period = "development"):
        a, data = pick(period)
        held = findings.loaded_ids(sets["holdout"][0]) if "holdout" in sets else None
        return {
            **data.provenance(),
            "demo": demo,
            "governance": None if demo else findings.governance(a.snapshot_id, held),
        }

    @app.get("/provenance/integrity", response_model=S.Integrity, tags=["status"])
    def provenance_integrity(period: S.Period = "development"):
        """Recompute every listed file hash of this period's artifacts (cached per process)."""
        a, _data = pick(period)
        if period not in integrity:
            integrity[period] = verify_all(a)
        return {"period": period, **integrity[period]}

    # ------------------------------------------------------------------ forecasts

    @app.get("/forecasts/{asset}", response_model=S.Forecasts, tags=["forecasts"])
    def forecasts(
        asset: str,
        experiment: S.Experiment = "A",
        model: Annotated[list[str] | None, Query()] = None,
        role: S.Role = "primary",
        start: date | None = None,
        end: date | None = None,
        limit: int = Limit,
        offset: int = Offset,
        period: S.Period = "development",
    ):
        a, data = pick(period)
        asset = data.asset(asset)
        ms = data.models_for(role, model, experiment)
        page = paginate(data.forecasts(experiment, asset, ms, start, end), offset, limit)
        return S.Forecasts(
            experiment=experiment,
            asset=asset,
            total=page.total,
            returned=len(page.frame),
            offset=offset,
            limit=limit,
            next_offset=page.next_offset,
            items=records(page.frame),
            provenance=prov(
                a,
                [a.predictions[experiment][m].artifact_id for m in ms]
                + [a.features[experiment].artifact_id],
                (experiment,),
            ),
        )

    @app.get("/forecasts/{asset}/as_of", response_model=S.AsOf, tags=["forecasts"])
    def as_of(
        asset: str,
        on: Annotated[
            date, Query(alias="date", description="Historical date (YYYY-MM-DD), end of day NY")
        ],
        experiment: S.Experiment = "A",
        model: Annotated[list[str] | None, Query()] = None,
        role: S.Role = "primary",
        period: S.Period = "development",
    ):
        a, data = pick(period)
        asset = data.asset(asset)
        ms = data.models_for(role, model, experiment)
        items = data.as_of(experiment, asset, ms, on)
        return S.AsOf(
            experiment=experiment,
            asset=asset,
            requested_date=on,
            items=[{k: clean(v) for k, v in it.items()} for it in items],
            provenance=prov(a, [it["artifact"] for it in items], (experiment,)),
        )

    # ------------------------------------------------------------------ evaluation

    @app.get("/models/metrics", response_model=S.Metrics, tags=["evaluation"])
    def metrics(
        view: S.View = "A",
        role: S.Role = "primary",
        asset: str | None = None,
        period: S.Period = "development",
    ):
        a, data = pick(period)
        if asset is not None and asset != "all":
            asset = data.asset(asset)
        tables = data.metrics(view, role, asset)
        ids = (
            [x.artifact_id for x in a.robustness]
            if role == "robustness"
            else [a.require("evaluation").artifact_id]
        )
        notes = list(METRIC_NOTES)
        if role == "robustness":
            notes.append(
                "Robustness rows come from separate evaluation artifacts, each with its own "
                "common origins; is_reference marks primary models on those same origins."
            )
        return S.Metrics(
            view=view,
            role=role,
            asset=asset,
            metrics=records(tables["metrics"]),
            dm=records(tables["dm"]),
            mz=records(tables["mz"]),
            notes=notes,
            provenance=prov(a, ids, view_experiments(view)),
        )

    @app.get("/models/coverage", response_model=S.ForecastCoverage, tags=["evaluation"])
    def model_coverage(view: S.View = "A", period: S.Period = "development"):
        a, data = pick(period)
        t = data.coverage(view)
        notes = list(FORECAST_COVERAGE_NOTES)
        if view == "B_on_A":
            notes.append(
                "B on A scores experiment B's forecasts on A's origins; coverage is "
                "stored per experiment (see views A and B)."
            )
        return S.ForecastCoverage(
            view=view,
            coverage=records(t["coverage"]),
            exclusions=records(t["exclusions"]),
            notes=notes,
            provenance=prov(a, a.require("evaluation").artifact_id, view_experiments(view)),
        )

    # ------------------------------------------------------------------ backtest

    @app.get("/backtest/summary", response_model=S.BacktestSummary, tags=["backtest"])
    def backtest_summary(view: S.View = "A", period: S.Period = "development"):
        a, data = pick(period)
        t = data.backtest_summary(view)
        return S.BacktestSummary(
            view=view,
            stats=records(t["stats"]),
            bootstrap=records(t["bootstrap"]),
            windows=records(t["windows"]),
            notes=[
                sharpe_note(t["bootstrap"]),
                *BACKTEST_NOTES,
                *([BACKTEST_DEV_FINDING] if period == "development" and not demo else []),
            ],
            provenance=prov(a, a.require("backtest").artifact_id, view_experiments(view)),
            strategy=a.require("backtest").manifest.get("strategy", {}).get(view[0]),
        )

    @app.get("/backtest/sensitivity", response_model=S.BacktestSensitivity, tags=["backtest"])
    def backtest_sensitivity(view: S.View = "A", period: S.Period = "development"):
        a, data = pick(period)
        t = data.backtest_sensitivity(view)
        return S.BacktestSensitivity(
            view=view,
            grid=records(t["grid"].drop(columns=["view"])),
            financing=records(t["financing"].drop(columns=["view"])),
            notes=SENSITIVITY_NOTES,
            provenance=prov(a, a.require("backtest").artifact_id, view_experiments(view)),
        )

    @app.get("/backtest/returns", response_model=S.BacktestReturns, tags=["backtest"])
    def backtest_returns(
        view: S.View = "A",
        series: Annotated[list[str] | None, Query()] = None,
        start: date | None = None,
        end: date | None = None,
        limit: int = Limit,
        offset: int = Offset,
        period: S.Period = "development",
    ):
        a, data = pick(period)
        names = series or [*PRIMARY_MODELS, "buy_hold"]
        frame = data.backtest_returns(view, names, start, end)
        page = paginate(frame, offset, limit)
        return S.BacktestReturns(
            view=view,
            total=page.total,
            returned=len(page.frame),
            offset=offset,
            limit=limit,
            next_offset=page.next_offset,
            items=records(page.frame.drop(columns=["view"], errors="ignore")),
            provenance=prov(a, a.require("backtest").artifact_id, view_experiments(view)),
        )

    # ------------------------------------------------------------------ risk

    @app.get("/risk/var/coverage", response_model=S.Coverage, tags=["risk"])
    def var_coverage(
        view: S.View = "A",
        asset: str | None = None,
        method: S.VarMethod = "fhs",
        role: S.Role = "primary",
        period: S.Period = "development",
    ):
        a, data = pick(period)
        asset = data.asset(asset) if asset else None
        frame = data.var_coverage(view, asset, method, data.var_models(role))
        return S.Coverage(
            view=view,
            method=method,
            asset=asset,
            items=records(frame),
            notes=COVERAGE_NOTES,
            provenance=prov(a, a.require("var").artifact_id, view_experiments(view)),
            conventions=var_conventions(a.require("var").manifest),
        )

    @app.get("/risk/var/cuts", response_model=S.Cuts, tags=["risk"])
    def var_cuts(
        asset: str | None = Query(None, description="Ticker; defaults to the market asset (SPY)"),
        view: S.View = "B",
        method: S.VarMethod = "fhs",
        role: S.Role = "primary",
        period: S.Period = "development",
    ):
        a, data = pick(period)
        asset = data.asset(asset or a.cfgs["A"].strategy.asset)
        frame = data.var_cuts(view, asset, method, data.var_models(role))
        return S.Cuts(
            view=view,
            method=method,
            asset=asset,
            items=records(frame),
            provenance=prov(a, a.require("var").artifact_id, view_experiments(view)),
        )

    @app.get("/risk/var/{asset}", response_model=S.VarSeries, tags=["risk"])
    def var_series(
        asset: str,
        view: S.View = "A",
        model: Annotated[list[str] | None, Query()] = None,
        method: S.VarMethod = "fhs",
        role: S.Role = "primary",
        start: date | None = None,
        end: date | None = None,
        limit: int = Limit,
        offset: int = Offset,
        period: S.Period = "development",
    ):
        a, data = pick(period)
        asset = data.asset(asset)
        allowed = data.var_models(role)
        ms = model or allowed
        for m in ms:
            if m not in allowed:
                if m in a.roles or m == "garch_5d":
                    raise BadRequest(f"model {m} is not in the VaR set for role={role}")
                raise NotFound(f"unknown model {m!r}", allowed)
        frame = data.var_series(view, asset, ms, method, start, end)
        page = paginate(frame, offset, limit)
        return S.VarSeries(
            view=view,
            asset=asset,
            total=page.total,
            returned=len(page.frame),
            offset=offset,
            limit=limit,
            next_offset=page.next_offset,
            items=records(page.frame),
            provenance=prov(a, a.require("var").artifact_id, view_experiments(view)),
        )

    # ------------------------------------------------------------------ presentation

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dash():
        return HTMLResponse(dashboard.page())

    @app.get("/dashboard/legacy", response_class=HTMLResponse, include_in_schema=False)
    def dash_legacy():
        return HTMLResponse(dashboard.legacy_page())

    @app.get("/dashboard/legacy/{name}", include_in_schema=False)
    def dash_legacy_static(name: str):
        body, media = dashboard.legacy(name)
        return Response(content=body, media_type=media)

    @app.get("/dashboard/assets/{path:path}", include_in_schema=False)
    def dash_asset(path: str):
        body, media = dashboard.asset(path)
        return Response(content=body, media_type=media, headers={"Cache-Control": "no-cache"})

    @app.get("/dashboard/{name}", response_class=HTMLResponse, include_in_schema=False)
    def dash_view(name: str):
        return HTMLResponse(dashboard.view(name))

    @app.get("/charts/{name}.svg", tags=["presentation"])
    def chart(
        name: str,
        experiment: S.Experiment = "A",
        view: S.View = "A",
        asset: str | None = Query(None, description="Ticker; defaults to the market asset (SPY)"),
        model: str = "garch",
        role: S.Role = "primary",
        method: S.VarMethod = "fhs",
        period: S.Period = "development",
    ):
        _a, data = pick(period)
        asset = asset or _a.cfgs["A"].strategy.asset
        svg = dashboard.chart(data, name, experiment, view, asset, model, role, method)
        return Response(content=svg, media_type="image/svg+xml")

    return app


S_ROLE = {"primary": 0, "secondary": 1, "robustness": 2}


def create_app_from_configs(config_a: str | Path, config_b: str | Path) -> FastAPI:
    """Development artifacts are required. Holdout artifacts are served when their feature
    sets exist; if they exist but fail verification, start-up fails rather than hiding them."""
    cfg_a, cfg_b = load_config(config_a), load_config(config_b)
    holdout = None
    root = Path(cfg_a.paths.artifacts_dir) / "features"
    if (root / f"A-{cfg_a.config_hash()[:12]}-holdout").is_dir():
        holdout = discover(cfg_a, cfg_b, period="holdout")
    else:
        log.info("no holdout artifacts found; serving the development period only")
    return create_app(discover(cfg_a, cfg_b), holdout)


__all__ = ["STRATEGY_SERIES", "create_app", "create_app_from_configs"]
