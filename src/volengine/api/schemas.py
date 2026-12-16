"""Pydantic response models. Units are stated in field descriptions (``docs/API.md`` 5).

Undefined values (NaN, infinity) are ``null``; statistical rows carry their
``status`` fields so a ``null`` can be interpreted. Dates are ISO ``YYYY-MM-DD``.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Experiment = Literal["A", "B"]
View = Literal["A", "B_on_A", "B"]
Role = Literal["primary", "secondary", "robustness"]
VarMethod = Literal["fhs", "normal", "hs"]

Period = Literal["development", "holdout"]

DEV_NOTE = "Development-period research results; not live forecasts, not holdout results."
HOLDOUT_NOTE = (
    "Holdout-period results from the single logged run of the frozen methodology "
    "(docs/HOLDOUT_LOG.md); a reserved historical holdout, not live forecasts."
)
PERIOD_NOTE = {"development": DEV_NOTE, "holdout": HOLDOUT_NOTE}


class Provenance(BaseModel):
    artifact: str | list[str] = Field(description="Artifact id(s) (directory names, not paths)")
    snapshot_id: str
    config_hash: dict[str, str] = Field(description="Config hash per experiment used")
    period: Period = "development"
    development_only: bool = True
    note: str = DEV_NOTE


class Paged(BaseModel):
    total: int
    returned: int
    offset: int
    limit: int
    next_offset: int | None


class Health(BaseModel):
    status: Literal["ok"]
    snapshot_id: str
    snapshot_date: str = Field(description="Last completed session of the snapshot (D_end)")
    development_end: dict[str, str]
    config_hash: dict[str, str]
    period: Period = "development"
    periods_available: list[Period]
    available: dict[str, bool]
    note: str = DEV_NOTE
    market_asset: str = Field(description="The strategy and headline asset (config strategy.asset)")
    demo: bool = Field(
        False, description="True only for the synthetic demonstration artifacts (docs/DEMO.md)"
    )


class ExperimentInfo(BaseModel):
    experiment: Experiment
    description: str
    config_hash: str
    snapshot_id: str
    first_session: str
    development_end: str
    holdout_start: str = Field(description="First holdout session H")
    holdout_served: bool = Field(description="Whether period=holdout is available")


class AssetInfo(BaseModel):
    model_config = ConfigDict(extra="allow")
    experiment: Experiment
    asset: str
    first_forecast_origin: date | None
    last_forecast_origin: date | None
    forecast_origins: int


class ModelInfo(BaseModel):
    model: str
    role: Role
    experiments: list[Experiment]
    used_in_strategy_and_var: bool = Field(description="Primary models only (frozen R0, 7.4)")


class ForecastRow(BaseModel):
    origin: date = Field(description="Forecast origin t (available after 16:15 ET on t)")
    model: str
    role: Role
    variance_annualised: float | None = Field(
        description="V_t: annualised variance of daily log returns over t+1..t+5 (decimal)"
    )
    volatility_annualised: float | None = Field(description="sqrt(V_t), decimal")
    target_end_date: date | None = None
    realised_variance_annualised: float | None = Field(
        None, description="RVar_t = (252/5) sum r^2 over t+1..t+5; null if not available"
    )
    realised_volatility_annualised: float | None = None
    target_status: str | None = None


class Forecasts(Paged):
    experiment: Experiment
    asset: str
    items: list[ForecastRow]
    provenance: Provenance


class AsOfForecast(BaseModel):
    model: str
    role: Role
    requested_date: date
    origin: date = Field(description="Most recent stored origin <= requested_date")
    sessions_since_origin: int = Field(description="SPY sessions after origin up to the date")
    available_after: str = Field(description="When the stored forecast became available")
    horizon_sessions: int = Field(description="Forecast window t+1..t+5 (sessions)")
    target_window_end: date | None
    variance_annualised: float
    volatility_annualised: float
    artifact: str


class AsOf(BaseModel):
    experiment: Experiment
    asset: str
    requested_date: date
    semantics: str = (
        "For each model, the stored forecast with the largest origin t <= requested_date; "
        "a forecast for origin t became available after 16:15 ET on t. Never a later forecast."
    )
    items: list[AsOfForecast]
    provenance: Provenance


class Row(BaseModel):
    """A stored table row; columns as in the artifact (see docs/API.md for units)."""

    model_config = ConfigDict(extra="allow")


class Metrics(BaseModel):
    view: View
    role: Role
    asset: str | None
    metrics: list[Row] = Field(description="QLIKE, MSE (variance), RMSE/MAE (volatility)")
    dm: list[Row] = Field(description="Diebold-Mariano; EWC primary, bartlett_hln legacy")
    mz: list[Row] = Field(description="Mincer-Zarnowitz; Wald p-values exploratory")
    notes: list[str]
    provenance: Provenance


class BacktestSummary(BaseModel):
    view: View
    stats: list[Row] = Field(description="Net and gross statistics; decimals, 252/year")
    bootstrap: list[Row] = Field(description="S6 95% percentile intervals vs buy-and-hold")
    windows: list[Row] = Field(description="Crisis and recovery windows")
    notes: list[str]
    provenance: Provenance
    strategy: dict | None = Field(
        None, description="Frozen strategy settings of the view's experiment (artifact manifest)"
    )


class ReturnRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    series: str
    date: date
    weight: float | None = Field(description="Held SPY weight h_s, fraction of NAV")
    net_return: float | None = Field(description="Net simple return N_s")
    gross_return: float | None
    nav: float | None = Field(description="Net NAV, starting at 1")
    drawdown: float | None = Field(description="1 - NAV / running max (incl. start)")
    turnover: float | None = Field(description="|h_{s+1} - d_s|, fraction of NAV")
    cost: float | None = Field(description="Transaction cost, fraction of previous NAV")
    rolling_vol_66: float | None = Field(description="Annualised 66-session realised vol")


class BacktestReturns(Paged):
    view: View
    items: list[ReturnRow]
    provenance: Provenance


class VarRow(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    method: VarMethod
    origin: date = Field(description="VaR formed after 16:15 ET on origin")
    target: date = Field(description="Session whose return is forecast (t+1)")
    asset_return: float | None = Field(description="Simple return of the target session")
    var: float | None = Field(description="Positive loss threshold (fraction of value)")
    breach: bool = Field(description="asset_return < -var (strict)")
    sigma2_daily: float | None = Field(description="Daily variance (decimal); null for hs")
    q: float | None = Field(description="Residual quantile; -1.6449 for normal")
    n_residuals: int
    pinball: float | None


class VarSeries(Paged):
    view: View
    asset: str
    items: list[VarRow]
    provenance: Provenance


class Coverage(BaseModel):
    view: View
    method: VarMethod
    asset: str | None
    items: list[Row] = Field(
        description="T, breaches, rate, Kupiec/Christoffersen/cc statistics, p-values, statuses"
    )
    notes: list[str]
    provenance: Provenance
    conventions: dict | None = Field(
        None, description="VaR level, breach rule and test definitions (artifact manifest)"
    )


class Cuts(BaseModel):
    view: View
    method: VarMethod
    asset: str
    items: list[Row]
    provenance: Provenance


class ProvenanceReport(BaseModel):
    snapshot_id: str
    config_hash: dict[str, str]
    period: Period
    development_only: bool
    holdout_start: str
    artifacts: list[Row]
    missing: dict[str, str]
    demo: bool = False
    governance: dict | None = Field(
        None, description="Tags, commits and environment of the real research run, if loaded"
    )


class ForecastCoverage(BaseModel):
    view: View
    coverage: list[Row] = Field(description="Stored forecasts, evaluable origins, gaps by cause")
    exclusions: list[Row] = Field(description="Target rows excluded from scoring, by cause")
    notes: list[str]
    provenance: Provenance


class BacktestSensitivity(BaseModel):
    view: View
    grid: list[Row] = Field(description="7.6 sensitivity grid; development period only")
    financing: list[Row] = Field(description="Statistics under publication-lagged financing")
    notes: list[str]
    provenance: Provenance


class Integrity(BaseModel):
    period: Period
    ok: bool
    files_checked: int
    mismatches: int
    snapshot_problems: int
    artifacts: list[Row]


class Finding(BaseModel):
    headline: str
    detail: str


class FindingsReport(BaseModel):
    period: str
    status: Literal["current", "stale"] = Field(
        description="stale: the loaded artifacts differ from those the text was checked against"
    )
    checked: str = Field(description="Date the text was checked against the artifacts")
    artifacts: dict[str, str] = Field(description="Artifact ids the text was checked against")
    mismatched: dict[str, dict[str, str | None]]
    items: list[Finding] = Field(description="Empty when stale")
    note: str


class ErrorBody(BaseModel):
    detail: str
    allowed: list[str] | None = None
    artifact: str | None = None
