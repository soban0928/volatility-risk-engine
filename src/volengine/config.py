"""Typed, immutable project configuration.

One YAML file per experiment is validated into a frozen :class:`Config`. Fields
have no defaults on purpose: every frozen assumption in ``docs/SPECIFICATION.md``
must be written out in the YAML, so nothing is decided silently in code.

The config hash is stamped on every artifact produced later, tying each result
to the exact settings that generated it.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]
UnitInterval = Annotated[float, Field(gt=0, lt=1)]
Fraction = Annotated[float, Field(gt=0, le=1)]


class ConfigError(ValueError):
    """Raised when a config file is missing, unreadable or invalid."""


class _Section(BaseModel):
    """Base for every config section: immutable, and unknown keys are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class DataConfig(_Section):
    tickers: tuple[str, ...] = Field(min_length=1)
    market_ticker: str
    cross_section_tickers: tuple[str, ...] = Field(min_length=2)
    vix_ticker: str
    tbill_series: str
    # Exactly one of the next two is set. ``start_date`` fixes the first session
    # (experiment B); ``window_years`` counts back from the snapshot date (experiment A).
    start_date: date | None
    window_years: PositiveInt | None
    holdout_years: PositiveInt
    outlier_abs_log_return: PositiveFloat
    # Identifier of the frozen data snapshot every stage reads. ``null`` until a
    # snapshot has been created; pinning it ties the config hash to the data.
    snapshot_id: str | None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.start_date is None) == (self.window_years is None):
            raise ValueError("exactly one of data.start_date and data.window_years must be set")
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("data.tickers contains duplicates")
        if len(set(self.cross_section_tickers)) != len(self.cross_section_tickers):
            raise ValueError("data.cross_section_tickers contains duplicates")
        if self.market_ticker not in self.tickers:
            raise ValueError("data.market_ticker must be one of data.tickers")
        missing = set(self.cross_section_tickers) - set(self.tickers)
        if missing:
            raise ValueError(f"data.cross_section_tickers not in data.tickers: {sorted(missing)}")
        if self.window_years is not None and self.window_years <= self.holdout_years:
            raise ValueError("data.window_years must exceed data.holdout_years")
        return self


class TargetConfig(_Section):
    horizon: PositiveInt
    annualisation: PositiveInt


class ValidationConfig(_Section):
    refit_every: PositiveInt
    min_train_rows: PositiveInt
    validation_tail: PositiveInt
    window: Literal["expanding", "rolling"]
    rolling_rows: PositiveInt

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.validation_tail >= self.min_train_rows:
            raise ValueError("validation.validation_tail must be below validation.min_train_rows")
        if self.rolling_rows < self.min_train_rows:
            raise ValueError("validation.rolling_rows must be at least validation.min_train_rows")
        return self


class XgbConfig(_Section):
    max_depth: tuple[PositiveInt, ...] = Field(min_length=1)
    min_child_weight: tuple[PositiveFloat, ...] = Field(min_length=1)
    learning_rate: tuple[Fraction, ...] = Field(min_length=1)
    subsample: Fraction
    colsample_bytree: Fraction
    max_rounds: PositiveInt
    early_stopping_rounds: PositiveInt
    reselect_every: PositiveInt


class ModelsConfig(_Section):
    ewma_lambda: UnitInterval
    ewma_init_rows: PositiveInt
    ewma_burn_in: PositiveInt
    garch_return_scale: PositiveFloat
    xgb: XgbConfig


class StrategyConfig(_Section):
    asset: str
    target_vol: PositiveFloat
    max_leverage: PositiveFloat
    execution_lag: NonNegativeInt
    cost_bps: NonNegativeFloat
    borrow_spread_bps: NonNegativeFloat
    day_count: PositiveInt


class VarConfig(_Section):
    level: UnitInterval
    min_history: PositiveInt
    hist_sim_window: PositiveInt


class BootstrapConfig(_Section):
    mean_block: PositiveInt
    n_resamples: PositiveInt


class PathsConfig(_Section):
    artifacts_dir: Path


class Config(_Section):
    experiment: Literal["A", "B"]
    description: str
    seed: NonNegativeInt
    data: DataConfig
    target: TargetConfig
    validation: ValidationConfig
    models: ModelsConfig
    strategy: StrategyConfig
    var: VarConfig
    bootstrap: BootstrapConfig
    paths: PathsConfig

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.strategy.asset not in self.data.tickers:
            raise ValueError("strategy.asset must be one of data.tickers")
        return self

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-compatible representation (dates and paths as strings)."""
        return self.model_dump(mode="json")

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON form.

        Depends only on the validated values, not on YAML formatting, comments or
        key order, so two files describing the same settings hash identically.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config file.

    Raises :class:`ConfigError` with a readable message for a missing file,
    malformed YAML, or any value that violates the schema.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc.strerror or exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config {path}:\n{exc}") from exc
