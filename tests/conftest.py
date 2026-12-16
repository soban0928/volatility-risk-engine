"""Shared fixtures. No test may touch the network: sockets are blocked below."""

from __future__ import annotations

import socket
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from volengine.config import Config, load_config
from volengine.data.sources import RawSeries, parse_fred_csv

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"

# The synthetic dataset spans these business days. "Downloaded" the next day, so
# the cutoff rule keeps every row.
SYNTH_START = "2010-01-04"
SYNTH_END = "2026-06-30"
SYNTH_DOWNLOADED = datetime(2026, 7, 1, 15, 0, tzinfo=UTC)
SYNTH_INCEPTION = {"XLRE": "2015-10-08", "XLC": "2018-06-19"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to open a network connection."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


# --- config fixtures --------------------------------------------------------------


@pytest.fixture
def config_a_path() -> Path:
    return CONFIG_DIR / "experiment_a.yaml"


@pytest.fixture
def config_b_path() -> Path:
    return CONFIG_DIR / "experiment_b.yaml"


@pytest.fixture
def raw_config_a(config_a_path: Path) -> dict[str, Any]:
    """Experiment A as a plain dict, for tests that mutate one value."""
    return yaml.safe_load(config_a_path.read_text(encoding="utf-8"))


@pytest.fixture
def write_config(tmp_path: Path) -> Callable[..., Path]:
    """Write a dict to a temporary YAML file and return its path."""

    def _write(raw: dict[str, Any], name: str = "config.yaml") -> Path:
        path = tmp_path / name
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return path

    return _write


@pytest.fixture
def tmp_configs(
    tmp_path: Path, config_a_path: Path, config_b_path: Path, write_config: Callable[..., Path]
) -> dict[str, Path]:
    """Copies of both experiment configs that write artifacts under ``tmp_path``.

    The snapshot pin is cleared so tests never depend on a real snapshot.
    """
    paths = {}
    for label, source in (("A", config_a_path), ("B", config_b_path)):
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        raw["paths"]["artifacts_dir"] = str(tmp_path / "artifacts")
        raw["data"]["snapshot_id"] = None
        paths[label] = write_config(raw, f"experiment_{label.lower()}.yaml")
    return paths


@pytest.fixture
def cfg_a(tmp_configs: dict[str, Path]) -> Config:
    return load_config(tmp_configs["A"])


@pytest.fixture
def cfg_b(tmp_configs: dict[str, Path]) -> Config:
    return load_config(tmp_configs["B"])


def pin_snapshot(path: Path, snapshot_id: str) -> Config:
    """Rewrite a temporary config with ``data.snapshot_id`` set, and load it."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["data"]["snapshot_id"] = snapshot_id
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


# --- synthetic market data --------------------------------------------------------


def yahoo_frame(
    dates: Sequence[str] | pd.DatetimeIndex,
    close: Sequence[float],
    *,
    adj_close: Sequence[float] | None = None,
    open_: Sequence[float] | None = None,
    high: Sequence[float] | None = None,
    low: Sequence[float] | None = None,
    volume: Sequence[float] | float = 1_000_000,
    dividends: Sequence[float] | float = 0.0,
    splits: Sequence[float] | float = 0.0,
    tz: str | None = "America/New_York",
    capital_gains: bool = True,
) -> pd.DataFrame:
    """A frame shaped like ``yfinance.Ticker.history(auto_adjust=False, actions=True)``.

    Bars are stamped at local midnight in ``tz``. Unless given, open equals the
    close and high/low sit 1% either side, so OHLC relationships are valid.
    """
    # Second resolution, as yfinance returns. Parquet cannot store seconds, so
    # this exercises the same round trip the real data goes through.
    index = pd.DatetimeIndex(pd.to_datetime(list(dates)), name="Date").as_unit("s")
    if tz is not None:
        index = index.tz_localize(tz)
    c = np.asarray(close, dtype=float)
    data = {
        "Open": c if open_ is None else np.asarray(open_, dtype=float),
        "High": c * 1.01 if high is None else np.asarray(high, dtype=float),
        "Low": c * 0.99 if low is None else np.asarray(low, dtype=float),
        "Close": c,
        "Adj Close": c if adj_close is None else np.asarray(adj_close, dtype=float),
        "Volume": volume,
        "Dividends": dividends,
        "Stock Splits": splits,
    }
    if capital_gains:
        data["Capital Gains"] = 0.0
    return pd.DataFrame(data, index=index)


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    """Weekdays between two dates: a stand-in trading calendar with no holidays."""
    return pd.bdate_range(start, end)


def calendar_of(dates: Sequence[str] | pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(dates))).as_unit("ns")


def fred_csv(dates: pd.DatetimeIndex, values: Sequence[float], series_id: str = "DTB3") -> bytes:
    """Bytes shaped like a FRED ``fredgraph.csv`` download; NaN becomes a blank."""
    lines = [f"observation_date,{series_id}"]
    for day, value in zip(dates, values, strict=True):
        lines.append(f"{day:%Y-%m-%d},{'' if np.isnan(value) else f'{value:.2f}'}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _random_walk(n: int, seed: int, start: float, daily_vol: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0.0002, daily_vol, n)))


def make_raw_set(cfg: Config) -> dict[str, RawSeries]:
    """A complete, clean synthetic raw dataset for the tickers in ``cfg``.

    Deterministic. XLRE and XLC start late, as the real ETFs do. VIX is stamped
    in Chicago time, as Yahoo does. The T-bill series has blank holidays.
    """
    days = sessions(SYNTH_START, SYNTH_END)
    raw: dict[str, RawSeries] = {}

    def series(name: str, kind: str, source: str, symbol: str, frame: pd.DataFrame, **kw: Any):
        return RawSeries(
            name=name,
            kind=kind,  # type: ignore[arg-type]
            source=source,
            symbol=symbol,
            request={"synthetic": True},
            downloaded_utc=SYNTH_DOWNLOADED,
            client="synthetic",
            frame=frame,
            **kw,
        )

    for seed, ticker in enumerate(cfg.data.tickers):
        own = days[days >= SYNTH_INCEPTION.get(ticker, SYNTH_START)]
        close = _random_walk(len(own), seed, 50.0 + seed, 0.01)
        raw[ticker] = series(ticker, "etf", "yfinance", ticker, yahoo_frame(own, close))

    vix = 12.0 + 8.0 * np.abs(np.sin(np.arange(len(days)) / 50.0))
    frame = yahoo_frame(days, vix, volume=0, tz="America/Chicago", capital_gains=False)
    raw["VIX"] = series("VIX", "vix", "yfinance", cfg.data.vix_ticker, frame)

    tbill_days = sessions("2009-12-01", SYNTH_END)
    rates = 1.0 + 2.0 * np.abs(np.sin(np.arange(len(tbill_days)) / 400.0))
    rates[::97] = np.nan  # scattered "bond-market holidays"
    content = fred_csv(tbill_days, rates, cfg.data.tbill_series)
    raw[cfg.data.tbill_series] = series(
        cfg.data.tbill_series,
        "tbill",
        "fred",
        cfg.data.tbill_series,
        parse_fred_csv(content, cfg.data.tbill_series),
        original=content,
    )
    return raw


@pytest.fixture
def raw_set(cfg_a: Config) -> dict[str, RawSeries]:
    return make_raw_set(cfg_a)
