"""Raw data retrieval. The only module that touches the network.

Each fetch returns a :class:`RawSeries`: the frame exactly as the source gave it,
plus the provenance needed for the snapshot manifest. Nothing is cleaned here.

Network access is injected (``history`` / ``read_url`` arguments) so that tests
exercise this module with fakes and never open a socket.
"""

from __future__ import annotations

import io
import logging
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Any, Literal

import pandas as pd

from volengine.config import DataConfig

log = logging.getLogger(__name__)

SeriesKind = Literal["etf", "vix", "tbill"]

VIX_NAME = "VIX"

# Unadjusted OHLC plus an explicit adjusted close and the corporate-action
# columns. ``auto_adjust=True`` would overwrite OHLC and hide the adjustment.
YF_REQUEST: dict[str, Any] = {
    "period": "max",
    "interval": "1d",
    "auto_adjust": False,
    "actions": True,
}
YF_REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


class DownloadError(RuntimeError):
    """A source returned nothing usable."""


@dataclass(frozen=True)
class RawSeries:
    """One downloaded series with its provenance."""

    name: str  # file-safe identifier, e.g. "SPY", "VIX", "DTB3"
    kind: SeriesKind
    source: str  # "yfinance" or "fred"
    symbol: str  # the identifier sent to the source, e.g. "^VIX"
    request: dict[str, Any]
    downloaded_utc: datetime
    client: str  # library and version, or "urllib"
    frame: pd.DataFrame
    original: bytes | None = None  # the source's own bytes, when it has a file form


def series_names(data: DataConfig) -> dict[str, SeriesKind]:
    """Every series a snapshot must contain, mapped to its kind."""
    names: dict[str, SeriesKind] = dict.fromkeys(data.tickers, "etf")
    names[VIX_NAME] = "vix"
    names[data.tbill_series] = "tbill"
    return names


def _yf_history(symbol: str) -> pd.DataFrame:
    import yfinance as yf  # imported here so offline code paths never load it

    return yf.Ticker(symbol).history(**YF_REQUEST)


def fetch_yfinance(
    symbol: str,
    *,
    name: str,
    kind: SeriesKind,
    history: Callable[[str], pd.DataFrame] = _yf_history,
    attempts: int = 3,
    pause_seconds: float = 2.0,
) -> RawSeries:
    """Download the full daily history of one Yahoo Finance symbol.

    Yahoo sometimes answers with an empty frame under load, so an empty or
    malformed answer is retried before giving up. A failure is never papered
    over: after the last attempt this raises :class:`DownloadError`.
    """
    last_problem = "no attempt made"
    for attempt in range(1, attempts + 1):
        try:
            frame = history(symbol)
        except Exception as exc:  # yfinance raises many unrelated exception types
            last_problem = f"{type(exc).__name__}: {exc}"
        else:
            missing = [c for c in YF_REQUIRED_COLUMNS if c not in frame.columns]
            if frame.empty:
                last_problem = "empty frame"
            elif missing:
                last_problem = f"missing columns {missing}"
            else:
                return RawSeries(
                    name=name,
                    kind=kind,
                    source="yfinance",
                    symbol=symbol,
                    request=dict(YF_REQUEST),
                    downloaded_utc=datetime.now(UTC),
                    client=f"yfinance {version('yfinance')}",
                    frame=frame,
                )
        log.warning("yfinance %s attempt %d/%d failed: %s", symbol, attempt, attempts, last_problem)
        if attempt < attempts:
            time.sleep(pause_seconds)
    raise DownloadError(f"yfinance returned nothing usable for {symbol}: {last_problem}")


def parse_fred_csv(content: bytes, series_id: str) -> pd.DataFrame:
    """Parse a FRED ``fredgraph.csv`` download.

    FRED leaves the value blank (historically ``.``) on days with no
    observation. Those become NaN; they are not dropped and not filled.
    """
    frame = pd.read_csv(io.BytesIO(content), na_values=["."])
    if list(frame.columns) != ["observation_date", series_id]:
        raise DownloadError(f"unexpected FRED columns for {series_id}: {list(frame.columns)}")
    frame["observation_date"] = pd.to_datetime(frame["observation_date"], format="%Y-%m-%d")
    frame[series_id] = frame[series_id].astype(float)
    frame = frame.set_index("observation_date")
    if frame.empty:
        raise DownloadError(f"FRED returned no rows for {series_id}")
    return frame


def _read_url(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:  # fixed https URL
        return response.read()


def fetch_fred(
    series_id: str,
    *,
    read_url: Callable[[str], bytes] = _read_url,
) -> RawSeries:
    """Download one FRED series as CSV, keeping the original bytes."""
    url = FRED_CSV_URL.format(series_id=series_id)
    try:
        content = read_url(url)
    except OSError as exc:
        raise DownloadError(f"FRED download failed for {series_id}: {exc}") from exc
    return RawSeries(
        name=series_id,
        kind="tbill",
        source="fred",
        symbol=series_id,
        request={"url": url},
        downloaded_utc=datetime.now(UTC),
        client="urllib",
        frame=parse_fred_csv(content, series_id),
        original=content,
    )


def fetch_all(
    data: DataConfig,
    *,
    history: Callable[[str], pd.DataFrame] = _yf_history,
    read_url: Callable[[str], bytes] = _read_url,
) -> dict[str, RawSeries]:
    """Download every series named in the config. Fails if any one fails."""
    raw: dict[str, RawSeries] = {}
    for ticker in data.tickers:
        log.info("downloading %s from yfinance", ticker)
        raw[ticker] = fetch_yfinance(ticker, name=ticker, kind="etf", history=history)
    log.info("downloading %s from yfinance", data.vix_ticker)
    raw[VIX_NAME] = fetch_yfinance(data.vix_ticker, name=VIX_NAME, kind="vix", history=history)
    log.info("downloading %s from FRED", data.tbill_series)
    raw[data.tbill_series] = fetch_fred(data.tbill_series, read_url=read_url)
    return raw
