from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import fred_csv, yahoo_frame
from volengine.config import load_config
from volengine.data import sources
from volengine.data.sources import (
    DownloadError,
    fetch_all,
    fetch_fred,
    fetch_yfinance,
    parse_fred_csv,
    series_names,
)

GOOD = yahoo_frame(["2024-01-02", "2024-01-03"], [100.0, 101.0])


def test_request_asks_for_unadjusted_prices_with_actions():
    """auto_adjust=True would overwrite OHLC and hide the adjustment factor."""
    assert sources.YF_REQUEST["auto_adjust"] is False
    assert sources.YF_REQUEST["actions"] is True
    assert sources.YF_REQUEST["period"] == "max"
    assert sources.YF_REQUEST["interval"] == "1d"


def test_series_names_cover_every_configured_series(config_a_path):
    names = series_names(load_config(config_a_path).data)
    assert len(names) == 14
    assert names["SPY"] == "etf"
    assert names["XLC"] == "etf"
    assert names["VIX"] == "vix"
    assert names["DTB3"] == "tbill"


# --- yfinance ---------------------------------------------------------------------


def test_fetch_yfinance_returns_frame_untouched_with_provenance():
    result = fetch_yfinance("^VIX", name="VIX", kind="vix", history=lambda symbol: GOOD)
    assert result.frame is GOOD
    assert (result.name, result.kind, result.source, result.symbol) == (
        "VIX",
        "vix",
        "yfinance",
        "^VIX",
    )
    assert result.request == sources.YF_REQUEST
    assert result.client.startswith("yfinance ")
    assert result.downloaded_utc.tzinfo is not None
    assert result.original is None


def test_fetch_yfinance_passes_the_symbol_through():
    seen = []

    def history(symbol: str) -> pd.DataFrame:
        seen.append(symbol)
        return GOOD

    fetch_yfinance("SPY", name="SPY", kind="etf", history=history)
    assert seen == ["SPY"]


def test_fetch_yfinance_retries_an_empty_answer():
    answers = iter([pd.DataFrame(), GOOD])
    result = fetch_yfinance(
        "SPY", name="SPY", kind="etf", history=lambda s: next(answers), pause_seconds=0
    )
    assert result.frame is GOOD


@pytest.mark.parametrize(
    ("history", "message"),
    [
        (lambda s: pd.DataFrame(), "empty frame"),
        (lambda s: GOOD.drop(columns="Adj Close"), "Adj Close"),
        (lambda s: (_ for _ in ()).throw(RuntimeError("rate limited")), "rate limited"),
    ],
    ids=["empty", "missing-column", "exception"],
)
def test_fetch_yfinance_fails_loudly_after_retries(history, message):
    with pytest.raises(DownloadError, match=message):
        fetch_yfinance("SPY", name="SPY", kind="etf", history=history, attempts=2, pause_seconds=0)


# --- FRED -------------------------------------------------------------------------


def test_parse_fred_csv_keeps_blank_and_dot_as_nan():
    content = (
        b"observation_date,DTB3\n2024-01-02,1.11\n2024-01-03,\n2024-01-04,.\n2024-01-05,2.22\n"
    )
    frame = parse_fred_csv(content, "DTB3")
    assert list(frame.index) == list(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    )
    assert frame["DTB3"].tolist()[0] == 1.11
    assert frame["DTB3"].isna().tolist() == [False, True, True, False]
    assert len(frame) == 4  # blank days are kept, not dropped


@pytest.mark.parametrize(
    "content",
    [
        b"DATE,DTB3\n2024-01-02,1.11\n",
        b"observation_date,TB3MS\n2024-01-02,1.11\n",
        b"observation_date,DTB3\n",
    ],
    ids=["old-header", "wrong-series", "no-rows"],
)
def test_parse_fred_csv_rejects_unexpected_content(content):
    with pytest.raises(DownloadError):
        parse_fred_csv(content, "DTB3")


def test_fetch_fred_preserves_original_bytes_and_url():
    days = pd.bdate_range("2024-01-02", periods=3)
    content = fred_csv(days, [1.11, np.nan, 2.22])
    urls = []

    def read_url(url: str) -> bytes:
        urls.append(url)
        return content

    result = fetch_fred("DTB3", read_url=read_url)
    assert result.original == content
    assert urls == ["https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"]
    assert result.request == {"url": urls[0]}
    assert (result.source, result.kind, result.name) == ("fred", "tbill", "DTB3")
    assert result.frame["DTB3"].isna().tolist() == [False, True, False]


def test_fetch_fred_wraps_network_errors():
    def read_url(url: str) -> bytes:
        raise OSError("connection refused")

    with pytest.raises(DownloadError, match="connection refused"):
        fetch_fred("DTB3", read_url=read_url)


# --- fetch_all --------------------------------------------------------------------


def test_fetch_all_requests_every_series_exactly_once(config_a_path):
    data = load_config(config_a_path).data
    symbols = []

    def history(symbol: str) -> pd.DataFrame:
        symbols.append(symbol)
        return GOOD

    content = fred_csv(pd.bdate_range("2024-01-02", periods=2), [1.11, 2.22])
    raw = fetch_all(data, history=history, read_url=lambda url: content)
    assert symbols == [*data.tickers, "^VIX"]
    assert set(raw) == set(series_names(data))
    assert raw["VIX"].symbol == "^VIX"


def test_fetch_all_fails_if_any_series_fails(config_a_path):
    data = load_config(config_a_path).data

    def history(symbol: str) -> pd.DataFrame:
        return pd.DataFrame() if symbol == "XLC" else GOOD

    with pytest.raises(DownloadError, match="XLC"):
        fetch_all(data, history=history, read_url=lambda url: b"")


def test_default_network_functions_are_blocked_in_tests():
    """The autouse guard really stops the real network path."""
    with pytest.raises((AssertionError, DownloadError)):
        fetch_fred("DTB3")
