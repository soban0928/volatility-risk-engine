"""Synthetic demonstration (docs/DEMO.md): generation, labelling and the CLI entry point.

The full build runs the research pipeline for several minutes, so it is exercised by the
release checks (docs/RELEASE.md), not here. These tests cover what must hold for every build:
determinism, independence from market data, internal consistency of the bars, the synthetic
label, and that the CLI builds once and serves.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml

from volengine import cli, demo

REAL_UNIVERSE = {
    "SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC",
    "^VIX", "DTB3",
}  # fmt: skip


@pytest.fixture(scope="module")
def frames():
    return demo.simulate()


def test_simulation_is_deterministic(frames):
    again = demo.simulate()
    assert frames.keys() == again.keys()
    for name in frames:
        assert frames[name].equals(again[name]), name
    other = demo.simulate(seed=demo.SEED + 1)
    assert not other[demo.MARKET].equals(frames[demo.MARKET])


def test_instruments_are_fictitious(frames):
    names = set(frames)
    assert names == {*demo.TICKERS, demo.VOL_INDEX, demo.RATE}
    assert names.isdisjoint(REAL_UNIVERSE)


def test_bars_are_internally_consistent(frames):
    for t in demo.TICKERS:
        f = frames[t]
        assert f.index.is_monotonic_increasing and not f.index.has_duplicates
        assert (f[["Open", "High", "Low", "Close"]] > 0).all().all(), t
        assert (f["High"] >= f[["Open", "Close"]].max(axis=1) - 1e-12).all(), t
        assert (f["Low"] <= f[["Open", "Close"]].min(axis=1) + 1e-12).all(), t
        assert (f["Adj Close"] == f["Close"]).all()


def test_market_volatility_is_plausible(frames):
    r = np.log(frames[demo.MARKET]["Close"]).diff().dropna()
    vol = r.std() * np.sqrt(252)
    assert 0.08 < vol < 0.35, vol
    # Volatility clusters: squared returns are autocorrelated, as in real markets.
    sq = r**2
    assert sq.autocorr(1) > 0.05


def test_demo_module_never_reads_market_data():
    """The generator imports no download client and reads no snapshot or raw data."""
    tree = ast.parse(Path(demo.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported |= {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
    assert not any("yfinance" in m or "requests" in m or "urllib" in m for m in imported)
    # From the data-source module only the container and the rate-file parser are used,
    # never a download function.
    sources = {m.rsplit(".", 1)[1] for m in imported if m.startswith("volengine.data.sources.")}
    assert sources <= {"RawSeries", "VIX_NAME", "parse_fred_csv"}
    text = Path(demo.__file__).read_text(encoding="utf-8")
    assert "load_snapshot" not in text and "read_raw" not in text


def test_is_synthetic_requires_every_series_to_be_synthetic():
    syn = {"source": demo.SOURCE}
    assert demo.is_synthetic({"raw": {"series": [syn, syn]}})
    assert not demo.is_synthetic({"raw": {"series": [syn, {"source": "yfinance"}]}})
    assert not demo.is_synthetic({"raw": {"series": []}})
    assert not demo.is_synthetic({})


def test_configs_are_labelled_and_write_only_under_the_root(tmp_path):
    paths = demo.write_configs(tmp_path, "snap")
    for e, p in paths.items():
        assert p.parent == tmp_path / "configs"
        text = p.read_text(encoding="utf-8")
        assert text.startswith(f"# {demo.MARKER}")
        raw = yaml.safe_load(text)
        assert raw["data"]["tickers"] == list(demo.TICKERS)
        assert raw["strategy"]["asset"] == demo.MARKET
        assert Path(raw["paths"]["artifacts_dir"]) == tmp_path / "artifacts"
        # The frozen strategy settings are those of the research configuration.
        research = yaml.safe_load(
            (demo.REPO / "configs" / f"experiment_{e.lower()}.yaml").read_text()
        )
        for k in ("target_vol", "max_leverage", "execution_lag", "cost_bps"):
            assert raw["strategy"][k] == research["strategy"][k]


def test_build_refuses_to_overwrite(tmp_path):
    (tmp_path / "artifacts").mkdir()
    with pytest.raises(FileExistsError):
        demo.build(tmp_path)


def test_cli_builds_once_then_serves(tmp_path, monkeypatch):
    built, served = [], []

    def fake_build(root, progress=None):
        built.append(root)
        (root / "artifacts").mkdir(parents=True)
        return demo.write_configs(root, "snap")

    monkeypatch.setattr(demo, "build", fake_build)
    monkeypatch.setattr(cli, "_cmd_serve", lambda args: served.append(args.config) or 0)
    root = tmp_path / "demo"
    assert cli.main(["demo", "--root", str(root), "--build-only"]) == 0
    assert built == [root.resolve()] and served == []
    assert cli.main(["demo", "--root", str(root), "--port", "8123"]) == 0
    assert len(built) == 1  # not rebuilt
    assert served == [[str(p) for p in demo.config_paths(root.resolve())]]
