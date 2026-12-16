"""Synthetic public demonstration (``docs/DEMO.md``).

Builds a complete, clearly labelled demonstration artifact set from **independently
generated synthetic prices**, then serves it with the same API and dashboard. Nothing
here reads, reconstructs, perturbs or resamples real market data: every series comes
from a seeded random process defined below.

The demonstration runs the research pipeline's own stages (features, walk-forward
forecasts, evaluation, robustness evaluations, backtest, VaR) on that synthetic snapshot,
so every stored table is internally consistent with the forecasts it was computed from.
It writes only under its own directory (default ``demo/``) and never touches
``artifacts/``, ``configs/`` or the holdout log. Artifact validation is unchanged: the
API verifies the demonstration artifacts exactly as it verifies the research artifacts.

Two settings differ from the frozen research configuration, to keep the build short:
a smaller XGBoost grid and fewer bootstrap resamples (``DEMO_OVERRIDES``). The
demonstration's "holdout" period is the last two synthetic years, built with the same
period logic but without the git tag gate, which governs only the real research run.
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from volengine.config import Config, load_config

log = logging.getLogger(__name__)

SEED = 20270101
# Fictitious instruments. None of these names is a listed security.
MARKET = "SYNM"
SECTORS = ("SYNA", "SYNB", "SYNC", "SYND")
TICKERS = (MARKET, *SECTORS)
VOL_INDEX = "SYNVOL"
RATE = "SYNRATE"
START, END = "2013-01-01", "2025-12-31"
DOWNLOADED = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)
SOURCE = "synthetic"
CLIENT = "volengine-demo"
MARKER = "SYNTHETIC DEMONSTRATION DATA"
# E[-0.10 min(z, 0) + 0.03 |z|] for the unit-variance t(5) innovation, so shocks are centred.
SHOCK_MEAN = 0.10 * 0.3665 + 0.03 * 0.7345

DEMO_OVERRIDES: dict[str, Any] = {
    "models": {
        "xgb": {
            "max_depth": [2, 3],
            "min_child_weight": [10],
            "learning_rate": [0.1],
            "max_rounds": 300,
            "early_stopping_rounds": 30,
        }
    },
    "bootstrap": {"n_resamples": 2000},
}
ROBUSTNESS_GROUPS = (
    ("xgb_full_enc", "xgb_full_vixlag", "xgb_full_rolling", "har_rolling", "garch_rolling"),
    ("garch_tol",),
    ("har_log",),
)
REPO = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------- synthetic data


def sessions() -> pd.DatetimeIndex:
    """Weekdays only: a stand-in calendar with no holidays (the demo has no exchange)."""
    return pd.bdate_range(START, END)


def simulate(seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Seeded synthetic OHLC bars, a volatility index and a short rate.

    A two-state (calm / stressed) Markov regime drives a common log-variance factor with
    an asymmetric (leverage) response; each instrument adds its own GARCH(1,1)-type
    component. Innovations are Student-t (5 d.f.). Intraday ranges are drawn from the
    same daily variance, so range-based features carry information, as they would.
    """
    rng = np.random.default_rng(seed)
    days = sessions()
    n = len(days)

    stressed = np.zeros(n, dtype=bool)
    for i in range(1, n):
        p_stay = 0.985 if stressed[i - 1] else 0.996
        stressed[i] = stressed[i - 1] if rng.random() < p_stay else not stressed[i - 1]

    def t_draws(size) -> np.ndarray:
        return rng.standard_t(5, size) / np.sqrt(5 / 3)

    z_m = t_draws(n)
    log_v = np.empty(n)
    m_ret = np.empty(n)
    base_calm, base_stress = np.log(0.0075**2), np.log(0.019**2)
    log_v[0] = base_calm
    for i in range(n):
        if i:
            anchor = base_stress if stressed[i] else base_calm
            shock = -0.10 * min(z_m[i - 1], 0.0) + 0.03 * abs(z_m[i - 1]) - SHOCK_MEAN
            log_v[i] = anchor + 0.97 * (log_v[i - 1] - anchor) + shock + rng.normal(0, 0.05)
        m_ret[i] = 0.0003 + np.exp(0.5 * log_v[i]) * z_m[i]
    m_var = np.exp(log_v)

    frames: dict[str, pd.DataFrame] = {}
    betas = {MARKET: 1.0, "SYNA": 0.8, "SYNB": 1.3, "SYNC": 0.6, "SYND": 1.1}
    idio = {MARKET: 0.0, "SYNA": 0.007, "SYNB": 0.011, "SYNC": 0.006, "SYND": 0.009}
    for k, ticker in enumerate(TICKERS):
        beta, w = betas[ticker], idio[ticker]
        h = np.full(n, w**2)
        e = np.zeros(n)
        z = t_draws(n)
        for i in range(n):
            if i:
                h[i] = w**2 * 0.05 + 0.08 * e[i - 1] ** 2 + 0.90 * h[i - 1]
            e[i] = np.sqrt(h[i]) * z[i] if w else 0.0
        r = beta * m_ret + e
        var = beta**2 * m_var + h
        close = (40.0 + 15.0 * k) * np.exp(np.cumsum(r))
        gap = rng.normal(0, 0.25, n) * np.sqrt(var)
        open_ = np.concatenate([[close[0]], close[:-1]]) * np.exp(gap)
        span = np.abs(rng.normal(0, 1, (2, n))) * np.sqrt(var) * 0.9
        high = np.maximum(open_, close) * np.exp(span[0])
        low = np.minimum(open_, close) * np.exp(-span[1])
        frames[ticker] = _bars(days, open_, high, low, close)

    ahead = pd.Series(m_var[::-1]).rolling(21, min_periods=1).mean().to_numpy()[::-1]
    level = 100 * np.sqrt(252 * ahead) * np.exp(rng.normal(0.08, 0.06, n))
    frames[VOL_INDEX] = _bars(days, level, level * 1.03, level * 0.97, level, tz="America/Chicago")

    rate_days = pd.bdate_range("2012-12-01", END)
    t = np.arange(len(rate_days)) / len(rate_days)
    rate = np.clip(
        0.2 + 4.3 * np.clip((t - 0.55) / 0.15, 0, 1) - 0.8 * np.clip(t - 0.85, 0, 1), 0, None
    )
    rate = np.round(rate + rng.normal(0, 0.01, len(rate_days)), 2)
    rate[::89] = np.nan  # occasional days with no observation, as published rate series have
    frames[RATE] = pd.DataFrame(
        {RATE: rate}, index=pd.DatetimeIndex(rate_days, name="observation_date")
    )
    return frames


def _bars(days, open_, high, low, close, tz: str = "America/New_York") -> pd.DataFrame:
    index = pd.DatetimeIndex(days, name="Date").as_unit("s").tz_localize(tz)
    c = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "Open": np.asarray(open_, dtype=float),
            "High": np.asarray(high, dtype=float),
            "Low": np.asarray(low, dtype=float),
            "Close": c,
            "Adj Close": c,
            "Volume": 1_000_000.0,
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=index,
    )


def raw_set(cfg: Config, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    from volengine.data.sources import VIX_NAME, RawSeries, parse_fred_csv

    def series(name, kind, symbol, frame, **kw):
        return RawSeries(
            name=name,
            kind=kind,
            source=SOURCE,
            symbol=symbol,
            request={"synthetic": True, "seed": SEED},
            downloaded_utc=DOWNLOADED,
            client=CLIENT,
            frame=frame,
            **kw,
        )

    raw = {t: series(t, "etf", t, frames[t]) for t in TICKERS}
    raw[VIX_NAME] = series(VIX_NAME, "vix", cfg.data.vix_ticker, frames[VOL_INDEX])
    rates = frames[RATE][RATE]
    lines = [f"observation_date,{RATE}"]
    lines += [f"{d:%Y-%m-%d},{'' if np.isnan(v) else f'{v:.2f}'}" for d, v in rates.items()]
    content = ("\n".join(lines) + "\n").encode()
    raw[RATE] = series(RATE, "tbill", RATE, parse_fred_csv(content, RATE), original=content)
    return raw


# ----------------------------------------------------------------------- configs


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(base.get(k, {}), v) if isinstance(v, dict) else v
    return out


def write_configs(root: Path, snapshot_id: str | None) -> dict[str, Path]:
    """Demo configs derived from the frozen research configs, with the synthetic universe."""
    paths = {}
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for e in ("A", "B"):
        raw = yaml.safe_load((REPO / "configs" / f"experiment_{e.lower()}.yaml").read_text())
        raw = _merge(raw, DEMO_OVERRIDES)
        raw["description"] = f"{MARKER}. Experiment {e} settings on fictitious instruments."
        raw["data"].update(
            tickers=list(TICKERS),
            market_ticker=MARKET,
            cross_section_tickers=list(SECTORS),
            vix_ticker=VOL_INDEX,
            tbill_series=RATE,
            snapshot_id=snapshot_id,
        )
        if e == "A":
            raw["data"].update(start_date=None, window_years=9)
        else:
            raw["data"].update(start_date=START, window_years=None)
        raw["strategy"]["asset"] = MARKET
        raw["paths"]["artifacts_dir"] = str(root / "artifacts")
        path = root / "configs" / f"demo_{e.lower()}.yaml"
        path.write_text(
            f"# {MARKER}: generated by `volengine demo`. Not a research config.\n"
            + yaml.safe_dump(raw, sort_keys=False),
            encoding="utf-8",
        )
        paths[e] = path
    return paths


# ----------------------------------------------------------------------- build


def report_text(*_args: Any, **_kwargs: Any) -> str:
    """The Markdown report stored with each demonstration artifact.

    The research reports are written for the real universe (they name its headline ETF)
    and narrate real results, so the demonstration stores this text instead. Every table
    is still produced by the research code.
    """
    return (
        f"# {MARKER}\n\nTables computed by the research pipeline from simulated prices "
        f"(`volengine demo`, seed {SEED}). They describe no real market and are not "
        "research results.\n"
    )


def _stage(name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    started = time.perf_counter()
    out = fn(*args, **kwargs)
    log.info("demo: %s (%.1fs)", name, time.perf_counter() - started)
    return out


def build(root: Path, *, progress: Callable[[str], None] | None = None) -> dict[str, Path]:
    """Build the full demonstration artifact set under ``root``; refuses if it exists."""
    from volengine.data.store import create_snapshot, snapshots_root

    root = root.resolve()
    if (root / "artifacts").exists():
        raise FileExistsError(f"{root / 'artifacts'} exists; remove it to rebuild the demo")
    say = progress or (lambda s: None)
    draft = write_configs(root, None)
    cfg = load_config(draft["A"])
    frames = _stage("simulate", simulate)
    snap = create_snapshot(
        raw_set(cfg, frames),
        [load_config(draft["A"]), load_config(draft["B"])],
        snapshots_root(cfg),
        created_utc=DOWNLOADED,
    )
    paths = write_configs(root, snap)
    cfgs = {e: load_config(p) for e, p in paths.items()}
    say(f"snapshot {snap}")

    for holdout in (False, True):
        forecasts(cfgs, holdout, say)
        evaluate(cfgs, holdout, say)
        backtest_and_var(cfgs, holdout, say)
    (root / "README.txt").write_text(
        f"{MARKER}\n\nGenerated by `volengine demo` (seed {SEED}). Every series is "
        "simulated; nothing here is market data or a research result.\n",
        encoding="utf-8",
    )
    return paths


# The research backtest runs two single-asset diagnostics on named ETFs of the real universe
# (docs/BACKTESTING.md 9). The demonstration runs the same diagnostics on synthetic sector
# instruments instead; the strategy accounting itself is untouched.
DIAGNOSTIC_ALIASES = {"XLE": "SYNB", "XLF": "SYND"}


def _aliased(fn: Callable[..., Any]) -> Callable[..., Any]:
    def wrapper(exp: Any, ticker: str, *args: Any, **kwargs: Any) -> Any:
        return fn(exp, DIAGNOSTIC_ALIASES.get(ticker, ticker), *args, **kwargs)

    return wrapper


def forecasts(cfgs: dict[str, Config], holdout: bool, say: Callable[[str], None]) -> None:
    """Features and walk-forward forecasts of every model the demonstration serves."""
    from volengine.features import build as fb
    from volengine.models.baselines import baseline_models
    from volengine.models.garch import garch_models
    from volengine.models.robustness import robustness_models
    from volengine.models.xgb import xgb_models
    from volengine.validation import walkforward as wf

    period = "holdout" if holdout else "development"
    robust = {m for g in ROBUSTNESS_GROUPS for m in g}
    for e, c in cfgs.items():
        _stage(f"features {e} {period}", fb.build_and_store, c, holdout)
        dataset = wf_dataset(c, holdout)
        feature_set = fb.load_feature_set(c, include_holdout=holdout)
        manifest = fb.read_feature_manifest(c, fb.feature_set_id(c, holdout))
        every = (*baseline_models(c), *garch_models(c), *xgb_models(c), *robustness_models(c))
        for model in [m for m in every if m.role != "robustness" or m.name in robust]:
            say(f"{period} {e} {model.name}")
            runs = _stage(
                f"walkforward {e} {model.name} {period}",
                wf.run_walkforward,
                c,
                feature_set,
                dataset.calendar,
                [model],
                holdout=holdout,
            )
            for run in runs:
                wf.write_model_run(c, manifest, run, holdout=holdout)


def evaluate(cfgs: dict[str, Config], holdout: bool, say: Callable[[str], None]) -> None:
    """The primary evaluation and the robustness evaluations."""
    from volengine.reporting import tables

    period = "holdout" if holdout else "development"
    art = Path(cfgs["A"].paths.artifacts_dir)
    say(f"{period} evaluation")
    with mock.patch.object(tables, "build_report", report_text):
        evs = [tables.evaluate_experiment(c, tables.MODEL_ORDER, period) for c in cfgs.values()]
        tables.write_evaluation(evs, art)
        for group in ROBUSTNESS_GROUPS:
            evs = [
                tables.evaluate_experiment(c, (*tables.MODEL_ORDER, *group), period)
                for c in cfgs.values()
            ]
            tables.write_evaluation(evs, art, robustness=True)


def backtest_and_var(cfgs: dict[str, Config], holdout: bool, say: Callable[[str], None]) -> None:
    """Volatility-targeting backtest and one-day VaR."""
    from volengine.backtest import run as R
    from volengine.reporting import backtest as rb
    from volengine.reporting import holdout as rh
    from volengine.reporting import var as rv
    from volengine.risk import run as VR

    art = Path(cfgs["A"].paths.artifacts_dir)
    a, b = cfgs["A"], cfgs["B"]
    prefix = "holdout" if holdout else "dev"
    with (
        mock.patch.object(R, "single_asset_diagnostic", _aliased(R.single_asset_diagnostic)),
        mock.patch.object(rb, "reuse_weight_diff", _aliased(rb.reuse_weight_diff)),
        mock.patch.object(rv, "HEADLINE", MARKET),
        mock.patch.object(VR, "ranking_table", functools.partial(VR.ranking_table, ticker=MARKET)),
    ):
        say(f"{prefix} backtest")
        build_bt = rh.build_holdout_backtest if holdout else rb.build_results
        res = _stage(f"backtest {prefix}", build_bt, a, b)
        rb.write_backtest(res, art, report_text(), prefix)
        say(f"{prefix} VaR")
        build_var = rh.build_holdout_var if holdout else rv.build_results
        vres = _stage(f"var {prefix}", build_var, a, b)
        rv.write_var(vres, art, report_text(), prefix)


def wf_dataset(cfg: Config, holdout: bool):
    from volengine.data.store import load_dataset

    return load_dataset(cfg, include_holdout=holdout)


def is_synthetic(snapshot_manifest: dict[str, Any]) -> bool:
    """True when every raw series of a snapshot was generated by this module."""
    entries = (snapshot_manifest.get("raw") or {}).get("series") or []
    return bool(entries) and all(x.get("source") == SOURCE for x in entries)


def config_paths(root: Path) -> tuple[Path, Path]:
    return root / "configs" / "demo_a.yaml", root / "configs" / "demo_b.yaml"


__all__ = ["MARKER", "SEED", "TICKERS", "build", "config_paths", "is_synthetic", "simulate"]
