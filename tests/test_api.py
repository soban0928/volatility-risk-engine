"""Milestone 8: the read-only research API and dashboard, on small synthetic artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import pin_snapshot
from volengine.api import dashboard
from volengine.api.app import create_app, sharpe_note
from volengine.api.artifacts import ArtifactError, discover
from volengine.config import Config
from volengine.data.store import file_sha256

# Starlette 1.x warns that its test client prefers ``httpx2``; ``httpx`` is the approved
# dev dependency (docs/API.md 8) and still works, so only this warning is silenced.
HTTPX2_WARNING = r".*install `httpx2` instead.*"
with warnings.catch_warnings():  # scope: this one import only
    warnings.filterwarnings("ignore", message=HTTPX2_WARNING)
    from fastapi.testclient import TestClient

SNAP = "20230701T000000Z-synthetic"
PRIMARY = ("rw", "ewma", "har", "garch", "xgb_full")
EXTRA = {"har_pooled": "secondary", "garch_rolling": "robustness"}
TICKERS = ("SPY", "XLF")
DEV_END = pd.Timestamp("2023-06-30")
HOLDOUT = pd.Timestamp("2023-07-03")
HOLDOUT_END = pd.Timestamp("2023-09-29")  # last session of the synthetic full calendar
FIRST = {"A": pd.Timestamp("2023-03-01"), "B": pd.Timestamp("2023-01-02")}


# --------------------------------------------------------------------- fixtures


def _write_parquet(directory: Path, name: str, frame: pd.DataFrame) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / name, index=False)
    return file_sha256(directory / name)


PERIOD = {"mode": "dev", "holdout": False, "end": DEV_END}  # switched by build_artifacts


def _manifest(directory: Path, **fields) -> None:
    fields.setdefault("includes_holdout", PERIOD["holdout"])
    (directory / "manifest.json").write_text(json.dumps(fields), encoding="utf-8")


def _sessions(e: str) -> pd.DatetimeIndex:
    return pd.bdate_range(FIRST[e], PERIOD["end"])


def _v(model: str, ticker: str, n: int) -> np.ndarray:
    k = PRIMARY.index(model) if model in PRIMARY else 7
    return 0.02 + 0.001 * k + 0.0001 * np.arange(n) + (0.005 if ticker == "XLF" else 0.0)


def build_artifacts(root: Path, cfgs: dict[str, Config], period: str = "development") -> None:
    """Synthetic artifacts of one period: development (to DEV_END) or the holdout run
    (full calendar to HOLDOUT_END, ``-holdout`` / ``holdout-`` names)."""
    holdout = period == "holdout"
    PERIOD.update(
        mode="holdout" if holdout else "dev",
        holdout=holdout,
        end=HOLDOUT_END if holdout else DEV_END,
    )
    prefix = PERIOD["mode"]
    snap = root / "snapshots" / SNAP
    if not snap.is_dir():
        snap.mkdir(parents=True)
        _manifest(snap, dates={"d_end": "2023-09-29"}, includes_holdout=None)
    pred_hashes = {}
    for e, cfg in cfgs.items():
        h = cfg.config_hash()
        fid = f"{e}-{h[:12]}-{prefix}"
        days = _sessions(e)
        rows = []
        for t in TICKERS:
            for i, d in enumerate(days):
                ok = i < len(days) - 5  # last five targets incomplete
                rv2 = 0.03 + 0.0002 * i
                rows.append(
                    {
                        "date": d,
                        "ticker": t,
                        "target_end_date": days[i + 5] if ok else pd.NaT,
                        "rvar": rv2 if ok else np.nan,
                        "rv": np.sqrt(rv2) if ok else np.nan,
                        "log_rv": np.nan,
                        "status": "ok" if ok else "incomplete",
                    }
                )
        fdir = root / "features" / fid
        sha = _write_parquet(fdir, "targets.parquet", pd.DataFrame(rows))
        _manifest(
            fdir,
            config_hash=h,
            snapshot_id=SNAP,
            dates={
                "first_session": str(days[0].date()),
                "last_session": str(PERIOD["end"].date()),
                "holdout_start": str(HOLDOUT.date()),
            },
            files={"targets": {"path": "targets.parquet", "sha256": sha}},
        )
        for model in (*PRIMARY, *EXTRA):
            role = EXTRA.get(model, "primary")
            frame = pd.concat(
                pd.DataFrame(
                    {"ticker": t, "date": days, "V": _v(model, t, len(days)), "model": model}
                )
                for t in TICKERS
            )
            mdir = root / "predictions" / fid / model
            sha = _write_parquet(mdir, "predictions.parquet", frame)
            content = {"predictions": f"{e}-{model}-content"}
            pred_hashes[f"{e}/{model}"] = {"content_sha256": content}
            _manifest(
                mdir,
                model=model,
                role=role,
                config_hash=h,
                snapshot_id=SNAP,
                content_sha256=content,
                code={"commit": "abc", "dirty": False},
                environment={"python": "3.12", "platform": "secret-host"},
                files={"predictions": {"path": "predictions.parquet", "sha256": sha}},
            )

    stamp = f"A{cfgs['A'].config_hash()[:8]}-B{cfgs['B'].config_hash()[:8]}"
    views = {"A": "A", "B_on_A": "A", "B": "B"}
    # evaluation
    edir = root / "evaluation" / f"{prefix}-ten-{stamp}-ewc"
    files = {}
    for view in views:
        metrics = pd.DataFrame(
            [
                {
                    "model": m,
                    "ticker": t,
                    "n": 50,
                    "rmse_vol": 0.01,
                    "mae_vol": 0.01,
                    "mse_var": 1e-4,
                    "qlike": 0.3 + 0.01 * k,
                    "qlike_rank": k + 1,
                }
                for k, m in enumerate([*PRIMARY, "har_pooled"])
                for t in (*TICKERS, "all")
            ]
        )
        dm = pd.DataFrame(
            {
                "family": ["primary", "pooling", "primary", "primary"],
                "loss": "qlike",
                "scope": ["SPY", "pooled", "SPY", "SPY"],
                "model_a": ["garch", "har", "har", "garch"],
                "model_b": ["rw", "har_pooled", "xgb_full", "xgb_full"],
                "n": 50,
                "method": "ewc",
                "mean_diff": [0.1, np.nan, 0.02, 0.01],
                "p_value": [0.04, np.nan, 0.2, 0.3],
                "p_holm": [0.08, np.nan, 0.4, 0.6],
                "status": ["ok", "constant_loss_difference", "ok", "ok"],
            }
        )
        mz = pd.DataFrame({"model": list(PRIMARY), "ticker": "SPY", "p_wald": 0.5})
        for kind, frame in (("metrics", metrics), ("dm", dm), ("mz", mz)):
            name = f"{view}_{kind}.parquet"
            files[name] = {"sha256": _write_parquet(edir, name, frame)}
    _manifest(edir, files=files)
    # robustness evaluation
    rmode = "holdout-" if holdout else ""
    rdir = root / "robustness" / f"evaluation-{rmode}garch-garch_rolling-{stamp}-ewc"
    frame = pd.DataFrame(
        {"model": ["garch", "garch_rolling"], "ticker": "all", "n": 40, "qlike": [0.31, 0.32]}
    )
    _manifest(rdir, files={"A_metrics.parquet": _write_parquet(rdir, "A_metrics.parquet", frame)})

    # backtest
    bdir = root / "backtest" / f"{prefix}-{stamp}-0123456789"
    files = {}
    sess = []
    for view, e in views.items():
        days = _sessions(e)[5:]
        for k, s in enumerate([*PRIMARY, "buy_hold", *(f"const_{m}" for m in PRIMARY)]):
            ret = 0.001 * np.sin(np.arange(len(days)) / (3 + k))
            nav = np.cumprod(1 + ret)
            sess.append(
                pd.DataFrame(
                    {
                        "view": view,
                        "series": s,
                        "date": days,
                        "h": 0.8,
                        "g": ret,
                        "d": 0.8,
                        "tau": 0.01,
                        "cost": 1e-5,
                        "n_ret": ret,
                        "nav": nav,
                        "gross_nav": nav,
                        "rf": 0.0,
                        "cash_interest": 0.0,
                        "borrow_interest": 0.0,
                        "spread": 0.0,
                        "no_signal": False,
                    }
                )
            )
    tables = {
        "sessions": pd.concat(sess, ignore_index=True),
        "stats": pd.DataFrame(
            [
                {"view": v, "series": s, "sharpe": 0.5, "cagr": np.nan}
                for v in views
                for s in PRIMARY
            ]
        ),
        "bootstrap": pd.DataFrame(
            [
                {"view": v, "series": s, "diff_lo": -0.1, "diff_hi": 0.2}
                for v in views
                for s in PRIMARY
            ]
        ),
        "windows": pd.DataFrame([{"view": v, "window": "crisis", "series": "rw"} for v in views]),
    }
    if holdout:
        del tables["windows"]  # the holdout run has no crisis-window diagnostics
    for name, frame in tables.items():
        files[f"{name}.parquet"] = _write_parquet(bdir, f"{name}.parquet", frame)
    derived = {
        "config_hash": {e: cfgs[e].config_hash() for e in cfgs},
        "snapshot_id": {e: SNAP for e in cfgs},
        "predictions": {k: v for k, v in pred_hashes.items() if k.split("/")[1] in PRIMARY},
    }
    _manifest(bdir, files=files, **derived)

    # VaR
    vdir = root / "var" / f"{prefix}-{stamp}-0123456789"
    rows = []
    for view, e in views.items():
        days = _sessions(e)
        for t in TICKERS:
            for model, method in [*((m, "fhs") for m in PRIMARY), ("rw", "normal"), ("hs", "hs")]:
                ret = 0.02 * np.sin(np.arange(1, len(days)))
                var = np.full(len(days) - 1, 0.015)
                rows.append(
                    pd.DataFrame(
                        {
                            "experiment": e,
                            "view": view,
                            "ticker": t,
                            "model": model,
                            "method": method,
                            "origin": days[:-1],
                            "target": days[1:],
                            "target_pos": np.arange(1, len(days)),
                            "n_residuals": 250,
                            "R": ret,
                            "sigma2": np.nan if method == "hs" else 1e-4,
                            "q": -1.6,
                            "var": var,
                            "breach": ret < -var,
                            "pinball": 0.001,
                        }
                    )
                )
    fc = pd.concat(rows, ignore_index=True)
    if holdout:  # the holdout VaR table holds holdout origins only
        fc = fc[fc["origin"] >= HOLDOUT].reset_index(drop=True)
    cov = (
        fc.groupby(["view", "ticker", "model", "method"])
        .agg(T=("breach", "size"), breaches=("breach", "sum"))
        .reset_index()
        .assign(p_ind=np.nan, status_ind="no_breaches")
    )
    cuts = cov.assign(cut="crisis")
    origins = pd.DataFrame(
        [
            {"experiment": e, "ticker": t, "first_eval_origin": FIRST[e], "evaluated": 10}
            if not holdout
            else {
                "experiment": e,
                "ticker": t,
                "first_holdout_eval_origin": HOLDOUT,
                "holdout_evaluated": 20,
            }
            for e in cfgs
            for t in TICKERS
        ]
    )
    files = {}
    for name, frame in (("forecasts", fc), ("coverage", cov), ("cuts", cuts), ("origins", origins)):
        files[f"{name}.parquet"] = _write_parquet(vdir, f"{name}.parquet", frame)
    _manifest(vdir, files=files, **derived)


@pytest.fixture(autouse=True)
def _development_builder():
    """Every test starts with the builder in development mode, whatever a previous test did."""
    PERIOD.update(mode="dev", holdout=False, end=DEV_END)
    yield
    PERIOD.update(mode="dev", holdout=False, end=DEV_END)


@pytest.fixture
def research(tmp_configs: dict[str, Path]) -> tuple[dict[str, Config], Path]:
    cfgs = {e: pin_snapshot(path, SNAP) for e, path in tmp_configs.items()}
    root = Path(cfgs["A"].paths.artifacts_dir)
    build_artifacts(root, cfgs)
    return cfgs, root


@pytest.fixture
def client(research) -> TestClient:
    cfgs, _ = research
    return TestClient(create_app(discover(cfgs["A"], cfgs["B"])))


def _pred_dir(root: Path, cfg: Config, model: str) -> Path:
    return root / "predictions" / f"{cfg.experiment}-{cfg.config_hash()[:12]}-dev" / model


def _edit_manifest(directory: Path, **changes) -> None:
    path = directory / "manifest.json"
    man = json.loads(path.read_text())
    man.update(changes)
    path.write_text(json.dumps(man))


# --------------------------------------------------------------------- start-up and discovery


def test_health_and_overview(client, research):
    cfgs, _ = research
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["snapshot_id"] == SNAP
    assert h["config_hash"] == {e: cfgs[e].config_hash() for e in "AB"}
    assert h["development_end"] == {"A": "2023-06-30", "B": "2023-06-30"}
    assert all(h["available"].values())
    exps = client.get("/experiments").json()
    assert [x["experiment"] for x in exps] == ["A", "B"]
    assert all(x["holdout_served"] is False for x in exps)
    models = {m["model"]: m for m in client.get("/models").json()}
    assert models["har_pooled"]["role"] == "secondary"
    assert models["garch_rolling"]["used_in_strategy_and_var"] is False
    assets = client.get("/assets").json()
    spy_a = next(a for a in assets if a["experiment"] == "A" and a["asset"] == "SPY")
    assert spy_a["first_forecast_origin"] == "2023-03-01"
    assert spy_a["var_evaluated_sessions"] == 10
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_rejects_config_mismatch(research):
    cfgs, root = research
    _edit_manifest(_pred_dir(root, cfgs["A"], "garch"), config_hash="0" * 64)
    with pytest.raises(ArtifactError, match="different config or snapshot"):
        discover(cfgs["A"], cfgs["B"])


def test_rejects_holdout_manifest(research):
    cfgs, root = research
    _edit_manifest(_pred_dir(root, cfgs["B"], "rw"), includes_holdout=True)
    with pytest.raises(ArtifactError, match="development-only"):
        discover(cfgs["A"], cfgs["B"])


def test_rejects_role_conflict_and_missing_primary(research):
    cfgs, root = research
    _edit_manifest(_pred_dir(root, cfgs["B"], "har_pooled"), role="robustness")
    with pytest.raises(ArtifactError, match="different roles"):
        discover(cfgs["A"], cfgs["B"])
    _edit_manifest(_pred_dir(root, cfgs["B"], "har_pooled"), role="secondary")
    (_pred_dir(root, cfgs["A"], "xgb_full") / "manifest.json").unlink()
    with pytest.raises(ArtifactError):
        discover(cfgs["A"], cfgs["B"])


def test_rejects_derived_artifact_from_other_forecasts(research):
    cfgs, root = research
    _edit_manifest(_pred_dir(root, cfgs["A"], "rw"), content_sha256={"predictions": "changed"})
    with pytest.raises(ArtifactError, match="different A/rw forecasts"):
        discover(cfgs["A"], cfgs["B"])


def test_rejects_ambiguous_backtest(research):
    cfgs, root = research
    (src,) = (root / "backtest").iterdir()
    (root / "backtest" / (src.name[:-1] + "x")).mkdir()
    with pytest.raises(ArtifactError, match="more than one backtest"):
        discover(cfgs["A"], cfgs["B"])


def test_rejects_unpinned_or_mismatched_snapshot(tmp_configs, research):
    cfgs, _ = research
    other = pin_snapshot(tmp_configs["B"], "another")
    with pytest.raises(ArtifactError, match="same data snapshot"):
        discover(cfgs["A"], other)
    with pytest.raises(ArtifactError, match="experiment A, then experiment B"):
        discover(cfgs["B"], cfgs["A"])


def test_missing_optional_artifact_is_503(research):
    cfgs, root = research
    for d in (root / "var").iterdir():
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
    c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    assert c.get("/health").json()["available"]["var"] is False
    r = c.get("/risk/var/SPY")
    assert r.status_code == 503
    assert r.json()["artifact"].startswith("var/dev-")
    assert str(root) not in r.text
    assert c.get("/forecasts/SPY").status_code == 200  # the rest still works


def test_tampered_file_is_503(research):
    cfgs, root = research
    c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    path = _pred_dir(root, cfgs["A"], "garch") / "predictions.parquet"
    path.write_bytes(path.read_bytes() + b"\0")
    r = c.get("/forecasts/SPY", params={"model": "garch"})
    assert r.status_code == 503 and "manifest hash" in r.json()["detail"]


def test_holdout_rows_are_refused(research):
    cfgs, root = research
    path = _pred_dir(root, cfgs["A"], "ewma") / "predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "date"] = HOLDOUT
    sha = _write_parquet(path.parent, path.name, frame)
    _edit_manifest(path.parent, files={"predictions": {"path": path.name, "sha256": sha}})
    c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    assert c.get("/forecasts/SPY", params={"model": "ewma"}).status_code == 503


# --------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("/forecasts/XXX", 404),
        ("/forecasts/spy", 404),
        ("/forecasts/SPY?model=nope", 404),
        ("/forecasts/SPY?model=har_pooled", 422),
        ("/forecasts/SPY?role=tertiary", 422),
        ("/forecasts/SPY?experiment=C", 422),
        ("/forecasts/SPY?start=2023-13-01", 422),
        ("/forecasts/SPY?start=2023-05-01&end=2023-04-01", 422),
        ("/forecasts/SPY?limit=0", 422),
        ("/forecasts/SPY?limit=50001", 422),
        ("/forecasts/SPY?offset=-1", 422),
        ("/forecasts/SPY/as_of", 422),
        ("/forecasts/SPY/as_of?date=yesterday", 422),
        ("/models/metrics?view=C", 422),
        ("/models/metrics?asset=XXX", 404),
        ("/backtest/returns?series=nope", 404),
        ("/risk/var/SPY?method=evt", 422),
        ("/risk/var/SPY?model=har_pooled", 422),
        ("/risk/var/SPY?model=nope", 404),
        ("/risk/var/SPY?role=secondary", 422),
        ("/charts/nope.svg", 404),
        ("/charts/exposure.svg?model=har_pooled", 422),
    ],
)
def test_validation_errors(client, url, status):
    r = client.get(url)
    assert r.status_code == status, r.text
    assert "detail" in r.json()


@pytest.mark.parametrize(
    "url",
    [
        "/dashboard/..%2Fapp.py",
        "/dashboard/../api/app.py",
        "/dashboard/%2e%2e%2fartifacts.py",
        "/dashboard/index.html",
        "/forecasts/..%2F..%2Fetc%2Fpasswd",
        "/forecasts/%2Fetc%2Fpasswd",
        "/charts/..%2F..%2Fmanifest.svg",
        "/risk/var/..%2Fmanifest.json",
    ],
)
def test_path_traversal_is_refused(client, url):
    r = client.get(url)
    assert r.status_code == 404
    assert "import" not in r.text and "sha256" not in r.text


def test_no_private_paths_or_environment(client, research):
    _, root = research
    for url in ("/health", "/provenance", "/experiments", "/assets", "/forecasts/SPY"):
        text = client.get(url).text
        assert str(root) not in text and "/Users/" not in text and "secret-host" not in text


# --------------------------------------------------------------------- roles


def test_primary_is_default_and_roles_are_explicit(client):
    f = client.get("/forecasts/SPY").json()
    assert {r["model"] for r in f["items"]} == set(PRIMARY)
    assert {r["role"] for r in f["items"]} == {"primary"}
    s = client.get("/forecasts/SPY", params={"role": "secondary"}).json()
    assert {r["model"] for r in s["items"]} == {"har_pooled"}
    m = client.get("/models/metrics", params={"asset": "all"}).json()
    assert {r["model"] for r in m["metrics"]} == set(PRIMARY)
    assert {r["family"] for r in m["dm"]} <= {"primary"}
    sec = client.get("/models/metrics", params={"role": "secondary"}).json()
    assert {r["model"] for r in sec["metrics"]} == {"har_pooled"}
    rob = client.get("/models/metrics", params={"role": "robustness"}).json()
    by_model = {r["model"]: r for r in rob["metrics"]}
    assert by_model["garch_rolling"]["is_reference"] is False
    assert by_model["garch"]["is_reference"] is True
    assert all(r["evaluation"].startswith("evaluation-") for r in rob["metrics"])


def test_var_roles(client):
    p = client.get("/risk/var/SPY").json()
    assert {r["model"] for r in p["items"]} == set(PRIMARY)
    hs = client.get("/risk/var/SPY", params={"method": "hs"}).json()
    assert {r["model"] for r in hs["items"]} == {"hs"}
    assert all(r["sigma2_daily"] is None for r in hs["items"])


# --------------------------------------------------------------------- as-of


def test_as_of_never_returns_a_later_forecast(client):
    origins = _sessions("A")
    for d in pd.date_range(FIRST["A"], DEV_END, freq="D"):
        r = client.get("/forecasts/SPY/as_of", params={"date": str(d.date())}).json()
        expected = origins[origins <= d].max()
        for item in r["items"]:
            origin = pd.Timestamp(item["origin"])
            assert origin <= d
            assert origin == expected
            assert item["requested_date"] == str(d.date())
            assert item["horizon_sessions"] == 5
            assert item["available_after"] == f"{origin.date()} 16:15 America/New_York"
            assert "realised_variance_annualised" not in item


def test_as_of_weekend_values_and_bounds(client):
    r = client.get("/forecasts/SPY/as_of", params={"date": "2023-03-12", "model": "garch"})
    (item,) = r.json()["items"]
    assert item["origin"] == "2023-03-10" and item["sessions_since_origin"] == 0
    assert item["target_window_end"] == "2023-03-17"
    days = _sessions("A")
    i = days.get_loc(pd.Timestamp("2023-03-10"))
    assert item["variance_annualised"] == pytest.approx(_v("garch", "SPY", len(days))[i])
    assert item["volatility_annualised"] == pytest.approx(np.sqrt(item["variance_annualised"]))
    assert client.get("/forecasts/SPY/as_of", params={"date": "2023-02-28"}).status_code == 404
    b = client.get("/forecasts/SPY/as_of", params={"date": "2023-02-28", "experiment": "B"})
    assert b.status_code == 200
    late = client.get("/forecasts/SPY/as_of", params={"date": "2023-07-05"})
    assert late.status_code == 422 and "holdout" in late.json()["detail"]
    end = client.get("/forecasts/SPY/as_of", params={"date": "2023-06-30"}).json()
    assert {x["target_window_end"] for x in end["items"]} == {None}


# --------------------------------------------------------------------- values, nulls, pages


def test_forecasts_match_artifacts_and_nulls(client, research):
    cfgs, root = research
    r = client.get("/forecasts/XLF", params={"experiment": "B", "model": "har"}).json()
    stored = pd.read_parquet(_pred_dir(root, cfgs["B"], "har") / "predictions.parquet")
    stored = stored[stored["ticker"] == "XLF"]
    assert [x["variance_annualised"] for x in r["items"]] == stored["V"].tolist()
    assert r["total"] == len(stored)
    tail = r["items"][-5:]
    assert all(x["realised_variance_annualised"] is None for x in tail)
    assert all(x["target_status"] == "incomplete" for x in tail)
    assert r["items"][0]["realised_variance_annualised"] == pytest.approx(0.03)
    assert r["provenance"]["development_only"] is True
    assert r["provenance"]["config_hash"] == {"B": cfgs["B"].config_hash()}


def test_undefined_statistics_are_null_with_status(client):
    m = client.get("/models/metrics", params={"role": "secondary", "asset": "all"}).json()
    (pool,) = m["dm"]
    assert pool["p_value"] is None and pool["status"] == "constant_loss_difference"
    b = client.get("/backtest/summary").json()
    assert all(row["cagr"] is None for row in b["stats"])
    c = client.get("/risk/var/coverage", params={"asset": "SPY"}).json()
    assert all(r["p_ind"] is None and r["status_ind"] == "no_breaches" for r in c["items"])


def test_date_filter_and_empty_result(client):
    r = client.get("/forecasts/SPY", params={"start": "2023-04-03", "end": "2023-04-07"})
    origins = {x["origin"] for x in r.json()["items"]}
    assert origins == {f"2023-04-0{d}" for d in range(3, 8)}
    empty = client.get("/forecasts/SPY", params={"start": "2022-01-01", "end": "2022-02-01"})
    assert empty.status_code == 200
    assert empty.json()["total"] == 0 and empty.json()["items"] == []


def test_pagination_covers_every_row_once(client):
    full = client.get("/risk/var/XLF", params={"view": "B"}).json()
    seen, offset = [], 0
    while offset is not None:
        page = client.get(
            "/risk/var/XLF", params={"view": "B", "limit": 97, "offset": offset}
        ).json()
        assert page["returned"] <= 97 and page["total"] == full["total"]
        seen += page["items"]
        offset = page["next_offset"]
    assert seen == full["items"]
    beyond = client.get("/risk/var/XLF", params={"offset": 10**6}).json()
    assert beyond["items"] == [] and beyond["next_offset"] is None


def test_backtest_and_var_match_artifacts(client, research):
    _, root = research
    (bdir,) = (root / "backtest").iterdir()
    sessions = pd.read_parquet(bdir / "sessions.parquet")
    ref = sessions[(sessions["view"] == "B") & (sessions["series"] == "garch")]
    r = client.get("/backtest/returns", params={"view": "B", "series": "garch"}).json()
    assert [x["nav"] for x in r["items"]] == ref["nav"].tolist()
    nav = ref["nav"].to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    assert [x["drawdown"] for x in r["items"]] == pytest.approx(1 - nav / peak)
    assert r["items"][0]["rolling_vol_66"] is None  # incomplete window
    (vdir,) = (root / "var").iterdir()
    fc = pd.read_parquet(vdir / "forecasts.parquet")
    ref = fc[(fc["view"] == "B_on_A") & (fc["ticker"] == "SPY") & (fc["model"] == "har")]
    ref = ref[ref["method"] == "fhs"]
    v = client.get("/risk/var/SPY", params={"view": "B_on_A", "model": "har"}).json()
    assert [x["var"] for x in v["items"]] == ref["var"].tolist()
    assert [x["breach"] for x in v["items"]] == ref["breach"].tolist()
    assert v["provenance"]["config_hash"].keys() == {"A", "B"}


def test_responses_are_deterministic(research):
    cfgs, _ = research
    urls = ["/forecasts/SPY", "/models/metrics", "/backtest/returns", "/risk/var/SPY",
            "/charts/nav.svg", "/charts/var.svg?asset=XLF", "/provenance"]  # fmt: skip
    a = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    b = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    for url in urls:
        first = a.get(url)
        assert first.status_code == 200
        assert first.content == a.get(url).content == b.get(url).content


# --------------------------------------------------------------------- dashboard


def test_dashboard_page_and_assets(client):
    page = client.get("/dashboard")
    assert page.status_code == 200
    assert '<div id="root"></div>' in page.text
    assert '<script type="module" src="/dashboard/assets/js/main.js"></script>' in page.text
    # Every view is the same page; the view is chosen client-side from the URL.
    for view in dashboard.VIEWS:
        r = client.get(f"/dashboard/{view}")
        assert r.status_code == 200 and r.text == page.text
    for path, kind in (
        ("js/main.js", "javascript"),
        ("css/tokens.css", "css"),
        ("vendor/echarts-6.1.0/echarts.min.js", "javascript"),
        ("vendor/echarts-6.1.0/LICENSE", "text/plain"),
        ("fonts/inter-5.3.2/inter-latin-wght-normal.woff2", "font/woff2"),
    ):
        r = client.get(f"/dashboard/assets/{path}")
        assert r.status_code == 200 and kind in r.headers["content-type"], path
    assert client.get("/", follow_redirects=False).headers["location"] == "/dashboard"


def test_legacy_dashboard_is_kept(client):
    page = client.get("/dashboard/legacy")
    assert page.status_code == 200
    # The default view is the development period; the holdout is an explicit choice.
    assert '<div class="badge" id="badge">Development period</div>' in page.text
    assert '<option value="holdout">Holdout</option>' in page.text
    for name, kind in (("app.js", "javascript"), ("style.css", "css")):
        r = client.get(f"/dashboard/legacy/{name}")
        assert r.status_code == 200 and kind in r.headers["content-type"]


@pytest.mark.parametrize(
    "url",
    [
        "/dashboard/nope",
        "/dashboard/index.html",
        "/dashboard/assets/index.html",
        "/dashboard/assets/../app.py",
        "/dashboard/assets/..%2F..%2Fapp.py",
        "/dashboard/assets/%2e%2e/%2e%2e/dashboard.py",
        "/dashboard/assets/js/../../../app.py",
        "/dashboard/assets//etc/passwd",
        "/dashboard/assets/js",
        "/dashboard/legacy/index.html",
        "/dashboard/legacy/..%2Fapp.js",
    ],
)
def test_dashboard_assets_are_an_allow_list(client, url):
    r = client.get(url)
    assert r.status_code == 404
    assert "import" not in r.text and "def " not in r.text


def test_dashboard_assets_are_local_and_licensed():
    """The page works offline: no asset refers to another host, and licences ship alongside."""
    assets = dashboard.ASSETS
    assert "vendor/echarts-6.1.0/NOTICE" in assets and "fonts/inter-5.3.2/OFL.txt" in assets
    assert "fonts/ibm-plex-mono-5.3.2/OFL.txt" in assets
    root = Path(dashboard.__file__).parent / "static" / "app"
    for rel in [*assets, "index.html"]:
        if rel.endswith((".js", ".css", ".html")) and not rel.startswith("vendor/"):
            # The SVG namespace inside an inline data: URI is an identifier, not a request.
            text = (
                (root / rel).read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
            )
            assert "http://" not in text and "https://" not in text and "//cdn" not in text, rel
    # Vendored bundle as downloaded (npm echarts@6.1.0, integrity checked at download).
    bundle = (root / "vendor/echarts-6.1.0/echarts.min.js").read_bytes()
    assert hashlib.sha256(bundle).hexdigest().startswith("b66b25ae")


def test_responses_are_gzipped_when_asked(client):
    r = client.get("/dashboard/assets/js/views/forecasting.js", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("content-encoding") == "gzip"
    plain = client.get("/forecasts/SPY", headers={"Accept-Encoding": "identity"})
    zipped = client.get("/forecasts/SPY", headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in plain.headers
    assert zipped.json() == plain.json()  # transport only: identical body


def test_sharpe_note_follows_the_stored_intervals():
    """Regression: the note claimed every interval contained zero for both periods."""
    rows = pd.DataFrame(
        {
            "series": ["rw", "ewma", "garch", "buy_hold"],
            "diff_lo": [-0.4, -0.9, 0.1, np.nan],
            "diff_hi": [0.2, -0.1, 0.5, np.nan],
        }
    )
    note = sharpe_note(rows)
    assert "below zero for ewma" in note and "above zero for garch" in note
    assert "contains zero for rw" in note and "buy_hold" not in note
    none = sharpe_note(rows.assign(diff_lo=-1.0, diff_hi=1.0))
    assert none.startswith("No Sharpe difference") and "contains zero" in none


def test_backtest_notes_do_not_contradict_the_rows(client):
    b = client.get("/backtest/summary").json()
    below = [r["series"] for r in b["bootstrap"] if r["diff_hi"] is not None and r["diff_hi"] < 0]
    if below:
        assert "every paired" not in b["notes"][0]
    else:
        assert b["notes"][0].startswith("No Sharpe difference")


@pytest.mark.parametrize(
    "url",
    [
        "/charts/forecast.svg?asset=XLF&model=har",
        "/charts/forecast.svg?experiment=B&model=har_pooled&role=secondary",
        "/charts/nav.svg?view=B",
        "/charts/drawdown.svg",
        "/charts/rolling_vol.svg",
        "/charts/exposure.svg?model=xgb_full",
        "/charts/var.svg?view=B_on_A&method=normal&model=rw",
        "/charts/var.svg?method=hs",
    ],
)
def test_charts_render(client, url):
    r = client.get(url)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/svg+xml")
    assert r.text.startswith("<svg") and "development period" in r.text


def test_chart_uses_the_served_series(client):
    """The VaR chart's breach markers are the breaches the JSON endpoint serves."""
    j = client.get("/risk/var/SPY", params={"model": "ewma"}).json()
    n = sum(x["breach"] for x in j["items"])
    svg = client.get("/charts/var.svg", params={"model": "ewma"}).text
    assert n > 0 and svg.count('r="2"') == n  # plus one legend marker (r="3")


def test_chart_for_empty_selection(research):
    cfgs, _ = research
    c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    r = c.get("/charts/forecast.svg", params={"asset": "XLK"})
    assert r.status_code == 200 and "No stored values" in r.text


def test_dashboard_scripts_use_only_api_routes():
    static = Path(__file__).parent.parent / "src/volengine/api/static"
    js = (static / "legacy/app.js").read_text()
    for route in ("/health", "/assets", "/models", "/models/metrics", "/backtest/summary",
                  "/risk/var/coverage", "/risk/var/cuts", "/charts/"):  # fmt: skip
        assert route in js
    assert "http://" not in js and "https://" not in js
    api = (static / "app/js/api.js").read_text()
    routes = ("/health", "/experiments", "/assets", "/models/metrics", "/findings")
    routes += ("/provenance", "/backtest/summary", "/risk/var/coverage", "/forecasts/")
    for route in routes:
        assert route in api
    # Only the API client talks to the server.
    for f in (static / "app/js").rglob("*.js"):
        if f.name != "api.js":
            assert "fetch(" not in f.read_text(), f.name


# --------------------------------------------------------------------- isolation


def test_api_imports_no_model_fitting_code():
    code = (
        "import sys, volengine.api.app, volengine.api.dashboard; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('xgboost', 'arch', 'sklearn', "
        "'yfinance') or m.startswith(('volengine.models', 'volengine.validation', "
        "'volengine.features', 'volengine.backtest.engine', 'volengine.risk.run'))]; "
        "print(','.join(sorted(bad)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == ""


def test_serve_refuses_inconsistent_artifacts(research, tmp_configs):
    from volengine.cli import EXIT_FAILURE, main

    cfgs, root = research
    _edit_manifest(_pred_dir(root, cfgs["A"], "rw"), snapshot_id="other")
    assert main(
        ["serve", "--config", str(tmp_configs["A"]), "--config", str(tmp_configs["B"])]
    ) == (EXIT_FAILURE)


# --------------------------------------------------------------------- findings and warnings


def test_findings_are_withheld_for_other_artifacts(client):
    f = client.get("/findings").json()
    assert f["status"] == "stale" and f["items"] == []
    assert set(f["mismatched"]) == {"evaluation", "backtest", "var"}
    assert client.get("/findings", params={"period": "holdout"}).status_code == 404  # not loaded


def test_findings_are_served_for_their_artifacts():
    from volengine.api import findings

    dev = findings.DEVELOPMENT
    current = findings.resolve(dev, dict(dev.artifacts))
    assert current["status"] == "current" and len(current["items"]) == len(dev.items)
    one_off = {**dev.artifacts, "var": "dev-other"}
    stale = findings.resolve(dev, one_off)
    assert stale["status"] == "stale" and stale["items"] == []
    assert stale["mismatched"] == {
        "var": {"checked_against": dev.artifacts["var"], "loaded": "dev-other"}
    }


def test_httpx2_filter_hides_only_that_warning():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message=HTTPX2_WARNING)
        warnings.warn(
            "Using `httpx` ...; install `httpx2` instead.", DeprecationWarning, stacklevel=1
        )
        warnings.warn("an unrelated deprecation", DeprecationWarning, stacklevel=1)
        warnings.warn("install httpx2 soon", UserWarning, stacklevel=1)
    assert [str(w.message) for w in seen] == ["an unrelated deprecation", "install httpx2 soon"]
    # the filter was scoped to the import: it is not in the active filters now
    assert not any(f[1] is not None and "httpx2" in f[1].pattern for f in warnings.filters)


# --------------------------------------------------------------------- holdout period (M9)


@pytest.fixture
def both(research) -> tuple[dict[str, Config], Path, TestClient]:
    cfgs, root = research
    build_artifacts(root, cfgs, period="holdout")
    app = create_app(
        discover(cfgs["A"], cfgs["B"]), discover(cfgs["A"], cfgs["B"], period="holdout")
    )
    return cfgs, root, TestClient(app)


def test_development_remains_the_default_and_unchanged(both):
    _, _, c = both
    dev = c.get("/forecasts/SPY").json()
    explicit = c.get("/forecasts/SPY", params={"period": "development"}).json()
    assert dev == explicit
    assert max(r["origin"] for r in dev["items"]) < str(HOLDOUT.date())
    assert dev["provenance"]["period"] == "development"
    assert dev["provenance"]["development_only"] is True
    assert c.get("/health").json()["periods_available"] == ["development", "holdout"]


def test_holdout_period_serves_only_holdout_origins(both):
    _, _, c = both
    r = c.get("/forecasts/SPY", params={"period": "holdout"}).json()
    origins = [x["origin"] for x in r["items"]]
    assert origins and min(origins) >= str(HOLDOUT.date())
    assert r["provenance"]["period"] == "holdout"
    assert r["provenance"]["development_only"] is False
    assert all("-holdout/" in x for x in r["provenance"]["artifact"][:-1])
    var = c.get("/risk/var/SPY", params={"period": "holdout"}).json()["items"]
    assert var and min(x["origin"] for x in var) >= str(HOLDOUT.date())
    rets = c.get("/backtest/returns", params={"period": "holdout"}).json()
    assert rets["provenance"]["artifact"].startswith("holdout-")
    summary = c.get("/backtest/summary", params={"period": "holdout"}).json()
    assert summary["windows"] == []  # no crisis-window diagnostics in the holdout run
    prov = c.get("/provenance", params={"period": "holdout"}).json()
    assert prov["period"] == "holdout" and prov["development_only"] is False
    assert all(x["includes_holdout"] is True for x in prov["artifacts"])
    assert c.get("/charts/nav.svg", params={"period": "holdout"}).status_code == 200


def test_as_of_respects_the_period_and_never_returns_a_later_forecast(both):
    _, _, c = both
    after = "2023-08-15"
    r = c.get("/forecasts/SPY/as_of", params={"date": after, "period": "holdout"})
    assert r.status_code == 200
    for item in r.json()["items"]:
        assert str(HOLDOUT.date()) <= item["origin"] <= after
    before = c.get("/forecasts/SPY/as_of", params={"date": "2023-05-01", "period": "holdout"})
    assert before.status_code == 422 and "period=development" in before.json()["detail"]
    dev = c.get("/forecasts/SPY/as_of", params={"date": after})
    assert dev.status_code == 422 and "period=holdout" in dev.json()["detail"]


def test_holdout_findings_are_tied_to_holdout_artifacts(both):
    _, _, c = both
    f = c.get("/findings", params={"period": "holdout"}).json()
    assert f["period"] == "holdout"
    assert f["status"] == "stale" and f["items"] == []  # synthetic ids differ from the real run
    assert f["artifacts"]["evaluation"].startswith("holdout-")


def test_periods_refuse_each_others_artifacts(both):
    cfgs, root, _ = both
    rob = [x.artifact_id for x in discover(cfgs["A"], cfgs["B"]).robustness]
    assert rob and not any("holdout" in x for x in rob)
    hdir = root / "predictions" / f"A-{cfgs['A'].config_hash()[:12]}-holdout" / "rw"
    _edit_manifest(hdir, includes_holdout=False)
    with pytest.raises(ArtifactError, match="not marked as a holdout artifact"):
        discover(cfgs["A"], cfgs["B"], period="holdout")
    _edit_manifest(_pred_dir(root, cfgs["A"], "rw"), includes_holdout=True)
    with pytest.raises(ArtifactError, match="not marked development-only"):
        discover(cfgs["A"], cfgs["B"])


def test_create_app_checks_the_period_of_each_set(both):
    cfgs, _, _ = both
    dev = discover(cfgs["A"], cfgs["B"])
    hold = discover(cfgs["A"], cfgs["B"], period="holdout")
    with pytest.raises(ArtifactError):
        create_app(hold)
    with pytest.raises(ArtifactError):
        create_app(dev, dev)


# ----------------------------------------------------- milestone 10 additions


def test_health_reports_market_asset_and_demo_flag(client, research):
    cfgs, _ = research
    h = client.get("/health").json()
    assert h["market_asset"] == cfgs["A"].strategy.asset
    assert h["demo"] is False
    p = client.get("/provenance").json()
    assert p["demo"] is False
    assert p["governance"] is None  # these are not the artifacts the release record names


def test_integrity_rehashes_every_listed_file_and_reports_tampering(research):
    from volengine.api.artifacts import verify_all

    cfgs, root = research
    c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    r = c.get("/provenance/integrity").json()
    assert r["mismatches"] == 0
    assert r["files_checked"] == sum(a["files"] for a in r["artifacts"]) > 0
    # Tamper with one listed file after start-up: re-hashing must find exactly that file.
    target = next((root / "backtest").glob("*/stats.parquet"))
    target.write_bytes(target.read_bytes() + b"\0")
    report = verify_all(c.app.state.periods["development"][0])
    assert report["mismatches"] == 1 and report["ok"] is False
    # (The test fixture's snapshot manifest is minimal, so the snapshot row reports that it
    # could not be verified; the artifact rows are what this test checks.)
    bad = [a for a in report["artifacts"] if a["mismatched"] and a["group"] != "snapshot"]
    assert len(bad) == 1 and bad[0]["group"] == "backtest"
    assert bad[0]["mismatched"] == ["stats.parquet"]


def test_coverage_and_sensitivity_endpoints(client):
    cov = client.get("/models/coverage", params={"view": "A"}).json()
    assert set(cov) >= {"coverage", "exclusions", "notes", "provenance"}
    sens = client.get("/backtest/sensitivity", params={"view": "A"}).json()
    assert set(sens) >= {"grid", "financing", "notes"}
    assert any("Lag 0 is not executable" in n for n in sens["notes"])
    assert client.get("/backtest/sensitivity", params={"view": "C"}).status_code == 422


def test_backtest_summary_serves_the_stored_strategy_settings(client):
    b = client.get("/backtest/summary").json()
    assert "strategy" in b  # copied from the backtest manifest; null when not recorded


def test_var_coverage_quotes_the_stored_conventions(client):
    v = client.get("/risk/var/coverage").json()
    assert "conventions" in v and isinstance(v["conventions"], dict)


def test_demo_mode_hides_research_narrative_and_governance(research):
    from unittest import mock

    import volengine.api.app as api_app

    cfgs, _ = research
    with mock.patch.object(api_app, "is_synthetic", lambda m: True):
        c = TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
    assert c.get("/health").json()["demo"] is True
    p = c.get("/provenance").json()
    assert p["demo"] is True and p["governance"] is None
    assert c.get("/findings").status_code == 404
    notes = " ".join(c.get("/backtest/summary").json()["notes"])
    assert "BACKTESTING.md 12.2" not in notes  # a finding of the real run
    real = " ".join(client_notes(cfgs))
    assert "BACKTESTING.md 12.2" in real  # shown for the real development artifacts


def client_notes(cfgs) -> list[str]:
    return (
        TestClient(create_app(discover(cfgs["A"], cfgs["B"])))
        .get("/backtest/summary")
        .json()["notes"]
    )


def test_governance_is_tied_to_its_artifacts():
    from volengine.api import findings

    g = findings.GOVERNANCE
    assert findings.governance("other-snapshot", dict(g.artifacts)) is None
    assert findings.governance(g.snapshot, None) is None
    assert findings.governance(g.snapshot, {**g.artifacts, "var": "x"}) is None
    served = findings.governance(g.snapshot, dict(g.artifacts))
    assert served and len(served["items"]) == len(g.items)
