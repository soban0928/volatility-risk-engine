"""Optional smoke test of the read-only API on the real local artifacts.

Not part of the offline test suite: it needs the artifacts named by the two
configs, which are not in git. Run from the repository root:

    uv run python scripts/smoke_api.py
    uv run python scripts/smoke_api.py --config A.yaml --config B.yaml

Every request is checked for its expected status; selected responses are
compared with the stored parquet files. Exits non-zero on the first failure.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

with warnings.catch_warnings():  # Starlette 1.x prefers httpx2 for its test client
    warnings.filterwarnings("ignore", message=r".*install `httpx2` instead.*")
    from fastapi.testclient import TestClient

from volengine.api.app import create_app
from volengine.api.artifacts import discover
from volengine.config import load_config

EXPECTED = [
    ("/health", 200),
    ("/experiments", 200),
    ("/assets", 200),
    ("/models", 200),
    ("/findings", 200),
    ("/provenance", 200),
    ("/forecasts/SPY", 200),
    ("/forecasts/SPY?experiment=B&role=robustness", 200),
    ("/forecasts/SPY/as_of?date=2020-03-15", 200),
    ("/models/metrics?view=B&asset=all", 200),
    ("/models/metrics?role=robustness&asset=all", 200),
    ("/backtest/summary?view=B", 200),
    ("/backtest/returns?view=B_on_A", 200),
    ("/risk/var/SPY?view=B", 200),
    ("/risk/var/coverage", 200),
    ("/risk/var/cuts", 200),
    ("/dashboard", 200),
    ("/charts/var.svg?view=B", 200),
    ("/forecasts/XXX", 404),
    ("/forecasts/SPY?model=har_pooled", 422),
    ("/forecasts/SPY/as_of?date=2025-01-02", 422),
    ("/dashboard/..%2Fapp.py", 404),
]
# Served only when the holdout artifacts of the logged run exist (milestone 9).
EXPECTED_HOLDOUT = [
    ("/health?period=holdout", 200),
    ("/findings?period=holdout", 200),
    ("/provenance?period=holdout", 200),
    ("/forecasts/SPY?period=holdout", 200),
    ("/forecasts/SPY/as_of?date=2025-04-08&period=holdout", 200),
    ("/models/metrics?view=A&asset=SPY&period=holdout", 200),
    ("/models/metrics?role=robustness&asset=all&period=holdout", 200),
    ("/backtest/summary?view=A&period=holdout", 200),
    ("/backtest/returns?view=A&period=holdout", 200),
    ("/risk/var/SPY?period=holdout", 200),
    ("/risk/var/coverage?period=holdout", 200),
    ("/risk/var/cuts?period=holdout", 200),
    ("/charts/nav.svg?period=holdout", 200),
    ("/forecasts/SPY/as_of?date=2024-01-02&period=holdout", 422),
]


def check(ok: bool, message: str) -> None:
    if not ok:
        sys.stderr.write(f"FAIL: {message}\n")
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append")
    args = parser.parse_args()
    paths = args.config or ["configs/experiment_a.yaml", "configs/experiment_b.yaml"]
    t0 = time.perf_counter()
    cfgs = [load_config(p) for p in paths]
    aset = discover(*cfgs)
    hset = None
    if (
        Path(cfgs[0].paths.artifacts_dir) / "features" / f"A-{cfgs[0].config_hash()[:12]}-holdout"
    ).is_dir():
        hset = discover(*cfgs, period="holdout")
    client = TestClient(create_app(aset, hset))
    print(f"start-up {time.perf_counter() - t0:.2f}s (holdout {'loaded' if hset else 'absent'})")
    for url, status in EXPECTED + (EXPECTED_HOLDOUT if hset else []):
        a = time.perf_counter()
        r = client.get(url)
        check(r.status_code == status, f"{url}: {r.status_code} != {status}")
        print(f"{r.status_code} {url:55s} {1000 * (time.perf_counter() - a):7.1f} ms")

    # the as-of answer is the latest stored origin at or before the date
    asof = client.get("/forecasts/SPY/as_of?date=2020-03-15&model=garch").json()["items"][0]
    preds = pd.read_parquet(aset.predictions["A"]["garch"].path("predictions.parquet"))
    spy = preds[preds["ticker"] == "SPY"]
    expected = spy[spy["date"] <= "2020-03-15"]["date"].max()
    check(asof["origin"] == str(expected.date()), "as_of origin")
    check(
        asof["variance_annualised"] == float(spy.loc[spy["date"] == expected, "V"].iloc[0]),
        "as_of value",
    )
    # served forecasts equal the stored values
    served = client.get("/forecasts/SPY?model=garch").json()["items"]
    check([x["variance_annualised"] for x in served] == spy["V"].tolist(), "forecast values")
    # findings are current for the loaded artifacts
    check(client.get("/findings").json()["status"] == "current", "findings status")
    if hset is not None:
        _holdout_checks(client, hset)
    print("smoke test passed")
    return 0


def _holdout_checks(client: TestClient, hset) -> None:
    """Holdout responses equal the stored holdout artifacts and stay inside the period."""
    h = pd.Timestamp(hset.features["A"].manifest["dates"]["holdout_start"])
    preds = pd.read_parquet(hset.predictions["A"]["xgb_full"].path("predictions.parquet"))
    spy = preds[(preds["ticker"] == "SPY") & (preds["date"] >= h)]
    served = client.get("/forecasts/SPY?model=xgb_full&period=holdout").json()["items"]
    check([x["variance_annualised"] for x in served] == spy["V"].tolist(), "holdout forecasts")
    asof = client.get("/forecasts/SPY/as_of?date=2025-04-08&model=xgb_full&period=holdout")
    item = asof.json()["items"][0]
    expected = spy[spy["date"] <= "2025-04-08"]["date"].max()
    check(item["origin"] == str(expected.date()) and expected >= h, "holdout as_of origin")
    m = pd.read_parquet(hset.evaluation.path("A_metrics.parquet"))
    want = m[(m["ticker"] == "SPY") & (m["model"] == "xgb_full")]["qlike"].iloc[0]
    got = client.get("/models/metrics?view=A&asset=SPY&period=holdout").json()["metrics"]
    check([r["qlike"] for r in got if r["model"] == "xgb_full"] == [want], "holdout QLIKE")
    f = client.get("/findings?period=holdout").json()
    check(f["status"] == "current" and f["items"], "holdout findings status")
    dev_f = client.get("/findings").json()
    check(dev_f["period"] == "development" and dev_f["status"] == "current", "dev findings")


if __name__ == "__main__":
    raise SystemExit(main())
