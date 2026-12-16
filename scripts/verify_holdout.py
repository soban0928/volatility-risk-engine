"""Pre-holdout verification, items 5-9 of ``docs/HOLDOUT_PROTOCOL.md`` section 10.

Run after ``features build --holdout`` and ``walkforward --holdout``, before any
holdout result is computed. It compares development rows only: no forecast is
scored against a holdout outcome, and no holdout strategy return or VaR breach
is computed. Exit status 0 means every check passed.

    uv run python scripts/verify_holdout.py --config configs/experiment_a.yaml \
        --config configs/experiment_b.yaml [--var-dir artifacts/var/dev-...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from volengine.config import load_config
from volengine.data.store import load_dataset
from volengine.features.build import load_feature_set
from volengine.validation import walkforward as wf
from volengine.validation.splits import schedule_for

FAILURES: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILURES.append(what)


def features(cfg) -> None:
    """Item 5: full-calendar features and targets equal the development set on ``date < H``."""
    dev = load_feature_set(cfg)
    full = load_feature_set(cfg, include_holdout=True)
    h = load_dataset(cfg).dates.holdout_start
    key = ["ticker", "date"]
    for name in ("features", "targets"):
        d = getattr(dev, name).sort_values(key).reset_index(drop=True)
        f = getattr(full, name)
        f = f[f["date"] < h].sort_values(key).reset_index(drop=True)
        same_cols = list(d.columns) == list(f.columns)
        if name == "targets":
            # Development targets whose window crosses H are 'incomplete' by construction
            # (H2 truncation); compare the rows whose window ends before H.
            mature = d["status"] == "ok"
            d, f = d[mature].reset_index(drop=True), f[mature.to_numpy()].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(d, f, check_exact=True)
            equal = True
        except AssertionError as exc:
            equal = False
            print(str(exc)[:600])
        check(
            same_cols and equal,
            f"{cfg.experiment} {name}: {len(d):,} development rows identical (date < {h.date()})",
        )
    full_rows = full.features
    check(
        full_rows["date"].max() > h and set(full_rows.columns) == set(dev.features.columns),
        f"{cfg.experiment} features: holdout rows present, same {len(dev.features.columns)} "
        f"columns, last {full_rows['date'].max().date()}",
    )


def schedule(cfg) -> None:
    """Item 7: the full schedule equals the development one on development refits, then 21."""
    dev_ds, full_ds = load_dataset(cfg), load_dataset(cfg, include_holdout=True)
    dev_fs, full_fs = load_feature_set(cfg), load_feature_set(cfg, include_holdout=True)
    d = schedule_for(cfg, dev_fs.features, dev_fs.targets, dev_ds.calendar)
    f = schedule_for(cfg, full_fs.features, full_fs.targets, full_ds.calendar)
    d_dates = [r.date for r in d]
    f_dates = [r.date for r in f]
    check(
        f_dates[: len(d_dates)] == d_dates,
        f"{cfg.experiment} schedule: {len(d_dates)} development refits identical "
        f"({d_dates[0].date()} to {d_dates[-1].date()})",
    )
    pos = full_ds.calendar.get_indexer(pd.DatetimeIndex(f_dates))
    check(
        bool((np.diff(pos) == cfg.validation.refit_every).all()),
        f"{cfg.experiment} schedule: {len(f_dates) - len(d_dates)} further refits, every "
        f"{cfg.validation.refit_every} sessions to {f_dates[-1].date()}",
    )


def forecasts(cfg) -> None:
    """Items 6 and 8: training eligibility at every refit; identical development forecasts."""
    h = load_dataset(cfg).dates.holdout_start
    full_models = wf.stored_models(cfg, holdout=True)
    dev_models = wf.stored_models(cfg)
    check(
        set(dev_models) <= set(full_models),
        f"{cfg.experiment}: every development model has a full-calendar run "
        f"({len(dev_models)} development, {len(full_models)} full)",
    )
    key = ["ticker", "date"]
    for model in dev_models:
        if model not in full_models:
            continue
        d = wf.load_model_run(cfg, model)
        f = wf.load_model_run(cfg, model, holdout=True)
        fp = f.predictions
        purge_ok = bool(
            (
                fp["train_last_target_end"].isna()
                | (fp["train_last_target_end"] <= fp["refit_date"])
            ).all()
        )
        check(purge_ok, f"{cfg.experiment}/{model}: every training label matured by its refit")
        dp = d.predictions.sort_values(key).reset_index(drop=True)
        fp = fp[fp["date"].isin(dp["date"].unique())].sort_values(key).reset_index(drop=True)
        drop = [c for c in ("feature_set_id",) if c in dp.columns]
        try:
            pd.testing.assert_frame_equal(
                dp.drop(columns=drop), fp.drop(columns=drop), check_exact=True
            )
            equal = True
        except AssertionError as exc:
            equal = False
            print(str(exc)[:600])
        last = dp["date"].max().date() if len(dp) else None
        check(
            equal,
            f"{cfg.experiment}/{model}: {len(dp):,} development forecasts identical by value "
            f"(origins to {last}, H {h.date()})",
        )
        dn = d.no_forecast.sort_values(key).reset_index(drop=True)
        fn = f.no_forecast[f.no_forecast["date"] < h].sort_values(key).reset_index(drop=True)
        fn = fn[fn["date"] <= dp["date"].max()] if len(dp) else fn
        dn = dn[dn["date"] <= dp["date"].max()] if len(dp) else dn
        check(
            dn[[*key, "reason"]].equals(fn[[*key, "reason"]]),
            f"{cfg.experiment}/{model}: development no-forecast rows identical ({len(dn):,})",
        )


def var_residuals(cfg_a, cfg_b, var_dir: Path) -> None:
    """Item 9: the full run's development-origin VaR equals the stored development VaR.

    The full-calendar forecasts are restricted to development origins, so no
    holdout breach is computed. The stored development VaR row at origin ``t``
    uses residuals from origins before ``t`` only, so it must be reproduced.
    """
    from volengine.backtest import run as R
    from volengine.risk import run as VR
    from volengine.validation import metrics

    stored = pd.read_parquet(var_dir / "forecasts.parquet")
    manifest = json.loads((var_dir / "manifest.json").read_text())
    check(manifest["includes_holdout"] is False, f"{var_dir.name}: development artifact")
    for cfg in (cfg_a, cfg_b):
        exp = R.load_experiment(cfg, extra_models=(), period="full")
        h = exp.holdout_start
        runs = {
            m: type(r)(
                r.model,
                r.role,
                r.predictions[r.predictions["date"] < h].reset_index(drop=True),
                r.no_forecast[r.no_forecast["date"] < h].reset_index(drop=True),
                r.fits,
                r.seconds,
            )
            for m, r in exp.runs.items()
        }
        # As in the development run: only targets whose window ends before H are known.
        known = exp.targets[exp.targets["target_end_date"] < h]
        common, _ = metrics.common_origins([runs[m] for m in R.MODEL_ORDER], known)
        dev_exp = R.Experiment(**{**exp.__dict__, "runs": runs, "common": common})
        mine = stored[(stored["view"] == cfg.experiment)]
        for ticker in mine["ticker"].unique():
            got = VR.asset_var(dev_exp, ticker).frame
            got = got[got["target"] < h]
            want = mine[mine["ticker"] == ticker][got.columns]
            k = ["origin", "model", "method"]
            g = got.sort_values(k).reset_index(drop=True)
            w = want.sort_values(k).reset_index(drop=True)
            try:
                pd.testing.assert_frame_equal(g, w, check_exact=True, check_dtype=False)
                equal = True
            except AssertionError as exc:
                equal = False
                print(str(exc)[:600])
            check(equal, f"VaR {cfg.experiment}/{ticker}: {len(w):,} development rows identical")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--var-dir", type=Path, default=None)
    args = parser.parse_args()
    cfgs = [load_config(p) for p in args.config]
    for cfg in cfgs:
        features(cfg)
        schedule(cfg)
        forecasts(cfg)
    if args.var_dir is not None:
        var_residuals(*cfgs, args.var_dir)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
