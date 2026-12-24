"""Walk-forward harness: leakage, truncation, eligibility, determinism and storage.

The synthetic panel of ``test_features_build`` (260 sessions, late XLRE and
XLC listings, a price gap, a missing VIX close) is run with a short history
requirement so that the schedule, late entry and storage can be exercised.
"""

import numpy as np
import pandas as pd
import pytest

from tests.test_features_build import CALENDAR, N, panel
from volengine.config import load_config
from volengine.features.build import FeatureSet, build_features, returns_wide
from volengine.features.target import build_targets
from volengine.models.baselines import baseline_models
from volengine.validation import walkforward as wf
from volengine.validation.splits import build_schedule

MIN_ROWS, TAIL = 60, 20


@pytest.fixture
def cfg(raw_config_a, write_config, tmp_path):
    raw = dict(raw_config_a)
    raw["validation"] = {**raw["validation"], "min_train_rows": MIN_ROWS, "validation_tail": TAIL}
    raw["paths"] = {**raw["paths"], "artifacts_dir": str(tmp_path / "artifacts")}
    raw["data"] = {**raw["data"], "snapshot_id": None}
    return load_config(write_config(raw, "wf.yaml"))


def feature_set(cfg, prices, vix, calendar) -> FeatureSet:
    features = build_features(prices, vix, calendar, cfg.data, 252)
    targets = build_targets(
        returns_wide(prices, calendar, list(cfg.data.tickers)), prices[["date", "ticker"]], 5, 252
    )
    return FeatureSet(features, targets)


def run_all(cfg, prices, vix, calendar):
    return wf.run_walkforward(
        cfg, feature_set(cfg, prices, vix, calendar), calendar, baseline_models(cfg)
    )


@pytest.fixture
def inputs(cfg):
    return panel(cfg.data.tickers)


@pytest.fixture
def runs(cfg, inputs):
    prices, vix = inputs
    return run_all(cfg, prices, vix, CALENDAR)


def by_model(runs):
    return {r.model: r for r in runs}


def test_every_row_has_a_forecast_or_a_reason(runs, inputs):
    prices, _ = inputs
    for run in runs:
        assert len(run.predictions) + len(run.no_forecast) == len(prices)
        keys = pd.concat([run.predictions[["ticker", "date"]], run.no_forecast[["ticker", "date"]]])
        assert not keys.duplicated().any()
        assert set(run.no_forecast["reason"]) <= set(wf.REASONS)
        assert list(run.predictions.columns) == wf.PREDICTION_COLUMNS


def test_forecasts_are_out_of_sample_with_matured_training_labels(runs):
    for run in runs:
        p = run.predictions
        assert len(p) > 0
        assert (p["refit_date"] <= p["date"]).all()
        assert (p["train_last_target_end"] <= p["refit_date"]).all()
        assert (p["V"] > 0).all() and np.isfinite(p["V"]).all()
        assert (p["train_rows"] >= MIN_ROWS).all()


def test_origins_without_targets_are_forecast_including_the_last_session(runs):
    for run in runs:
        last = run.predictions[run.predictions["date"] == CALENDAR[-1]]
        assert "SPY" in set(last["ticker"]), run.model


def test_late_listed_asset_enters_only_when_it_has_enough_rows(cfg, inputs, runs):
    prices, vix = inputs
    fs = feature_set(cfg, prices, vix, CALENDAR)
    refits = build_schedule(fs.features, fs.targets, CALENDAR, 21, MIN_ROWS)
    entry = next(r.date for r in refits if "XLRE" in r.active)
    assert entry > refits[0].date  # XLRE listed at row 40; it is not active at the anchor
    for run in runs:
        xlre = run.predictions[run.predictions["ticker"] == "XLRE"]
        assert xlre["date"].min() >= entry
        assert (xlre["train_rows"] >= MIN_ROWS).all()
        nf = run.no_forecast
        before = nf[
            (nf["ticker"] == "XLRE") & (nf["date"] >= refits[0].date) & (nf["date"] < entry)
        ]
        assert set(before["reason"]) == {wf.ASSET_NOT_ELIGIBLE}
        assert "XLC" not in set(run.predictions["ticker"])  # never reaches 60 rows here


@pytest.mark.parametrize("cut", [205, 219, 230, 248])  # refits at 199, 220, 241
def test_changing_future_data_never_changes_past_forecasts(cfg, inputs, runs, cut):
    prices, vix = inputs
    later = prices["date"] > CALENDAR[cut]
    shocked = prices.copy()
    shocked.loc[later, "log_return"] *= -3.0
    shocked.loc[later, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.9
    shocked.loc[later, "volume"] *= 4.0
    shocked_vix = vix.copy()
    shocked_vix.loc[shocked_vix["date"] > CALENDAR[cut], "vix_close"] = 75.0
    moved = by_model(run_all(cfg, shocked, shocked_vix, CALENDAR))
    for run in runs:
        old = run.predictions[run.predictions["date"] <= CALENDAR[cut]].reset_index(drop=True)
        new = moved[run.model].predictions
        new = new[new["date"] <= CALENDAR[cut]].reset_index(drop=True)
        pd.testing.assert_frame_equal(old, new, check_exact=True)
        assert len(old) > 0


@pytest.mark.parametrize("cut", [199, 215, 241, N - 2])
def test_truncated_data_gives_identical_forecasts(cfg, inputs, runs, cut):
    prices, vix = inputs
    end = CALENDAR[cut]
    short = by_model(
        run_all(cfg, prices[prices["date"] <= end], vix[vix["date"] <= end], CALENDAR[: cut + 1])
    )
    for run in runs:
        old = run.predictions[run.predictions["date"] <= end].reset_index(drop=True)
        new = short[run.model].predictions.reset_index(drop=True)
        # Truncation changes array sizes, and OpenBLAS (Linux) may round the last
        # bits of least-squares fits differently for different sizes. A look-ahead
        # leak would move forecasts far more than one part in 10^12.
        pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=1e-12, atol=0.0)
        old_nf = run.no_forecast[run.no_forecast["date"] <= end].reset_index(drop=True)
        pd.testing.assert_frame_equal(old_nf, short[run.model].no_forecast.reset_index(drop=True))


def test_targets_of_forecast_origins_are_never_read(cfg, inputs):
    """Forecast eligibility does not need the target: wiping every target that
    is not yet mature at each refit changes no forecast."""
    prices, vix = inputs
    fs = feature_set(cfg, prices, vix, CALENDAR)
    base = wf.run_walkforward(cfg, fs, CALENDAR, baseline_models(cfg))
    targets = fs.targets.copy()
    refits = build_schedule(fs.features, fs.targets, CALENDAR, 21, MIN_ROWS)
    # Corrupt rvar of every row whose label matures after the last refit date.
    late = targets["target_end_date"] > refits[-1].date
    targets.loc[late, "rvar"] = 1e6
    other = wf.run_walkforward(
        cfg, FeatureSet(fs.features, targets), CALENDAR, baseline_models(cfg)
    )
    for a, b in zip(base, other, strict=True):
        pd.testing.assert_frame_equal(a.predictions, b.predictions, check_exact=True)


def test_repeat_runs_are_identical(cfg, inputs, runs):
    prices, vix = inputs
    again = run_all(cfg, prices, vix, CALENDAR)
    for a, b in zip(runs, again, strict=True):
        pd.testing.assert_frame_equal(a.predictions, b.predictions, check_exact=True)
        pd.testing.assert_frame_equal(a.no_forecast, b.no_forecast, check_exact=True)
        pd.testing.assert_frame_equal(a.fits, b.fits, check_exact=True)


def test_ewma_state_is_updated_daily_inside_each_block(runs):
    ewma = by_model(runs)["ewma"].predictions
    spy = ewma[ewma["ticker"] == "SPY"]
    first_block = spy[spy["refit_date"] == spy["refit_date"].min()]
    assert first_block["V"].nunique() == len(first_block)


def test_har_fits_report_rank_and_conditioning(runs):
    fits = by_model(runs)["har"].fits
    assert set(fits["status"]) == {"ok"}
    assert (fits["rank"] == 4).all()
    assert (fits["condition"] >= 1).all()
    pooled = by_model(runs)["har_pooled"].fits
    assert (pooled["unit"] == "*").all()


# --- storage ------------------------------------------------------------------------

MANIFEST = {"feature_set_id": "A-test-dev", "dataset_sha256": "0" * 64, "snapshot_id": "snap"}


def test_store_is_write_once_and_verified(cfg, runs):
    run = runs[0]
    directory, written = wf.write_model_run(cfg, MANIFEST, run)
    assert written
    assert wf.write_model_run(cfg, MANIFEST, run) == (directory, False)
    loaded = wf.load_model_run(cfg, run.model)
    pd.testing.assert_frame_equal(loaded.predictions, run.predictions, check_exact=True)
    assert wf.stored_models(cfg) == [run.model]
    altered = wf.ModelRun(
        run.model,
        run.role,
        run.predictions.assign(V=run.predictions["V"] * 1.01),
        run.no_forecast,
        run.fits,
        run.seconds,
    )
    with pytest.raises(wf.PredictionStoreError, match="different content"):
        wf.write_model_run(cfg, MANIFEST, altered)
    path = directory / "predictions.parquet"
    path.write_bytes(path.read_bytes()[:-4] + b"oops")
    with pytest.raises(wf.PredictionStoreError, match="does not match"):
        wf.load_model_run(cfg, run.model)


def test_missing_store_is_reported(cfg):
    with pytest.raises(wf.PredictionStoreError, match="no stored predictions"):
        wf.load_model_run(cfg, "rw")
    assert wf.stored_models(cfg) == []
