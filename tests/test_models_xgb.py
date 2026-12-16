"""XGBoost: targets, smearing, nested chronological tuning, tiers, leakage, storage.

Conventions under test are in ``docs/XGBOOST.md``. The synthetic panel of
``test_features_build`` (late XLRE and XLC listings) runs with a 60-row history
requirement, a 20-session tail and a small grid so the tests stay fast. No test
requires XGBoost to forecast well.
"""

import json
import types

import numpy as np
import pandas as pd
import pytest
import xgboost

from tests.test_features_build import CALENDAR, N, panel
from tests.test_validation_walkforward import MIN_ROWS, TAIL, cfg, feature_set  # noqa: F401
from volengine.features.build import TIERS
from volengine.models import xgb as X
from volengine.models.robustness import HarRolling
from volengine.validation import walkforward as wf
from volengine.validation.splits import build_schedule, validation_split

SMALL = types.SimpleNamespace(
    max_depth=[2, 3],
    min_child_weight=[10, 50],
    learning_rate=[0.1],
    subsample=0.8,
    colsample_bytree=0.8,
    max_rounds=40,
    early_stopping_rounds=5,
    reselect_every=63,  # every third refit: refits 0 and 3 reselect, 1 and 2 do not
)


def model(name="xgb_full", role="primary", tier="full", pooled=True, target="log_rv", **kw):
    return X.Xgb(name, role, tier, pooled, target, SMALL, 7, tail_sessions=TAIL, **kw)


def run(cfg, models, prices=None, vix=None, calendar=CALENDAR):  # noqa: F811
    if prices is None:
        prices, vix = panel(cfg.data.tickers)
    return wf.run_walkforward(cfg, feature_set(cfg, prices, vix, calendar), calendar, models)


def records(run_):
    return [json.loads(c) for c in run_.fits["coefficients"]]


@pytest.fixture
def runs(cfg):  # noqa: F811
    return {
        r.model: r
        for r in run(
            cfg,
            [
                model(),
                model("xgb_close_asset", "secondary", "close", False, "log_ratio"),
            ],
        )
    }


# --- targets, inverse transform and smearing ---------------------------------------


def test_target_forms_and_inverse_transformation():
    frame = pd.DataFrame({"rvar": [0.04, 0.09], "rv_22": [0.25, 0.5]})
    y, o = X.target_and_offset(frame, "log_rv")
    assert y == pytest.approx(np.log(np.sqrt([0.04, 0.09]))) and (o == 0).all()
    y, o = X.target_and_offset(frame, "log_ratio")
    assert y == pytest.approx(np.log(np.sqrt([0.04, 0.09]) / [0.25, 0.5]))
    assert o == pytest.approx(np.log([0.25, 0.5]))
    # Inverse with c = 1 recovers RVar exactly; c scales it.
    assert X.inverse(y, o, 1.0) == pytest.approx([0.04, 0.09])
    assert X.inverse(y, o, 1.3) == pytest.approx([0.052, 0.117])
    # The offset needs no target: forecasting rows have no rvar.
    y, o = X.target_and_offset(frame.drop(columns="rvar"), "log_ratio")
    assert y is None and o == pytest.approx(np.log([0.25, 0.5]))
    with pytest.raises(ValueError):
        X.target_and_offset(frame, "rv")


def test_smearing_by_hand_and_qlike_optimal_scale():
    rvar = np.array([0.02, 0.05, 0.01, 0.08])
    log_vol = np.array([-2.0, -1.6, -2.3, -1.4])
    by_hand = np.mean(rvar / np.exp(2 * log_vol))
    c = X.smearing(rvar, log_vol)
    assert c == pytest.approx(by_hand)
    base = np.exp(2 * log_vol)
    at_c = X.qlike(rvar, c * base)
    for k in (0.8, 0.95, 1.05, 1.25):  # smearing is the tail-QLIKE-optimal scale
        assert at_c < X.qlike(rvar, k * c * base)


def test_qlike_by_hand():
    rvar, v = np.array([0.04, 0.01]), np.array([0.02, 0.01])
    assert X.qlike(rvar, v) == pytest.approx(np.mean([2 - np.log(2) - 1, 0.0]))


# --- grid, selection, cadence -------------------------------------------------------


def test_grid_order_and_tie_break():
    frozen = types.SimpleNamespace(
        max_depth=[4, 2, 3], min_child_weight=[10, 50], learning_rate=[0.1, 0.03]
    )
    points = X.grid(frozen)
    assert len(points) == 12
    assert points[0] == X.GridPoint(2, 50.0, 0.03) and points[-1] == X.GridPoint(4, 10.0, 0.1)
    assert X.select([{"tail_qlike": 0.3}, {"tail_qlike": 0.2}, {"tail_qlike": 0.2}]) == 1
    assert X.select([{"tail_qlike": 0.2}, {"tail_qlike": 0.2}]) == 0


def test_reselection_cadence_and_late_listed_asset(runs):
    pooled = records(runs["xgb_full"])
    assert [r["reselected"] for r in pooled] == [True, False, False]
    assert [len(r["candidates"]) for r in pooled] == [4, 1, 1]
    assert {r["grid_date"] for r in pooled} == {str(runs["xgb_full"].fits["refit_date"][0].date())}
    per = runs["xgb_close_asset"].fits.assign(info=records(runs["xgb_close_asset"]))
    first_refit = per["refit_date"].min()
    for _, row in per.iterrows():
        first_of_unit = row["refit_date"] == per.loc[per["unit"] == row["unit"], "refit_date"].min()
        assert row["info"]["reselected"] == (row["refit_date"] == first_refit or first_of_unit)
    xlre = per[per["unit"] == "XLRE"]
    assert len(xlre) == 1 and xlre["refit_date"].iloc[0] > first_refit  # late listing
    assert xlre["info"].iloc[0]["reselected"] and len(xlre["info"].iloc[0]["candidates"]) == 4
    assert "XLC" not in set(per["unit"])  # never reaches 60 eligible rows here


# --- nested chronological split ---------------------------------------------------------


def test_pooled_split_matches_validation_split_by_dates(cfg, runs):  # noqa: F811
    prices, vix = panel(cfg.data.tickers)
    fs = feature_set(cfg, prices, vix, CALENDAR)
    refits = build_schedule(fs.features, fs.targets, CALENDAR, 21, MIN_ROWS)
    for refit, info in zip(refits, records(runs["xgb_full"]), strict=True):
        split = validation_split(fs.features, fs.targets, refit, CALENDAR, TAIL, 5)
        r = CALENDAR.get_loc(refit.date)
        assert info["tail_last"] == str(CALENDAR[r - 5].date())
        assert info["tail_first"] == str(CALENDAR[r - 5 - TAIL + 1].date())
        assert info["tail_rows"] == int(split.tail.sum())
        assert info["fit_rows"] == int(split.fit.sum())
        # Inner purge: every fitting label is known by the first tail origin.
        assert pd.Timestamp(info["fit_last_target_end"]) <= pd.Timestamp(info["tail_first"])
        # By dates: every tail date holds all of that date's training rows (all assets).
        dates = fs.features["date"]
        tail_dates = dates[split.tail].unique()
        on_tail_dates = dates.isin(tail_dates).to_numpy()
        from volengine.validation.splits import training_mask

        train = training_mask(fs.features, fs.targets, refit)
        assert (split.tail == (train & on_tail_dates)).all()
        assert not (split.fit & on_tail_dates).any()


def test_xgboost_sees_only_fit_portion_tail_and_matured_rows(cfg, monkeypatch):  # noqa: F811
    """Early stopping evaluates on the tail only; the final model uses all training rows."""
    calls = []
    original = xgboost.train

    def spy(params, dtrain, num_boost_round, evals=(), early_stopping_rounds=None, **kw):
        calls.append(
            {
                "train": dtrain.num_row(),
                "eval": [d.num_row() for d, _ in evals],
                "es": early_stopping_rounds,
                "rounds": num_boost_round,
                "names": list(dtrain.feature_names),
                "nthread": params["nthread"],
                "seed": params["seed"],
            }
        )
        return original(
            params,
            dtrain,
            num_boost_round,
            evals=evals,
            early_stopping_rounds=early_stopping_rounds,
            **kw,
        )

    monkeypatch.setattr(xgboost, "train", spy)
    (r,) = run(cfg, [model()])
    infos = records(r)
    inner = [c for c in calls if c["es"] is not None]
    final = [c for c in calls if c["es"] is None]
    assert len(inner) == 4 + 1 + 1 and len(final) == 3
    expected_inner = [(i["fit_rows"], i["tail_rows"]) for i in infos for _ in i["candidates"]]
    assert [(c["train"], c["eval"][0]) for c in inner] == expected_inner
    assert all(
        c["es"] == SMALL.early_stopping_rounds and c["rounds"] == SMALL.max_rounds for c in inner
    )
    assert [c["train"] for c in final] == [i["final_rows"] for i in infos]
    assert [c["rounds"] for c in final] == [i["n_rounds"] for i in infos]
    assert all(c["eval"] == [] for c in final)
    assert all(c["names"] == TIERS["full"] for c in calls)
    assert all(c["nthread"] == 1 and c["seed"] == 7 for c in calls)
    assert all(1 <= i["n_rounds"] <= SMALL.max_rounds for i in infos)


def test_selection_uses_no_label_unknown_at_the_refit(cfg):  # noqa: F811
    """Corrupting every label that matures after a refit changes nothing about that
    refit's tuning (candidates, tail QLIKE, smearing) or its forecasts."""
    prices, vix = panel(cfg.data.tickers)
    fs = feature_set(cfg, prices, vix, CALENDAR)
    base = wf.run_walkforward(cfg, fs, CALENDAR, [model()])[0]
    refits = build_schedule(fs.features, fs.targets, CALENDAR, 21, MIN_ROWS)
    targets = fs.targets.copy()
    late = targets["target_end_date"] > refits[0].date
    targets.loc[late, "rvar"] *= 50.0
    other = wf.run_walkforward(cfg, type(fs)(fs.features, targets), CALENDAR, [model()])[0]
    assert records(base)[0] == records(other)[0]
    first_block = base.predictions["refit_date"] == refits[0].date
    pd.testing.assert_frame_equal(
        base.predictions[first_block].reset_index(drop=True),
        other.predictions[other.predictions["refit_date"] == refits[0].date].reset_index(drop=True),
        check_exact=True,
    )
    assert records(base)[1] != records(other)[1]  # later refits do see them


# --- tiers, per-asset isolation, encoding, VIX lag -----------------------------------------


def test_feature_tiers_by_column_list():
    assert model(tier="close").columns == TIERS["close"] and len(TIERS["close"]) == 11
    assert model(tier="ohlc").columns == TIERS["ohlc"] and len(TIERS["ohlc"]) == 15
    assert model(tier="full").columns == TIERS["full"] and len(TIERS["full"]) == 23
    assert TIERS["ohlc"][:11] == TIERS["close"] and TIERS["full"][:15] == TIERS["ohlc"]


def test_per_asset_units_hold_one_asset(cfg, monkeypatch):  # noqa: F811
    seen = []
    original = X.Xgb._fit_unit

    def spy(self, unit, rows, refit_date):
        seen.append((unit, set(rows["ticker"])))
        return original(self, unit, rows, refit_date)

    monkeypatch.setattr(X.Xgb, "_fit_unit", spy)
    run(cfg, [model("xgb_full_asset", "secondary", "full", False)])
    assert seen and all(tickers == {unit} for unit, tickers in seen)


def test_asset_encoding_design():
    tickers = ("SPY", "XLB", "XLC")
    m = model("xgb_full_enc", "robustness", asset_encoding=tickers)
    assert m.columns == [*TIERS["full"], "asset_SPY", "asset_XLB", "asset_XLC"]
    frame = pd.DataFrame({c: 1.0 for c in TIERS["full"]}, index=range(3)).assign(
        ticker=["XLB", "SPY", "XLB"]
    )
    onehot = m.design(frame)[:, -3:]
    assert (onehot == [[0, 1, 0], [1, 0, 0], [0, 1, 0]]).all()
    assert (model().design(frame).shape[1]) == 23  # the frozen models carry no identifier


def test_lagged_vix_variant_uses_previous_session_vix(cfg):  # noqa: F811
    prices, vix = panel(cfg.data.tickers)
    fs = feature_set(cfg, prices, vix, CALENDAR)
    m = model("xgb_full_vixlag", "robustness", "full_vixlag")
    assert "vix_lag1" in m.columns and "vix" not in m.columns
    spy = fs.features[fs.features["ticker"] == "SPY"].reset_index(drop=True)
    t = 150
    assert spy["vix_lag1"].iloc[t] == spy["vix"].iloc[t - 1]
    (r,) = run(cfg, [m])
    assert len(r.predictions) > 0 and set(r.predictions["tier"]) == {"full_vixlag"}


def test_missing_inputs_are_never_passed_to_xgboost():
    frame = pd.DataFrame({c: 1.0 for c in TIERS["close"]}, index=range(2))
    frame.loc[1, "rv_5"] = np.nan
    with pytest.raises(AssertionError, match="non-finite input"):
        model(tier="close").design(frame)


# --- leakage, truncation, determinism, storage ---------------------------------------------


def test_origins_without_targets_are_forecast(runs):
    p = runs["xgb_full"].predictions
    assert p["date"].max() == CALENDAR[-1]
    assert (p["date"] >= p["refit_date"]).all()
    assert (p["train_last_target_end"] <= p["refit_date"]).all()


@pytest.mark.parametrize("cut", [205, 230])  # refits at 199, 220, 241
def test_changing_future_data_never_changes_past_forecasts(cfg, runs, cut):  # noqa: F811
    prices, vix = panel(cfg.data.tickers)
    later = prices["date"] > CALENDAR[cut]
    shocked = prices.copy()
    shocked.loc[later, "log_return"] *= -3.0
    shocked.loc[later, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.9
    shocked_vix = vix.copy()
    shocked_vix.loc[shocked_vix["date"] > CALENDAR[cut], "vix_close"] = 75.0
    moved = {
        r.model: r
        for r in run(
            cfg,
            [model(), model("xgb_close_asset", "secondary", "close", False, "log_ratio")],
            shocked,
            shocked_vix,
        )
    }
    for name, r in runs.items():
        old = r.predictions[r.predictions["date"] <= CALENDAR[cut]].reset_index(drop=True)
        new = moved[name].predictions
        new = new[new["date"] <= CALENDAR[cut]].reset_index(drop=True)
        assert len(old) > 0
        pd.testing.assert_frame_equal(old, new, check_exact=True)
        done = r.fits["refit_date"] <= CALENDAR[cut]
        moved_fits = moved[name].fits
        pd.testing.assert_frame_equal(
            r.fits[done].reset_index(drop=True),
            moved_fits[moved_fits["refit_date"] <= CALENDAR[cut]].reset_index(drop=True),
        )


@pytest.mark.parametrize("cut", [215, N - 2])
def test_truncated_data_gives_identical_forecasts(cfg, runs, cut):  # noqa: F811
    prices, vix = panel(cfg.data.tickers)
    end = CALENDAR[cut]
    short = {
        r.model: r
        for r in run(
            cfg,
            [model(), model("xgb_close_asset", "secondary", "close", False, "log_ratio")],
            prices[prices["date"] <= end],
            vix[vix["date"] <= end],
            CALENDAR[: cut + 1],
        )
    }
    for name, r in runs.items():
        old = r.predictions[r.predictions["date"] <= end].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            old, short[name].predictions.reset_index(drop=True), check_exact=True
        )


def test_repeat_runs_are_bit_identical(cfg, runs):  # noqa: F811
    again = {
        r.model: r
        for r in run(
            cfg, [model(), model("xgb_close_asset", "secondary", "close", False, "log_ratio")]
        )
    }
    for name, r in runs.items():
        pd.testing.assert_frame_equal(r.predictions, again[name].predictions, check_exact=True)
        pd.testing.assert_frame_equal(r.fits, again[name].fits, check_exact=True)


def test_prediction_storage_and_metadata(cfg, runs):  # noqa: F811
    r = runs["xgb_full"]
    p = r.predictions
    assert list(p.columns) == [*wf.PREDICTION_COLUMNS, *X.EXTRA_COLUMNS]
    assert set(p["role"]) == {"primary"} and set(runs["xgb_close_asset"].predictions["role"]) == {
        "secondary"
    }
    assert set(p["tier"]) == {"full"} and set(p["target"]) == {"log_rv"}
    assert (p["V"] > 0).all() and (p["smear"] > 0).all() and (p["n_rounds"] >= 1).all()
    assert (p["train_rows_used"] == p["train_rows"]).all()
    assert (p["grid_date"] <= p["refit_date"]).all()
    infos = records(r)
    by_refit = {f: i for f, i in zip(r.fits["refit_date"], infos, strict=True)}
    for _, row in p.drop_duplicates("refit_date").iterrows():
        info = by_refit[row["refit_date"]]
        assert row["n_rounds"] == info["n_rounds"] and row["smear"] == info["smear"]
        assert row["max_depth"] == info["selected"]["max_depth"]
        assert sum(info["importance"].values()) == pytest.approx(1.0)
    directory, written = wf.write_model_run(cfg, _manifest(cfg), r)
    assert written
    loaded = wf.load_model_run(cfg, "xgb_full")
    pd.testing.assert_frame_equal(loaded.predictions, p, check_exact=True)
    stored = json.loads((directory / "manifest.json").read_text())
    assert stored["schema_version"] == wf.PREDICTIONS_SCHEMA_VERSION_EXTRA
    assert stored["extra_columns"] == list(X.EXTRA_COLUMNS)


def _manifest(cfg):  # noqa: F811
    return {"feature_set_id": "A-test-dev", "dataset_sha256": "0" * 64, "snapshot_id": "test"}


# --- rolling window, model set ---------------------------------------------------------------


def test_rolling_window_restricts_training_rows(cfg):  # noqa: F811
    assert wf.window_start(CALENDAR, CALENDAR[200], 5, 80) == CALENDAR[200 - 5 - 79]
    (xr, hr) = run(cfg, [model("xgb_full_rolling", "robustness", train_window=80), HarRolling(80)])
    (xe,) = run(cfg, [model()])
    assert (xr.predictions["train_rows_used"] <= xe.predictions["train_rows_used"]).all()
    assert (xr.fits["n_rows"].iloc[-1]) < xe.fits["n_rows"].iloc[-1]
    for refit, info in zip(xr.fits["refit_date"], records(xr), strict=True):
        assert pd.Timestamp(info["fit_first"]) >= wf.window_start(CALENDAR, refit, 5, 80)
    assert hr.model == "har_rolling" and set(hr.predictions["role"]) == {"robustness"}


def test_model_set_before_and_after_the_target_decision(cfg, monkeypatch):  # noqa: F811
    monkeypatch.setattr(X, "TARGET_FORM", None)
    assert [m.name for m in X.xgb_models(cfg)] == ["xgb_full_log_rv", "xgb_full_log_ratio"]
    assert {m.role for m in X.xgb_models(cfg)} == {"robustness"}
    models = {m.name: m for m in X.xgb_models(cfg, target="log_rv")}
    roles = {n: m.role for n, m in models.items()}
    assert roles["xgb_full"] == "primary"
    assert all(
        roles[n] == "secondary"
        for n in ("xgb_close", "xgb_ohlc", "xgb_close_asset", "xgb_full_asset")
    )
    assert all(
        roles[n] == "robustness"
        for n in ("xgb_full_enc", "xgb_full_vixlag", "xgb_full_rolling", "xgb_full_log_ratio")
    )
    assert models["xgb_close_asset"].pooled is False and models["xgb_full"].pooled is True
    assert models["xgb_full_rolling"].train_window == cfg.validation.rolling_rows
    assert models["xgb_full"].reselect_refits == 12  # 252 / 21 with the frozen config
    assert {m.target for m in models.values() if not m.name.startswith("xgb_full_log")} == {
        "log_rv"
    }
