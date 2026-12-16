"""Feature quality report tables."""

from types import SimpleNamespace

import numpy as np

from tests.test_features_build import CALENDAR, GAP, VIX_MISSING, ZERO_VOLUME, panel
from volengine.features import quality
from volengine.features.build import FEATURE_NAMES, FeatureSet, build_features
from volengine.features.target import build_targets


def make(cfg):
    prices, vix = panel(cfg.data.tickers)
    features = build_features(prices, vix, CALENDAR, cfg.data, 252)
    wide = prices.pivot(index="date", columns="ticker", values="log_return").reindex(CALENDAR)
    targets = build_targets(wide, prices[["date", "ticker"]], 5, 252)
    dataset = SimpleNamespace(prices=prices, vix=vix, calendar=CALENDAR)
    return features, targets, dataset


def test_missing_values_after_warm_up_are_each_explained(cfg_a):
    features, _, dataset = make(cfg_a)
    counts, examples = quality.missing_tables(features, dataset)
    assert list(counts["feature"]) == FEATURE_NAMES
    assert (counts["missing"] == counts["warm_up"] + counts["after_warm_up"]).all()
    reasons = set(examples["reason"])
    assert "no valid price on session t" in reasons
    assert "missing price within the feature window" in reasons
    assert "zero volume on session t" in reasons
    assert "VIX missing within the window" in reasons
    assert "missing data for one of the nine cross-section ETFs within the window" in reasons
    gap_day = CALENDAR[GAP[1]]
    row = examples[(examples["ticker"] == GAP[0]) & (examples["date"] == gap_day)]
    own = row[~row["feature"].isin(quality._CROSS | quality._MARKET | quality._VIX)]
    assert set(own["reason"]) == {"no valid price on session t"}
    # XLE is one of the nine, so the cross-sectional features are missing too;
    # SPY's own feature 14 is not affected by XLE.
    assert set(row[row["feature"].isin(quality._CROSS)]["reason"]) == {
        "missing data for one of the nine cross-section ETFs within the window"
    }
    assert not (examples["feature"] == "spy_rv_22").any()
    zero = examples[
        (examples["feature"] == "log_volume_rel_22") & (examples["ticker"] == ZERO_VOLUME[0])
    ]
    assert zero["date"].tolist() == [CALENDAR[ZERO_VOLUME[1]]]
    vix = examples[(examples["feature"] == "vix")]
    assert set(vix["date"]) == {CALENDAR[VIX_MISSING]}
    assert len(vix) == len(cfg_a.data.tickers) - 1  # XLC is not listed yet on that day


def test_target_tables_and_usable_rows(cfg_a):
    features, targets, _dataset = make(cfg_a)
    tables = quality.target_tables(targets, CALENDAR, 5)
    status = tables["status"].set_index("ticker")
    assert (status["beyond_data_end"] == 5).all()
    assert status.loc["XLE", "missing_return"] > 0
    assert tables["offsets"]["sessions"].tolist() == [5]
    usable = quality.usable_rows_table(FeatureSet(features, targets)).set_index("ticker")
    assert usable.loc["all", "full"] == usable.drop(index="all")["full"].sum()
    assert (usable["close"] >= usable["ohlc"]).all()
    assert (usable["ohlc"] >= usable["full"]).all()


def test_first_valid_and_distribution_tables(cfg_a):
    features, _, _ = make(cfg_a)
    first = quality.first_valid_table(features).set_index("feature")
    assert first.loc["rv_22", "SPY"] == CALENDAR[22]
    assert first.loc["rv_22", "XLC"] == CALENDAR[150 + 22]
    dist = quality.distribution_table(features).set_index("feature")
    assert np.isfinite(dist[["mean", "min", "max"]].to_numpy()).all()
    assert (dist.loc["drawdown_66", "max"] <= 0).all()
    defs = quality.definitions_table()
    assert len(defs) == len(FEATURE_NAMES)
    assert defs["close"].sum() == 11 and defs["full"].sum() == 23
