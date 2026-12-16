"""Feature assembly and leakage tests (milestone 2, tests 1 to 9).

A synthetic panel stands in for one experiment's clean data: twelve tickers
on a business-day calendar, XLRE and XLC listing part-way through, one price
gap, one zero-volume session and one missing VIX close.
"""

import math

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_raw_set, pin_snapshot
from volengine.data.store import create_snapshot, load_dataset, snapshots_root
from volengine.features import build
from volengine.features.build import (
    ALL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_NAMES,
    TIERS,
    FeatureSetError,
    build_feature_set,
    build_features,
    load_feature_set,
    write_feature_set,
)

A = 252
N = 260
CALENDAR = pd.bdate_range("2020-01-01", periods=N)
INCEPTION = {"XLRE": 40, "XLC": 150}  # first row with a price
GAP = ("XLE", 120)  # row with no price: return at 120 and 121 undefined
ZERO_VOLUME = ("XLU", 200)
VIX_MISSING = 90
OWN = [f.name for f in ALL_FEATURES if f.first_valid_offset is not None]
CROSS = ["spy_rv_22", "xs_mean_rv_22", "xs_dispersion_5", "xs_mean_corr_66"]
VIXF = [
    "vix",
    "vix_rv22_ratio",
    "vix_change_5",
    "vix_lag1",
    "vix_rv22_ratio_lag1",
    "vix_change_5_lag1",
]


def panel(tickers, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long prices in the clean schema's relevant columns, and a VIX table."""
    rng = np.random.default_rng(seed)
    frames = []
    for j, ticker in enumerate(tickers):
        start = INCEPTION.get(ticker, 0)
        n = N - start
        close = 50.0 * (1 + j / 10) * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        open_ = close * np.exp(rng.normal(0, 0.004, n))
        spread = np.abs(rng.normal(0, 0.006, n))
        high = np.maximum(open_, close) * np.exp(spread)
        low = np.minimum(open_, close) * np.exp(-spread)
        volume = rng.integers(1_000_000, 5_000_000, n).astype("float64")
        frame = pd.DataFrame(
            {
                "date": CALENDAR[start:],
                "ticker": ticker,
                "present": True,
                "ohlc_valid": True,
                "adj_open": open_,
                "adj_high": high,
                "adj_low": low,
                "adj_close": close,
                "volume": volume,
            }
        )
        if ticker == GAP[0]:
            row = GAP[1] - start
            frame.loc[row, ["adj_open", "adj_high", "adj_low", "adj_close", "volume"]] = np.nan
            frame.loc[row, ["present", "ohlc_valid"]] = False
        if ticker == ZERO_VOLUME[0]:
            frame.loc[ZERO_VOLUME[1] - start, "volume"] = 0.0
        frame["log_return"] = np.log(frame["adj_close"]).diff()
        frames.append(frame)
    prices = pd.concat(frames, ignore_index=True)
    vix = pd.DataFrame({"date": CALENDAR, "vix_close": 15 + np.abs(rng.normal(0, 4, N)).round(2)})
    vix.loc[VIX_MISSING, "vix_close"] = np.nan
    return prices, vix


@pytest.fixture
def data(cfg_a):
    return cfg_a.data


@pytest.fixture
def inputs(data):
    return panel(data.tickers)


@pytest.fixture
def features(inputs, data):
    prices, vix = inputs
    return build_features(prices, vix, CALENDAR, data, A)


def frame_for(features: pd.DataFrame, ticker: str) -> pd.DataFrame:
    return features[features["ticker"] == ticker].set_index("date")


def assert_same(left: pd.DataFrame, right: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True), right.reset_index(drop=True), check_exact=True
    )


# --- schema and registry -----------------------------------------------------------


def test_schema_rows_and_tiers(features, inputs):
    prices, _ = inputs
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == len(prices)  # one row per price row, none before inception
    assert features.groupby("ticker")["date"].min()["XLC"] == CALENDAR[INCEPTION["XLC"]]
    assert not np.isinf(features[FEATURE_NAMES].to_numpy()).any()
    assert TIERS["close"] == FEATURE_NAMES[:11]
    assert TIERS["ohlc"] == FEATURE_NAMES[:15]
    assert TIERS["full"] == FEATURE_NAMES[:23]
    assert {f.group for f in ALL_FEATURES} == set(range(1, 18))
    assert max(f.window for f in ALL_FEATURES) <= 66  # frozen maximum lookback
    assert set(TIERS["close"]) < set(TIERS["ohlc"]) < set(TIERS["full"])


def test_close_tier_never_reads_ohlc_volume_or_vix(inputs, data):
    """Corrupting open, high, low, volume and VIX leaves close-tier features unchanged."""
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    noisy = prices.copy()
    noisy["adj_high"] *= 1.2
    noisy["adj_low"] *= 0.8
    noisy["adj_open"] = noisy["adj_low"] + 0.3 * (noisy["adj_high"] - noisy["adj_low"])
    noisy["volume"] *= 3.0
    noisy_vix = vix.assign(vix_close=vix["vix_close"] * 2)
    other = build_features(noisy, noisy_vix, CALENDAR, data, A)
    assert_same(base[TIERS["close"]], other[TIERS["close"]])
    assert not base["vix"].equals(other["vix"])


# --- 1. modifying the future -------------------------------------------------------


@pytest.mark.parametrize("cut", [30, 89, 151, 200, N - 2])
def test_changing_future_data_leaves_past_features_unchanged(inputs, data, cut):
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    later = prices["date"] > CALENDAR[cut]
    shocked = prices.copy()
    shocked.loc[later, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.7
    shocked.loc[later, "volume"] *= 9.0
    shocked.loc[later, "log_return"] = -shocked.loc[later, "log_return"] * 4
    shocked_vix = vix.copy()
    shocked_vix.loc[shocked_vix["date"] > CALENDAR[cut], "vix_close"] = 80.0
    moved = build_features(shocked, shocked_vix, CALENDAR, data, A)
    past = (base["date"] <= CALENDAR[cut]).to_numpy()
    assert_same(base[past], moved[past])
    assert not base[~past][FEATURE_NAMES].equals(moved[~past][FEATURE_NAMES])


# --- 2. truncation -----------------------------------------------------------------


@pytest.mark.parametrize("cut", [70, 121, 160, N - 1])
def test_truncated_dataset_gives_identical_features(inputs, data, cut):
    prices, vix = inputs
    full = build_features(prices, vix, CALENDAR, data, A)
    end = CALENDAR[cut]
    short = build_features(
        prices[prices["date"] <= end], vix[vix["date"] <= end], CALENDAR[: cut + 1], data, A
    )
    assert_same(full[(full["date"] <= end).to_numpy()], short)


# --- 4. window boundaries and warm-up -----------------------------------------------


@pytest.mark.parametrize("ticker", ["SPY", "XLRE", "XLC"])
def test_own_asset_features_start_exactly_at_their_documented_offset(features, ticker):
    mine = frame_for(features, ticker)
    first_price = CALENDAR[INCEPTION.get(ticker, 0)]
    for spec in ALL_FEATURES:
        if spec.first_valid_offset is None:
            continue
        valid = mine.index[mine[spec.name].notna()]
        expected = CALENDAR[CALENDAR.get_loc(first_price) + spec.first_valid_offset]
        assert valid.min() == expected, spec.name


def test_rv_22_window_by_hand(features, inputs):
    """rv_22 at t uses exactly the returns of sessions t-21 .. t."""
    prices, _ = inputs
    spy = prices[prices["ticker"] == "SPY"].set_index("date")["log_return"]
    t = 100
    window = spy.iloc[t - 21 : t + 1].to_numpy()
    expected = math.sqrt(252 / 22 * float(np.sum(window**2)))
    assert frame_for(features, "SPY")["rv_22"].iloc[t] == pytest.approx(expected, rel=1e-12)


def test_maximum_lookback_is_respected(inputs, data):
    """Inputs older than the longest window (66 sessions) have no effect at t.

    Features read the stored return column, so 66 returns are 66 sessions of
    input; those returns themselves span 67 closing prices.
    """
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    t = 200
    old = prices["date"] < CALENDAR[t - 66]  # before every window ending at t
    changed = prices.copy()
    changed.loc[old, ["adj_open", "adj_high", "adj_low", "adj_close", "volume"]] *= 5.0
    changed.loc[old, "log_return"] *= -3.0
    old_vix = vix.copy()
    old_vix.loc[old_vix["date"] < CALENDAR[t - 66], "vix_close"] = 99.0
    moved = build_features(changed, old_vix, CALENDAR, data, A)
    at_t = (base["date"] == CALENDAR[t]).to_numpy()
    assert_same(base[at_t], moved[at_t])


# --- 5. asset boundaries ------------------------------------------------------------


def test_features_never_cross_asset_boundaries(inputs, data):
    """Changing XLK and XLC changes no other ticker's own-asset or VIX features.

    XLK is one of the nine cross-section ETFs, so the cross-sectional
    features move; XLC is not, and SPY's realised volatility must not move.
    """
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    changed = prices.copy()
    for ticker in ("XLK", "XLC"):
        mask = changed["ticker"] == ticker
        changed.loc[mask, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 2.0
        changed.loc[mask, "log_return"] *= 3.0
        changed.loc[mask, "volume"] *= 7.0
    moved = build_features(changed, vix, CALENDAR, data, A)
    untouched = (~base["ticker"].isin(["XLK", "XLC"])).to_numpy()
    own_plus_vix = [n for n in FEATURE_NAMES if n not in CROSS]
    assert_same(base.loc[untouched, own_plus_vix], moved.loc[untouched, own_plus_vix])
    # XLC is not in the cross-section; XLK is.
    assert not base["xs_mean_rv_22"].equals(moved["xs_mean_rv_22"])
    assert base["spy_rv_22"].equals(moved["spy_rv_22"])


def test_listing_order_of_the_long_table_does_not_matter(inputs, data):
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    shuffled = prices.sample(frac=1.0, random_state=3)
    other = build_features(shuffled, vix, CALENDAR, data, A)
    key = ["date", "ticker"]
    assert_same(base.sort_values(key)[FEATURE_COLUMNS], other.sort_values(key)[FEATURE_COLUMNS])


# --- 6. cross-sectional availability -----------------------------------------------


def test_cross_section_ignores_late_listings(inputs, data):
    """XLRE and XLC are outside the fixed nine: removing them changes nothing else."""
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    without = prices[~prices["ticker"].isin(["XLRE", "XLC"])]
    # They are still in the config, so give them a single far-future row each.
    stub = prices[prices["ticker"].isin(["XLRE", "XLC"]) & (prices["date"] == CALENDAR[-1])]
    other = build_features(pd.concat([without, stub]), vix, CALENDAR, data, A)
    rows = (~base["ticker"].isin(["XLRE", "XLC"])).to_numpy()
    key = ["date", "ticker"]
    left = base[rows].sort_values(key)
    right = other[~other["ticker"].isin(["XLRE", "XLC"])].sort_values(key)
    assert_same(left[CROSS], right[CROSS])


def test_cross_section_by_hand_and_no_partial_averages(features, inputs):
    _prices, _ = inputs
    t = 100
    rv = features[features["date"] == CALENDAR[t]].set_index("ticker")["rv_22"]
    nine = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    expected = float(np.mean([rv[n] for n in nine]))
    assert features[features["date"] == CALENDAR[t]]["xs_mean_rv_22"].iloc[0] == pytest.approx(
        expected
    )
    # XLE has no price at row 120: windows containing its undefined returns
    # (rows 120 and 121) give no cross-sectional mean, never an eight-ETF one.
    xs = frame_for(features, "SPY")["xs_mean_rv_22"]
    assert not math.isnan(xs.iloc[119])
    assert xs.iloc[120:143].isna().all()
    assert not math.isnan(xs.iloc[143])
    # The value is identical for every ticker on a session.
    assert features.groupby("date")["xs_mean_rv_22"].nunique(dropna=False).max() == 1


def test_dispersion_and_correlation_by_hand(features, inputs):
    prices, _ = inputs
    t = 210
    nine = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    wide = prices.pivot(index="date", columns="ticker", values="log_return")[nine]
    five = wide.iloc[t - 4 : t + 1].sum()
    row = frame_for(features, "SPY").iloc[t]
    assert row["xs_dispersion_5"] == pytest.approx(float(five.std(ddof=1)), rel=1e-10)
    corr = wide.iloc[t - 65 : t + 1].corr().to_numpy()
    expected = corr[np.triu_indices(9, 1)].mean()
    assert row["xs_mean_corr_66"] == pytest.approx(expected, rel=1e-10)


# --- 7. missing observations and inception ------------------------------------------


def test_gap_invalidates_windows_and_is_never_filled(features):
    xle = frame_for(features, GAP[0])
    g = GAP[1]
    # The gap row exists, explicitly, with no price-based features.
    assert xle.iloc[g][["abs_ret", "rv_5", "pk_5", "drawdown_66"]].isna().all()
    # The next session's return spans the gap, so it is undefined too (D4).
    assert math.isnan(xle["abs_ret"].iloc[g + 1])
    # rv_5 is missing while the window contains row 120 or 121, then recovers.
    assert xle["rv_5"].iloc[g : g + 6].isna().all()
    assert not math.isnan(xle["rv_5"].iloc[g + 6])
    # drawdown uses prices (row 120 only), so it recovers one session earlier than rv.
    assert xle["drawdown_66"].iloc[g : g + 66].isna().all()
    assert not math.isnan(xle["drawdown_66"].iloc[g + 66])
    assert not xle["valid_close"].iloc[g : g + 6].any()


def test_zero_volume_gives_missing_relative_volume_only(features):
    xlu = frame_for(features, ZERO_VOLUME[0])
    z = ZERO_VOLUME[1]
    assert math.isnan(xlu["log_volume_rel_22"].iloc[z])
    assert not math.isnan(xlu["log_volume_rel_22"].iloc[z + 1])  # the mean includes the zero
    assert xlu["valid_ohlc"].iloc[z]
    assert not xlu["valid_full"].iloc[z]


def test_late_listing_has_no_rows_and_no_values_before_inception(features):
    xlc = frame_for(features, "XLC")
    assert xlc.index.min() == CALENDAR[INCEPTION["XLC"]]
    assert math.isnan(xlc["abs_ret"].iloc[0])  # no previous close
    assert xlc["rv_22"].iloc[:22].isna().all()
    # Market-wide features exist from the first row: they do not depend on XLC.
    assert xlc[["vix", "spy_rv_22", "xs_mean_rv_22"]].iloc[0].notna().all()


# --- 8. VIX timing -----------------------------------------------------------------


def test_vix_alignment_and_lagged_variant(features, inputs):
    _, vix = inputs
    spy = frame_for(features, "SPY")
    v = vix.set_index("date")["vix_close"]
    t = 50
    assert spy["vix"].iloc[t] == v.iloc[t]
    assert spy["vix_lag1"].iloc[t] == v.iloc[t - 1]
    assert spy["vix_change_5"].iloc[t] == pytest.approx(v.iloc[t] - v.iloc[t - 5])
    assert spy["vix_change_5_lag1"].iloc[t] == pytest.approx(v.iloc[t - 1] - v.iloc[t - 6])
    assert spy["vix_rv22_ratio"].iloc[t] == pytest.approx(v.iloc[t] / 100 / spy["rv_22"].iloc[t])
    assert spy["vix_rv22_ratio_lag1"].iloc[t] == pytest.approx(
        v.iloc[t - 1] / 100 / spy["rv_22"].iloc[t]
    )


def test_missing_vix_invalidates_the_full_tier_only_where_it_is_used(features):
    spy = frame_for(features, "SPY")
    m = VIX_MISSING
    assert math.isnan(spy["vix"].iloc[m])
    assert not math.isnan(spy["vix_lag1"].iloc[m])
    assert math.isnan(spy["vix_lag1"].iloc[m + 1])
    assert math.isnan(spy["vix_change_5"].iloc[m + 5])
    assert not math.isnan(spy["vix_change_5"].iloc[m + 6])
    assert not spy["valid_full"].iloc[m]
    assert spy["valid_full_vixlag"].iloc[m]
    assert spy["valid_ohlc"].iloc[m]  # VIX is not part of the smaller tiers
    assert not spy["valid_full_vixlag"].iloc[m + 1]


def test_lagged_vix_only_ever_looks_further_back(inputs, data):
    """Changing VIX on session t changes nothing in the lagged columns at t."""
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    t = 180
    changed = vix.copy()
    changed.loc[t, "vix_close"] = 70.0
    moved = build_features(prices, changed, CALENDAR, data, A)
    at_t = (base["date"] == CALENDAR[t]).to_numpy()
    lagged = ["vix_lag1", "vix_rv22_ratio_lag1", "vix_change_5_lag1"]
    assert_same(base.loc[at_t, lagged], moved.loc[at_t, lagged])
    assert not base.loc[at_t, "vix"].equals(moved.loc[at_t, "vix"])


def test_misaligned_vix_is_rejected(inputs, data):
    prices, vix = inputs
    with pytest.raises(ValueError, match="VIX"):
        build_features(prices, vix.iloc[1:], CALENDAR, data, A)
    with pytest.raises(ValueError, match="not in the config"):
        build_features(
            prices.assign(ticker=prices["ticker"].replace("XLC", "XYZ")), vix, CALENDAR, data, A
        )


def test_invalid_bar_gives_missing_range_features_and_nothing_else(inputs, data):
    prices, vix = inputs
    bad = prices.copy()
    row = (bad["ticker"] == "XLB") & (bad["date"] == CALENDAR[150])
    bad.loc[row, "adj_open"] = bad.loc[row, "adj_high"] * 1.5  # open above high
    bad.loc[row, "ohlc_valid"] = False
    out = frame_for(build_features(bad, vix, CALENDAR, data, A), "XLB")
    base = frame_for(build_features(prices, vix, CALENDAR, data, A), "XLB")
    assert out[["pk_5", "gk_5"]].iloc[150:155].isna().all().all()
    assert not out[["pk_5", "gk_5"]].iloc[155].isna().any()
    pd.testing.assert_frame_equal(out[TIERS["close"]], base[TIERS["close"]])
    assert not out["valid_ohlc"].iloc[150] and out["valid_close"].iloc[150]


# --- 3 and 9. targets, provenance and repeatability from a pinned snapshot ---------


@pytest.fixture
def pinned(cfg_a, cfg_b, tmp_configs):
    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    return pin_snapshot(tmp_configs["A"], snapshot)


def test_targets_from_snapshot_align_with_returns_and_stop_before_holdout(pinned):
    dataset = load_dataset(pinned)
    fs = build_feature_set(pinned, dataset)
    t = fs.targets
    assert len(t) == len(fs.features)
    assert (t[["date", "ticker"]].to_numpy() == fs.features[["date", "ticker"]].to_numpy()).all()
    ok = t[t["status"] == "ok"]
    assert ok["target_end_date"].max() < dataset.dates.holdout_start
    calendar = dataset.calendar
    gap = calendar.get_indexer(ok["target_end_date"]) - calendar.get_indexer(ok["date"])
    assert (gap == 5).all()
    # Hand check one origin against the returns it should use.
    spy = dataset.prices[dataset.prices["ticker"] == "SPY"].set_index("date")["log_return"]
    origin = 300
    expected = 252 / 5 * float(np.sum(spy.iloc[origin + 1 : origin + 6].to_numpy() ** 2))
    row = t[(t["ticker"] == "SPY") & (t["date"] == spy.index[origin])]
    assert row["rvar"].item() == pytest.approx(expected, rel=1e-12)
    # The last five origins of every ticker run into the unloaded holdout.
    tail = t.groupby("ticker").tail(5)
    assert set(tail["status"]) == {"beyond_data_end"}


def test_repeated_builds_are_identical_and_stored_once(pinned):
    first = build.build_and_store(pinned)
    second = build.build_and_store(pinned)
    assert first[0] == second[0]
    assert first[1] is True and second[1] is False
    assert_same(first[2].features, second[2].features)
    assert_same(first[2].targets, second[2].targets)
    stored = load_feature_set(pinned)
    assert_same(stored.features, first[2].features)
    assert_same(stored.targets, first[2].targets)
    manifest = build.read_feature_manifest(pinned, first[0])
    assert manifest["snapshot_id"] == pinned.data.snapshot_id
    assert manifest["config_hash"] == pinned.config_hash()
    assert manifest["includes_holdout"] is False


def test_changed_code_cannot_silently_replace_a_stored_feature_set(pinned):
    _, _, fs, dataset = build.build_and_store(pinned)
    altered = build.FeatureSet(fs.features.assign(rv_5=fs.features["rv_5"] * 1.01), fs.targets)
    with pytest.raises(FeatureSetError, match="different content"):
        write_feature_set(pinned, dataset, altered, "report")


def test_tampered_feature_file_is_detected(pinned):
    identifier, *_ = build.build_and_store(pinned)
    path = build.features_root(pinned) / identifier / "features.parquet"
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-8] + b"tampered")
    with pytest.raises(FeatureSetError, match="does not match"):
        load_feature_set(pinned)


def test_missing_feature_set_is_reported(pinned):
    with pytest.raises(FeatureSetError, match="not found"):
        load_feature_set(pinned)


def test_feature_report_contains_every_section(pinned):
    identifier, *_ = build.build_and_store(pinned)
    text = (build.features_root(pinned) / identifier / "feature_report.md").read_text()
    for heading in (
        "## 1. Provenance",
        "## 2. Definitions and tiers",
        "## 3. First valid observation",
        "## 4. Missing values",
        "## 5. Non-finite values",
        "## 6. Targets",
        "## 7. Usable observations",
        "## 8. Distribution summaries",
        "## 9. Limitations",
    ):
        assert heading in text
    assert pinned.data.snapshot_id in text
    assert "Infinite values in the feature table: **0**" in text


# --- milestone 2 review clarifications ------------------------------------------------


def test_feature_14_depends_on_spy_only_and_15_to_17_on_the_nine_only(inputs, data):
    prices, vix = inputs
    base = build_features(prices, vix, CALENDAR, data, A)
    nine = list(data.cross_section_tickers)

    def shock(tickers):
        out = prices.copy()
        mask = out["ticker"].isin(tickers)
        out.loc[mask, "log_return"] *= -2.5
        out.loc[mask, ["adj_open", "adj_high", "adj_low", "adj_close"]] *= 1.3
        return build_features(out, vix, CALENDAR, data, A)

    others = shock([*nine, "XLRE", "XLC"])
    assert base["spy_rv_22"].equals(others["spy_rv_22"])
    spy = shock(["SPY"])
    xs = ["xs_mean_rv_22", "xs_dispersion_5", "xs_mean_corr_66"]
    assert_same(base[xs], spy[xs])
    # A gap in a cross-section ETF never invalidates feature 14.
    spy_rows = frame_for(base, "SPY")
    assert spy_rows["spy_rv_22"].iloc[GAP[1] : GAP[1] + 22].notna().all()
    assert spy_rows["xs_mean_rv_22"].iloc[GAP[1] : GAP[1] + 22].isna().all()


def test_first_window_return_is_the_first_sessions_own_observation(pinned):
    """Interpretation 10: the return dated at the experiment's first session is
    loaded with that session (computed from the previous close in the data
    layer). No other value dated before the start reaches the features."""
    dataset = load_dataset(pinned)
    start = dataset.dates.start
    assert dataset.prices["date"].min() == start
    assert dataset.vix["date"].min() == start
    first = dataset.prices[(dataset.prices["date"] == start) & (dataset.prices["ticker"] == "SPY")]
    assert first["log_return"].notna().all()
    fs = build_feature_set(pinned, dataset)
    spy = fs.features[fs.features["ticker"] == "SPY"].set_index("date")
    assert spy.loc[start, "abs_ret"] == pytest.approx(
        math.sqrt(252) * abs(first["log_return"].item())
    )
    # rv_5 first appears at the fifth session: it uses r at sessions 1..5 of the window.
    assert spy["rv_5"].first_valid_index() == dataset.calendar[4]
    # The feature builder only ever receives rows dated on or after the start.
    assert (fs.features["date"] >= start).all()


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("rv_ratio_5_22", "zero_denominator"),
        ("vix_rv22_ratio", "zero_denominator"),
        ("volvol_22", "log_of_zero"),
        ("downside_share_22", "zero_denominator"),
    ],
)
def test_zero_variance_windows_give_missing_ratio_and_log_features(inputs, data, name, kind):
    """Twenty-six zero returns on XLP: rv is a valid 0, ratios and logs are missing."""
    prices, vix = inputs
    flat = prices.copy()
    rows = (flat["ticker"] == "XLP") & flat["date"].between(CALENDAR[170], CALENDAR[195])
    flat.loc[rows, "log_return"] = 0.0
    out = frame_for(build_features(flat, vix, CALENDAR, data, A), "XLP")
    t = 195
    assert out["rv_5"].iloc[t] == 0.0 and out["rv_22"].iloc[t] == 0.0  # defined, zero
    assert math.isnan(out[name].iloc[t]), kind
    assert not np.isinf(out[FEATURE_NAMES].to_numpy()).any()


def test_zero_range_bar_gives_zero_range_volatility_not_missing(inputs, data):
    prices, vix = inputs
    flat = prices.copy()
    rows = (flat["ticker"] == "XLV") & flat["date"].between(CALENDAR[100], CALENDAR[104])
    for column in ("adj_open", "adj_high", "adj_low"):
        flat.loc[rows, column] = flat.loc[rows, "adj_close"]
    out = frame_for(build_features(flat, vix, CALENDAR, data, A), "XLV")
    assert out["pk_5"].iloc[104] == 0.0
    assert out["gk_5"].iloc[104] == 0.0
