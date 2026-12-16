"""Walk-forward splits: schedule, purge, tail and eligibility, with exact dates."""

import numpy as np
import pandas as pd
import pytest

from volengine.validation.splits import (
    build_schedule,
    training_eligible,
    training_mask,
    validation_split,
)

N = 900
CAL = pd.bdate_range("2010-01-04", periods=N)
H = 5


def panel(starts: dict[str, int], invalid: dict[str, list[int]] | None = None):
    """All-valid features and targets; asset k has rows from position starts[k]."""
    invalid = invalid or {}
    frames = []
    for ticker, s in starts.items():
        pos = np.arange(s, N)
        end = pos + H
        valid = np.ones(len(pos), bool)
        valid[[p - s for p in invalid.get(ticker, [])]] = False
        frames.append(
            pd.DataFrame(
                {
                    "date": CAL[pos],
                    "ticker": ticker,
                    "valid_full": valid,
                    "target_end_date": [CAL[e] if e < N else pd.NaT for e in end],
                    "status": np.where(end < N, "ok", "beyond_data_end"),
                }
            )
        )
    both = pd.concat(frames, ignore_index=True)
    return both[["date", "ticker", "valid_full"]], both[
        ["date", "ticker", "target_end_date", "status"]
    ]


def test_anchor_is_first_session_with_756_matured_eligible_rows():
    f, t = panel({"SPY": 0})
    refits = build_schedule(f, t, CAL, 21, 756)
    # At position p, origins 0..p-5 have matured labels: p - 4 rows.
    assert refits[0].date == CAL[760]
    assert refits[0].eligible_rows["SPY"] == 756
    assert build_schedule(f, t, CAL, 21, 757)[0].date == CAL[761]


def test_schedule_is_global_every_21_sessions_and_blocks_tile_the_calendar():
    f, t = panel({"SPY": 0, "XLK": 0})
    refits = build_schedule(f, t, CAL, 21, 756)
    positions = [CAL.get_loc(r.date) for r in refits]
    assert positions == list(range(760, N, 21))
    covered = pd.DatetimeIndex(np.concatenate([r.block for r in refits]))
    assert covered.equals(CAL[760:])  # every origin from the anchor to the end, once
    for r in refits:
        assert r.block[0] == r.date
    assert refits[-1].block[-1] == CAL[-1]  # includes origins whose targets are unknown


def test_late_listed_asset_enters_only_when_it_has_756_rows_itself():
    f, t = panel({"SPY": 0, "XLC": 100})
    refits = build_schedule(f, t, CAL, 21, 756)
    first = next(r for r in refits if "XLC" in r.active)
    # XLC reaches 756 at position 860; the first refit on or after it is 865.
    assert first.date == CAL[865]
    previous = refits[refits.index(first) - 1]
    assert previous.eligible_rows["XLC"] == CAL.get_loc(previous.date) - 104 == 740
    assert "XLC" not in previous.active
    assert all("SPY" in r.active for r in refits)


def test_invalid_features_and_unmatured_targets_are_not_training_eligible():
    f, t = panel({"SPY": 0}, invalid={"SPY": [10, 11, 12]})
    eligible = training_eligible(f, t)
    assert not eligible[[10, 11, 12]].any()
    assert not eligible[-5:].any()  # targets beyond the data
    refits = build_schedule(f, t, CAL, 21, 756)
    assert refits[0].date == CAL[763]  # three invalid rows delay the anchor by three


def test_training_rows_have_matured_targets_at_the_refit_date_exactly():
    f, t = panel({"SPY": 0, "XLC": 100})
    for refit in build_schedule(f, t, CAL, 21, 756):
        mask = training_mask(f, t, refit)
        ends = t.loc[mask, "target_end_date"]
        assert (ends <= refit.date).all()
        # The boundary is tight: the latest usable origin is exactly 5 sessions before R.
        spy = mask & (f["ticker"] == "SPY").to_numpy()
        assert f.loc[spy, "date"].max() == CAL[CAL.get_loc(refit.date) - H]
        assert set(f.loc[mask, "ticker"]) == set(refit.active)


def test_validation_tail_is_252_sessions_and_fit_portion_is_purged_by_maturity():
    f, t = panel({"SPY": 0, "XLK": 0})
    refit = build_schedule(f, t, CAL, 21, 756)[0]  # R at position 760
    split = validation_split(f, t, refit, CAL, 252, H)
    assert split.tail_last_origin == CAL[755]
    assert split.tail_first_origin == CAL[755 - 251]
    tail_dates = pd.DatetimeIndex(f.loc[split.tail, "date"].unique())
    assert len(tail_dates) == 252  # sessions, not panel rows
    assert split.tail.sum() == 2 * 252  # every active asset's rows on those sessions
    fit_ends = t.loc[split.fit, "target_end_date"]
    assert (
        fit_ends.max() == split.tail_first_origin
    )  # labels end no later than the first tail origin
    assert f.loc[split.fit, "date"].max() == CAL[755 - 251 - H]
    # Purged: the four origins between the fit portion and the tail are in neither.
    gap = f["date"].between(CAL[755 - 251 - 4], CAL[755 - 251 - 1]).to_numpy()
    assert not (split.fit & gap).any() and not (split.tail & gap).any()
    assert not (split.fit & split.tail).any()


def test_validation_tail_needs_enough_history():
    f, t = panel({"SPY": 0})
    refit = build_schedule(f, t, CAL, 21, 100)[0]
    with pytest.raises(ValueError, match="not enough sessions"):
        validation_split(f, t, refit, CAL, 252, H)


def test_misaligned_inputs_are_rejected():
    f, t = panel({"SPY": 0})
    with pytest.raises(ValueError, match="row-aligned"):
        training_eligible(f, t.iloc[::-1].reset_index(drop=True))


def test_no_refit_when_no_asset_ever_qualifies():
    f, t = panel({"SPY": 0})
    assert build_schedule(f, t, CAL, 21, 10_000) == []
