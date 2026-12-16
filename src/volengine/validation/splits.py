"""Expanding walk-forward splits (specification 5.1).

Three eligibility notions are kept apart:

- **Training eligibility** (a row may be used to fit a model at refit ``R``):
  every full-tier feature is valid, the target status is ``ok`` and
  ``target_end_date <= R``. The full-tier convention is common to all models
  so that the primary comparison uses one training history (approved
  2026-12-10); model-native eligibility is a possible later robustness check.
- **Forecast eligibility** (a model may forecast origin ``t``): the asset is
  active at the refit governing ``t`` and the model's own inputs at ``t`` are
  present. It never looks at the target of ``t``. Decided by the harness and
  the model, not here.
- **Evaluation eligibility** (a forecast can be scored): the target of ``t``
  was subsequently observed (status ``ok``). Decided at evaluation time.

All purge boundaries are expressed with ``target_end_date``, the session at
which a label becomes known, never with positional offsets into a panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volengine.config import Config

STATUS_OK = "ok"


@dataclass(frozen=True)
class Refit:
    """One refit date and the origins its models forecast."""

    date: pd.Timestamp  # R
    block: pd.DatetimeIndex  # origins R .. (next refit - 1), in calendar order
    active: tuple[str, ...]  # assets with at least min_train_rows eligible rows at R
    eligible_rows: dict[str, int]  # training-eligible rows per asset at R


def training_eligible(features: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Rows that may ever be used for training: full tier valid and target ``ok``.

    The maturity condition ``target_end_date <= R`` is applied per refit.
    """
    if not (
        features[["date", "ticker"]].to_numpy() == targets[["date", "ticker"]].to_numpy()
    ).all():
        raise ValueError("features and targets are not row-aligned")
    return features["valid_full"].to_numpy(bool) & (targets["status"].to_numpy() == STATUS_OK)


def eligible_counts(
    tickers: pd.Series, target_end: pd.Series, eligible: np.ndarray, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Training-eligible rows per asset whose label is known by each date.

    Rows: ``dates``. Columns: tickers. Entry ``(R, k)`` = number of eligible
    rows of asset ``k`` with ``target_end_date <= R``.
    """
    out = {}
    for ticker in pd.unique(tickers):
        mine = eligible & (tickers.to_numpy() == ticker)
        ends = np.sort(target_end.to_numpy()[mine].astype("datetime64[ns]"))
        out[ticker] = np.searchsorted(ends, dates.to_numpy(), side="right")
    return pd.DataFrame(out, index=dates)


def build_schedule(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    refit_every: int,
    min_train_rows: int,
) -> list[Refit]:
    """The global refit schedule (V1, V5).

    The anchor ``R_0`` is the first calendar session at which any asset has
    ``min_train_rows`` training-eligible rows with matured labels. Refits
    follow every ``refit_every`` master-calendar sessions. Each refit's block
    runs to the session before the next refit; the last block runs to the
    last loaded session, so origins whose targets are not yet known are
    forecast too.
    """
    eligible = training_eligible(features, targets)
    counts = eligible_counts(features["ticker"], targets["target_end_date"], eligible, calendar)
    ready = (counts >= min_train_rows).any(axis=1).to_numpy()
    if not ready.any():
        return []
    start = int(np.argmax(ready))
    positions = list(range(start, len(calendar), refit_every))
    refits = []
    for i, pos in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(calendar)
        row = counts.iloc[pos]
        refits.append(
            Refit(
                date=calendar[pos],
                block=calendar[pos:end],
                active=tuple(t for t in counts.columns if row[t] >= min_train_rows),
                eligible_rows={t: int(row[t]) for t in counts.columns},
            )
        )
    return refits


def training_mask(features: pd.DataFrame, targets: pd.DataFrame, refit: Refit) -> np.ndarray:
    """Training-eligible rows of active assets whose label is known at ``R`` (V2)."""
    return (
        training_eligible(features, targets)
        & (targets["target_end_date"].to_numpy() <= np.datetime64(refit.date))
        & features["ticker"].isin(refit.active).to_numpy()
    )


@dataclass(frozen=True)
class TailSplit:
    tail_first_origin: pd.Timestamp
    tail_last_origin: pd.Timestamp
    fit: np.ndarray  # fitting portion: training rows with target_end_date <= tail_first_origin
    tail: np.ndarray  # validation tail: training rows with origin inside the tail sessions


def validation_split(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    refit: Refit,
    calendar: pd.DatetimeIndex,
    tail_sessions: int,
    horizon: int,
) -> TailSplit:
    """Split one refit's training rows into fitting portion and validation tail (V3).

    The tail is ``tail_sessions`` consecutive master-calendar sessions (for a
    pooled model, every active asset's rows on those sessions), ending at the
    latest origin whose label is known at ``R``: the session ``horizon``
    sessions before ``R``. The fitting portion keeps only rows whose label is
    known by the first tail origin (``target_end_date <= tail_first_origin``),
    so no fitting label overlaps any tail label. This drops the
    ``horizon - 1`` origins just before the tail.

    Used for early stopping, grid selection and smearing (milestone 5). The
    inner validation model is fitted once on the fitting portion and scored
    on the whole tail; it is not refitted inside the tail. The final model is
    then refitted on all training rows.
    """
    r = calendar.get_loc(refit.date)
    last = r - horizon
    first = last - tail_sessions + 1
    if first < 0:
        raise ValueError("not enough sessions before the refit date for the validation tail")
    tail_first, tail_last = calendar[first], calendar[last]
    train = training_mask(features, targets, refit)
    dates = features["date"].to_numpy()
    tail = train & (dates >= np.datetime64(tail_first)) & (dates <= np.datetime64(tail_last))
    fit = train & (targets["target_end_date"].to_numpy() <= np.datetime64(tail_first))
    return TailSplit(tail_first, tail_last, fit, tail)


def schedule_for(
    cfg: Config, features: pd.DataFrame, targets: pd.DataFrame, calendar
) -> list[Refit]:
    if cfg.validation.window != "expanding":
        raise NotImplementedError("only the expanding window is implemented (milestone 3)")
    return build_schedule(
        features, targets, calendar, cfg.validation.refit_every, cfg.validation.min_train_rows
    )
