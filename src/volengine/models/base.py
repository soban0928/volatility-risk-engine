"""The one interface every forecasting model implements (specification 10.2).

A model forecasts the five-session annualised variance ``V_t`` for origins.

- ``prepare(features)`` is called once with the whole feature table before
  the walk-forward loop. It may only compute causal per-origin state (the
  value at ``t`` from rows dated ``<= t``), such as the EWMA variance.
- ``fit(train, refit_date)`` receives training rows (features plus
  ``rvar`` and ``target_end_date``) whose labels are all known at the refit
  date. It returns one fit record per fitted unit (asset, or ``*`` if pooled).
- ``predict(origins)`` receives feature rows only, never targets, and returns
  ``V`` (NaN where the model's inputs are missing or its fit failed) and a
  ``floored`` flag. It must work for origins whose targets do not exist yet.
"""

from __future__ import annotations

from typing import Any, Protocol

import pandas as pd

PRIMARY, SECONDARY, ROBUSTNESS = "primary", "secondary", "robustness"


class Model(Protocol):
    name: str
    role: str
    pooled: bool  # whether one fit uses every active asset's rows

    def prepare(self, features: pd.DataFrame) -> None: ...

    def fit(self, train: pd.DataFrame, refit_date: pd.Timestamp) -> list[dict[str, Any]]: ...

    def predict(self, origins: pd.DataFrame) -> pd.DataFrame: ...
