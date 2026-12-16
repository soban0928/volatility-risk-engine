"""Forward realised-variance target (specification 4.1).

This module looks forward by design and is the only one in the package that
does. Feature construction (:mod:`volengine.features.build`) never imports it.

For origin ``t`` on the master calendar, with ``h = horizon``::

    RVar_t = (annualisation / h) * sum_{i=1..h} r_{t+i}^2      RV_t = sqrt(RVar_t)
    log_rv_t = ln(RV_t)                                         (XGBoost target, 4.2)

The return at ``t`` is not part of the target. The label becomes known at the
close of session ``t+h`` (T2), stored as ``target_end_date``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from volengine.features.estimators import safe_log, window_sum

TARGET_COLUMNS = ["date", "ticker", "target_end_date", "rvar", "rv", "log_rv", "status"]

# Why a target is or is not available. Every origin gets exactly one status.
STATUS_OK = "ok"
STATUS_BEYOND_DATA = "beyond_data_end"  # t + h is after the last loaded session
STATUS_MISSING = "missing_return"  # some r_{t+1..t+h} is missing (D4)
STATUS_ZERO = "zero_variance"  # RVar_t = 0, log target undefined (T3)
STATUSES = (STATUS_OK, STATUS_BEYOND_DATA, STATUS_MISSING, STATUS_ZERO)


def forward_realised_variance(
    log_returns: np.ndarray, horizon: int, annualisation: int
) -> np.ndarray:
    """``RVar`` for every origin of a ``(sessions, assets)`` return array.

    Row ``t`` is ``annualisation / horizon * sum(r[t+1 .. t+horizon]^2)``. The last
    ``horizon`` rows are NaN. Any missing return in the window gives NaN.
    """
    r = np.asarray(log_returns, dtype="float64")
    trailing = window_sum(np.square(r), horizon)  # row s covers s-h+1 .. s
    out = np.full(r.shape, np.nan)
    out[:-horizon] = trailing[horizon:]  # origin t takes the window ending at t+h
    return annualisation / horizon * out


def build_targets(
    returns: pd.DataFrame,
    rows: pd.DataFrame,
    horizon: int,
    annualisation: int,
) -> pd.DataFrame:
    """Targets for every ``(date, ticker)`` in ``rows``.

    ``returns`` is wide: index = consecutive master sessions (the loaded
    calendar), columns = tickers, values = daily log returns with NaN for
    missing data and before inception. ``rows`` gives the origins to label.
    Each ticker is computed from its own column only.
    """
    calendar = pd.DatetimeIndex(returns.index)
    r = returns.to_numpy(dtype="float64")
    rvar = forward_realised_variance(r, horizon, annualisation)

    date_pos = calendar.get_indexer(rows["date"])
    ticker_pos = returns.columns.get_indexer(rows["ticker"])
    if (date_pos < 0).any() or (ticker_pos < 0).any():
        raise ValueError("rows contain dates or tickers absent from the returns table")

    value = rvar[date_pos, ticker_pos]
    end_pos = date_pos + horizon
    beyond = end_pos >= len(calendar)
    end_date = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]")
    end_date[~beyond] = calendar[end_pos[~beyond]]

    status = np.where(
        beyond,
        STATUS_BEYOND_DATA,
        np.where(np.isnan(value), STATUS_MISSING, np.where(value == 0, STATUS_ZERO, STATUS_OK)),
    )
    usable = status == STATUS_OK
    rvar_out = np.where(usable | (status == STATUS_ZERO), value, np.nan)
    rv_out = np.sqrt(rvar_out)
    return pd.DataFrame(
        {
            "date": rows["date"].to_numpy(),
            "ticker": rows["ticker"].astype("str").to_numpy(),
            "target_end_date": end_date.to_numpy(),
            "rvar": rvar_out,
            "rv": rv_out,
            "log_rv": np.where(usable, safe_log(rv_out), np.nan),
            "status": pd.array(status, dtype="str"),
        }
    )[TARGET_COLUMNS]
