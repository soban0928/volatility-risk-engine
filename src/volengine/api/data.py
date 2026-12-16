"""Read-only data access over a verified :class:`ArtifactSet` (no HTTP knowledge).

Every function returns stored values, filtered or joined; nothing is
re-estimated. Derived presentation series (drawdown, rolling volatility) use the
same formulas as the research code (``backtest.performance``).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from volengine.api.artifacts import PRIMARY_MODELS, VIEWS, Artifact, ArtifactError, ArtifactSet

ANNUAL = 252
ROLLING = 66  # milestone 6 rolling window
HORIZON = 5
VAR_DIAGNOSTIC = "garch_5d"
VAR_BASELINE = "hs"
FORECAST_COLUMNS = [
    "origin",
    "model",
    "role",
    "variance_annualised",
    "volatility_annualised",
    "target_end_date",
    "realised_variance_annualised",
    "realised_volatility_annualised",
    "target_status",
]
STRATEGY_SERIES = (*PRIMARY_MODELS, "buy_hold", *(f"const_{m}" for m in PRIMARY_MODELS))


class NotFound(LookupError):
    def __init__(self, message: str, allowed: list[str] | None = None):
        super().__init__(message)
        self.allowed = allowed or []


class BadRequest(ValueError):
    pass


@dataclass(frozen=True)
class Page:
    total: int
    offset: int
    limit: int
    frame: pd.DataFrame

    @property
    def next_offset(self) -> int | None:
        nxt = self.offset + len(self.frame)
        return nxt if nxt < self.total else None


def paginate(frame: pd.DataFrame, offset: int, limit: int) -> Page:
    return Page(len(frame), offset, limit, frame.iloc[offset : offset + limit])


def clean(value):
    """JSON-safe scalar: NaN/inf -> None, numpy -> Python, timestamps -> ISO date."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date().isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NaT or value is pd.NA:
        return None
    return value


def records(frame: pd.DataFrame) -> list[dict]:
    cols = list(frame.columns)
    return [
        {c: clean(v) for c, v in zip(cols, row, strict=True)}
        for row in frame.itertuples(index=False, name=None)
    ]


class ResearchData:
    """Typed-agnostic access to the stored research results."""

    def __init__(self, artifacts: ArtifactSet):
        self.a = artifacts
        self._index: dict[tuple, dict] = {}
        self._lock = threading.Lock()
        self.chart_cache: dict[tuple, str] = {}
        self.chart_lock = threading.Lock()
        self.tickers = list(artifacts.cfgs["A"].data.tickers)
        self.dates = {e: artifacts.features[e].manifest["dates"] for e in ("A", "B")}
        self.holdout_start = pd.Timestamp(self.dates["A"]["holdout_start"])
        self.period = artifacts.period

    # ---------------------------------------------------------------- validation

    def asset(self, ticker: str) -> str:
        if ticker not in self.tickers:
            raise NotFound(f"unknown asset {ticker!r}", self.tickers)
        return ticker

    def models_for(
        self, role: str, models: list[str] | None, experiment: str | None = None
    ) -> list[str]:
        stored = (
            set(self.a.predictions[experiment])
            if experiment
            else set(self.a.predictions["A"]) | set(self.a.predictions["B"])
        )
        if not models:
            out = [m for m, r in self.a.roles.items() if r == role and m in stored]
            order = list(PRIMARY_MODELS)
            return sorted(out, key=lambda m: (order.index(m) if m in order else 99, m))
        for m in models:
            if m not in self.a.roles:
                raise NotFound(f"unknown model {m!r}", sorted(self.a.roles))
            if self.a.roles[m] != role:
                raise BadRequest(
                    f"model {m} has role {self.a.roles[m]}; pass role={self.a.roles[m]}"
                )
            if m not in stored:
                raise NotFound(f"model {m!r} is not stored for experiment {experiment}")
        return list(dict.fromkeys(models))

    @staticmethod
    def date_range(start: date | None, end: date | None) -> tuple[pd.Timestamp, pd.Timestamp]:
        if start and end and start > end:
            raise BadRequest(f"start {start} is after end {end}")
        lo = pd.Timestamp(start) if start else pd.Timestamp.min
        hi = pd.Timestamp(end) if end else pd.Timestamp.max
        return lo, hi

    def _guard(self, frame: pd.DataFrame, column: str, artifact_id: str) -> pd.DataFrame:
        """Restrict a table to this period's rows.

        Development: a development artifact must contain no row on or after H (refused if
        it does). Holdout: the full-calendar artifacts also hold development rows, which are
        the development results and are served only by the development period; only rows
        on or after H are returned.
        """
        if self.period == "holdout":
            return frame[frame[column] >= self.holdout_start].reset_index(drop=True)
        if len(frame) and (frame[column] >= self.holdout_start).any():
            raise ArtifactError(f"{artifact_id} contains holdout-period rows", artifact_id)
        return frame

    def _indexed(self, key: tuple, build) -> dict:
        with self._lock:
            if key not in self._index:
                self._index[key] = build()
            return self._index[key]

    # ---------------------------------------------------------------- forecasts

    def _predictions(self, experiment: str, model: str) -> dict[str, pd.DataFrame]:
        art = self.a.predictions[experiment][model]

        def build():
            p = self.a.table(art, "predictions.parquet")[["ticker", "date", "V"]]
            p = self._guard(p, "date", art.artifact_id)
            return {t: g.sort_values("date").reset_index(drop=True) for t, g in p.groupby("ticker")}

        return self._indexed(("pred", experiment, model), build)

    def _targets(self, experiment: str) -> dict[str, pd.DataFrame]:
        art = self.a.features[experiment]

        def build():
            t = self.a.table(art, "targets.parquet")
            t = t[["ticker", "date", "target_end_date", "rvar", "rv", "status"]]
            if self.period == "holdout":
                t = t[t["date"] >= self.holdout_start]
            return {k: g.set_index("date") for k, g in t.groupby("ticker")}

        return self._indexed(("targets", experiment), build)

    def forecasts(self, experiment, ticker, models, start, end) -> pd.DataFrame:
        lo, hi = self.date_range(start, end)
        targets = self._targets(experiment).get(ticker)
        frames = []
        for m in models:
            p = self._predictions(experiment, m).get(ticker)
            if p is None:
                continue
            p = p[(p["date"] >= lo) & (p["date"] <= hi)]
            f = pd.DataFrame(
                {
                    "origin": p["date"].to_numpy(),
                    "model": m,
                    "role": self.a.roles[m],
                    "variance_annualised": p["V"].to_numpy(),
                    "volatility_annualised": np.sqrt(p["V"].to_numpy()),
                }
            )
            if targets is not None:
                t = targets.reindex(p["date"])
                ok = (t["status"] == "ok").to_numpy()
                f["target_end_date"] = t["target_end_date"].to_numpy()
                f["realised_variance_annualised"] = np.where(ok, t["rvar"].to_numpy(), np.nan)
                f["realised_volatility_annualised"] = np.where(ok, t["rv"].to_numpy(), np.nan)
                f["target_status"] = t["status"].to_numpy()
            frames.append(f)
        if not frames:
            return pd.DataFrame(columns=FORECAST_COLUMNS)
        out = pd.concat(frames, ignore_index=True)
        return out.sort_values(["model", "origin"], kind="stable").reset_index(drop=True)

    def development_end(self, experiment: str) -> pd.Timestamp:
        return pd.Timestamp(self.dates[experiment]["last_session"])

    def as_of(self, experiment: str, ticker: str, models: list[str], when: date) -> list[dict]:
        d = pd.Timestamp(when)
        end = self.development_end(experiment)
        if self.period == "holdout":
            if d < self.holdout_start:
                raise BadRequest(
                    f"as_of date {when} is before the holdout start "
                    f"({self.holdout_start.date()}); use period=development"
                )
            if d > end:
                raise BadRequest(f"as_of date {when} is after the snapshot's last session")
        elif d > end:
            raise BadRequest(
                f"as_of date {when} is after the last development session ({end.date()}); "
                "use period=holdout for holdout-period forecasts"
            )
        # Session calendar: the market asset's dates (SPY for the research configs).
        spy = self._predictions(experiment, "rw")[self.a.cfgs["A"].strategy.asset]["date"]
        out = []
        for m in models:
            p = self._predictions(experiment, m).get(ticker)
            if p is None:
                continue
            eligible = p[p["date"] <= d]
            if eligible.empty:
                continue
            row = eligible.iloc[-1]
            t = row["date"]
            assert t <= d  # never a later forecast
            target = self._targets(experiment).get(ticker)
            end_date = None
            if target is not None and t in target.index:
                end_date = target.loc[t, "target_end_date"]
            out.append(
                {
                    "model": m,
                    "role": self.a.roles[m],
                    "requested_date": d,
                    "origin": t,
                    "sessions_since_origin": int(((spy > t) & (spy <= d)).sum()),
                    "available_after": f"{t.date().isoformat()} 16:15 America/New_York",
                    "horizon_sessions": HORIZON,
                    "target_window_end": end_date,
                    "variance_annualised": float(row["V"]),
                    "volatility_annualised": math.sqrt(row["V"]),
                    "artifact": self.a.predictions[experiment][m].artifact_id,
                }
            )
        if not out:
            raise NotFound(f"no stored forecast for {ticker} at or before {when}")
        return out

    # ---------------------------------------------------------------- evaluation

    def _eval_table(self, art: Artifact, view: str, kind: str) -> pd.DataFrame:
        return self.a.table(art, f"{view}_{kind}.parquet")

    def metrics(self, view: str, role: str, ticker: str | None) -> dict[str, pd.DataFrame]:
        if role == "robustness":
            return self._robustness_metrics(view, ticker)
        art = self.a.require("evaluation")
        models = set(self.models_for(role, None))
        m = self._eval_table(art, view, "metrics")
        m = m[m["model"].isin(models)].assign(role=role, evaluation=art.artifact_id)
        dm = self._eval_table(art, view, "dm")
        fam = dm["family"] == "primary"
        dm = dm[fam if role == "primary" else ~fam & (dm["family"] != "all_pairs")]
        mz = self._eval_table(art, view, "mz")
        mz = mz[mz["model"].isin(models)]
        if ticker:
            m = m[m["ticker"] == ticker]
            dm = dm[dm["scope"] == ("pooled" if ticker == "all" else ticker)]
            mz = mz[mz["ticker"] == ticker]
        return {"metrics": m, "dm": dm, "mz": mz}

    def _robustness_metrics(self, view: str, ticker: str | None) -> dict[str, pd.DataFrame]:
        if not self.a.robustness:
            raise ArtifactError("no robustness evaluation artifact is available", "robustness")
        frames = []
        for art in self.a.robustness:
            name = f"{view}_metrics.parquet"
            if name not in art.hashes:
                continue
            m = self.a.table(art, name)
            m = m.assign(
                role=m["model"].map(self.a.roles).fillna("unknown"), evaluation=art.artifact_id
            )
            rob = m["role"] == "robustness"
            if not rob.any():
                continue
            ref = m["model"].isin(PRIMARY_MODELS)
            frames.append(m[rob | ref].assign(is_reference=~rob[rob | ref]))
        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if ticker and len(out):
            out = out[out["ticker"] == ticker]
        return {"metrics": out, "dm": pd.DataFrame(), "mz": pd.DataFrame()}

    def coverage(self, view: str) -> dict[str, pd.DataFrame]:
        """Stored forecast coverage and target exclusions of the primary evaluation.

        Coverage is stored per experiment (A, B); ``B_on_A`` scores B's forecasts on A's
        origins and has no coverage table of its own, so it returns empty frames.
        """
        art = self.a.require("evaluation")
        out = {}
        for kind in ("coverage", "exclusions"):
            name = f"{view}_{kind}.parquet"
            out[kind] = self.a.table(art, name) if name in art.hashes else pd.DataFrame()
        return out

    # ---------------------------------------------------------------- backtest

    def backtest_summary(self, view: str) -> dict[str, pd.DataFrame]:
        art = self.a.require("backtest")
        stats = self.a.table(art, "stats.parquet")
        boot = self.a.table(art, "bootstrap.parquet")
        # Crisis windows are development-period diagnostics; the holdout run has none.
        win = (
            self.a.table(art, "windows.parquet")
            if "windows.parquet" in art.hashes
            else pd.DataFrame(columns=["view"])
        )
        return {
            "stats": stats[stats["view"] == view],
            "bootstrap": boot[boot["view"] == view],
            "windows": win[win["view"] == view],
        }

    def _sessions(self) -> dict:
        art = self.a.require("backtest")

        def build():
            s = self.a.table(art, "sessions.parquet")
            s = self._guard(s, "date", art.artifact_id)
            out = {}
            for (view, series), g in s.groupby(["view", "series"]):
                g = g.sort_values("date").reset_index(drop=True)
                nav = g["nav"].to_numpy()
                peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
                g = g.assign(drawdown=1.0 - nav / peak)
                rv = g["n_ret"].rolling(ROLLING).std(ddof=1) * math.sqrt(ANNUAL)
                out[(view, series)] = g.assign(rolling_vol_66=rv)
            return out

        return self._indexed(("sessions",), build)

    def backtest_returns(self, view: str, series: list[str], start, end) -> pd.DataFrame:
        lo, hi = self.date_range(start, end)
        data = self._sessions()
        frames = []
        for s in series:
            if s not in STRATEGY_SERIES:
                raise NotFound(f"unknown series {s!r}", list(STRATEGY_SERIES))
            g = data.get((view, s))
            if g is None:
                continue
            frames.append(g[(g["date"] >= lo) & (g["date"] <= hi)])
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        return out.rename(
            columns={
                "h": "weight",
                "g": "gross_return",
                "n_ret": "net_return",
                "d": "drifted_weight",
                "tau": "turnover",
                "rf": "cash_rate",
            }
        )

    def backtest_sensitivity(self, view: str) -> dict[str, pd.DataFrame]:
        """The 7.6 sensitivity grid (development only) and the lagged-financing statistics."""
        art = self.a.require("backtest")
        out = {}
        for key, name in (("grid", "sensitivity.parquet"), ("financing", "rf_lag_stats.parquet")):
            frame = (
                self.a.table(art, name) if name in art.hashes else pd.DataFrame(columns=["view"])
            )
            out[key] = frame[frame["view"] == view]
        return out

    # ---------------------------------------------------------------- VaR

    def _var_index(self) -> dict:
        art = self.a.require("var")

        def build():
            f = self.a.table(art, "forecasts.parquet")
            f = self._guard(f, "origin" if self.period == "holdout" else "target", art.artifact_id)
            return {k: g.reset_index(drop=True) for k, g in f.groupby(["view", "ticker"])}

        return self._indexed(("var",), build)

    def var_series(self, view, ticker, models, method, start, end) -> pd.DataFrame:
        lo, hi = self.date_range(start, end)
        g = self._var_index().get((view, ticker))
        if g is None:
            return pd.DataFrame()
        names = [VAR_BASELINE] if method == "hs" else models
        sel = g[(g["method"] == method) & g["model"].isin(names)]
        sel = sel[(sel["target"] >= lo) & (sel["target"] <= hi)]
        return (
            sel.drop(columns=["view", "ticker", "target_pos"])
            .rename(columns={"R": "asset_return", "sigma2": "sigma2_daily"})
            .sort_values(["model", "target"], kind="stable")
            .reset_index(drop=True)
        )

    def var_coverage(self, view, ticker, method, models) -> pd.DataFrame:
        art = self.a.require("var")
        c = self.a.table(art, "coverage.parquet")
        c = c[(c["view"] == view) & (c["method"] == method)]
        if method != "hs":
            c = c[c["model"].isin(models)]
        if ticker:
            c = c[c["ticker"] == ticker]
        return c

    def var_cuts(self, view, ticker, method, models) -> pd.DataFrame:
        art = self.a.require("var")
        c = self.a.table(art, "cuts.parquet")
        c = c[(c["view"] == view) & (c["method"] == method) & (c["ticker"] == ticker)]
        if method != "hs":
            c = c[c["model"].isin(models)]
        return c

    def var_models(self, role: str) -> list[str]:
        if role == "primary":
            return list(PRIMARY_MODELS)
        if role == "robustness":
            return [VAR_DIAGNOSTIC]
        raise BadRequest("VaR uses the primary set only (R0); role=robustness gives garch_5d")

    # ---------------------------------------------------------------- overview

    def assets(self) -> pd.DataFrame:
        rows = []
        var = None
        if self.a.var is not None:
            var = self.a.table(self.a.var, "origins.parquet").set_index(["experiment", "ticker"])
        for e in ("A", "B"):
            targets = self._targets(e)
            preds = self._predictions(e, "rw")
            for t in self.tickers:
                tg, p = targets.get(t), preds.get(t)
                row = {
                    "experiment": e,
                    "asset": t,
                    "first_target_origin": tg.index.min() if tg is not None else None,
                    "last_target_origin": tg.index.max() if tg is not None else None,
                    "first_forecast_origin": p["date"].min() if p is not None else None,
                    "last_forecast_origin": p["date"].max() if p is not None else None,
                    "forecast_origins": len(p) if p is not None else 0,
                }
                if var is not None and (e, t) in var.index:
                    o = var.loc[(e, t)]
                    if self.period == "holdout":
                        row["var_first_evaluated_origin"] = o["first_holdout_eval_origin"]
                        row["var_evaluated_sessions"] = int(o["holdout_evaluated"])
                    else:
                        row["var_first_evaluated_origin"] = o["first_eval_origin"]
                        row["var_evaluated_sessions"] = int(o["evaluated"])
                rows.append(row)
        return pd.DataFrame(rows)

    def provenance(self) -> dict:
        def code(man):
            c = man.get("code", {})
            return {"commit": c.get("commit"), "dirty": c.get("dirty")}

        def env(man):
            return {k: v for k, v in man.get("environment", {}).items() if k != "platform"}

        out = {
            "snapshot_id": self.a.snapshot_id,
            "config_hash": {e: self.a.config_hash(e) for e in ("A", "B")},
            "period": self.period,
            "development_only": self.period == "development",
            "holdout_start": self.holdout_start.date().isoformat(),
            "artifacts": [],
            "missing": dict(self.a.missing),
        }
        arts: list[Artifact] = [*self.a.features.values()]
        for e in ("A", "B"):
            arts += list(self.a.predictions[e].values())
        arts += [x for x in (self.a.evaluation, self.a.backtest, self.a.var) if x is not None]
        arts += self.a.robustness
        for art in arts:
            man = art.manifest
            out["artifacts"].append(
                {
                    "group": art.group,
                    "id": art.artifact_id,
                    "role": man.get("role"),
                    "created_utc": man.get("created_utc"),
                    "code": code(man),
                    "environment": env(man),
                    "content_sha256": man.get("content_sha256"),
                    "includes_holdout": man.get("includes_holdout"),
                }
            )
        return out

    def views(self) -> tuple[str, ...]:
        return VIEWS
