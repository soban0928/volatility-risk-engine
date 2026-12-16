"""Fixed narrative findings, each tied to the artifacts it was checked against.

The text is written by hand from stored results. It is served only when every
artifact it names is the one currently loaded; otherwise the API reports it as
stale and withholds the text, so prose never sits beside incompatible numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

from volengine.api.artifacts import ArtifactSet


@dataclass(frozen=True)
class Findings:
    period: str  # "development" or "holdout"
    artifacts: dict[str, str]  # group -> artifact id the text was checked against
    checked: str  # date the text was checked against those artifacts
    items: tuple[tuple[str, str], ...]  # (headline, detail)


DEVELOPMENT = Findings(
    period="development",
    artifacts={
        "evaluation": "dev-ten-Ad937a1d3-Bfa4645b6-ewc",
        "backtest": "dev-Ad937a1d3-Bfa4645b6-82b0edbcba",
        "var": "dev-Ad937a1d3-Bfa4645b6-aa59ce910e",
    },
    checked="2026-12-12",
    items=(),
)

HOLDOUT = Findings(
    period="holdout",
    artifacts={
        "evaluation": "holdout-ten-Ad937a1d3-Bfa4645b6-ewc",
        "backtest": "holdout-Ad937a1d3-Bfa4645b6-424cd81850",
        "var": "holdout-Ad937a1d3-Bfa4645b6-c38a6786d1",
    },
    checked="2026-12-12",
    items=(),
)

ALL = {"development": DEVELOPMENT, "holdout": HOLDOUT}


def loaded_ids(groups: ArtifactSet) -> dict[str, str | None]:
    """Ids of the evaluation, backtest and VaR artifacts loaded in ``groups``."""
    return {
        g: (getattr(groups, g).artifact_id if getattr(groups, g, None) is not None else None)
        for g in ("evaluation", "backtest", "var")
    }


def resolve(findings: Findings, loaded: dict[str, str | None]) -> dict:
    """The findings if every named artifact is loaded, else a stale notice without text."""
    mismatched = {
        g: {"checked_against": a, "loaded": loaded.get(g)}
        for g, a in findings.artifacts.items()
        if loaded.get(g) != a
    }
    current = not mismatched
    return {
        "period": findings.period,
        "status": "current" if current else "stale",
        "checked": findings.checked,
        "artifacts": findings.artifacts,
        "mismatched": mismatched,
        "items": ([{"headline": h, "detail": d} for h, d in findings.items] if current else []),
        "note": (
            "Fixed text checked by hand against the named artifacts; provisional."
            if current
            else "The loaded artifacts differ from those this text was checked against; "
            "the text is withheld."
        ),
    }


# ------------------------------------------------------------------------- governance


@dataclass(frozen=True)
class Governance:
    """Release governance of the real research run, tied to the artifacts it describes.

    Transcribed from docs/HOLDOUT_RESULTS.md 1.1 and docs/review/m9/environment_py312.md.
    Served only when the loaded artifacts are those named here (as for the findings), so
    it can never be shown beside a different or synthetic artifact set.
    """

    snapshot: str
    artifacts: dict[str, str]  # holdout group -> artifact id
    items: tuple[tuple[str, str, str], ...]  # (label, value, source)


GOVERNANCE = Governance(
    snapshot="20261117T001257Z-a6bcd8bb",
    artifacts=dict(HOLDOUT.artifacts),
    items=(
        (
            "Original holdout tag",
            "spec-frozen → 38fa067e10d724577965aa522216981b7a3bad6b",
            "docs/HOLDOUT_RESULTS.md 1.1",
        ),
        (
            "Corrective holdout tag (governing)",
            "spec-frozen-fix1 → ea95c56596787c338587bbccd52fe14832dfe49a",
            "docs/HOLDOUT_RESULTS.md 1.1",
        ),
        (
            "Evaluation fix commit",
            "c3312385ae3a5de1ec087a61fbe8250072a744a3",
            "docs/review/M9_HOLDOUT_INCIDENT.md",
        ),
        ("Holdout start (first holdout origin)", "2024-11-14", "docs/HOLDOUT_RESULTS.md 1.1"),
        (
            "Canonical environment",
            "Python 3.12.16 · numpy 2.5.5 · pandas 3.1.1 · scipy 1.18.1 · "
            "arch 9.0.0 · xgboost 3.4.1 · statsmodels 0.15.0 · pyarrow 26.0.1",
            "docs/review/m9/environment_py312.md",
        ),
        (
            "Lockfile SHA-256",
            "7dc9571fe8379d6254916a693d8ee5c098a74bbb8381018cb0fe1f6f307c7d48",
            "docs/review/m9/environment_py312.md",
        ),
    ),
)


def governance(snapshot_id: str, holdout_loaded: dict[str, str | None] | None) -> dict | None:
    """The governance record if the loaded snapshot and holdout artifacts match it."""
    if snapshot_id != GOVERNANCE.snapshot or holdout_loaded is None:
        return None
    if any(holdout_loaded.get(g) != a for g, a in GOVERNANCE.artifacts.items()):
        return None
    return {
        "items": [{"label": a, "value": b, "source": c} for a, b, c in GOVERNANCE.items],
        "note": "Transcribed from the named documents and shown only beside the artifacts "
        "they describe.",
    }
