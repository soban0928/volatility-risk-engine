"""Holdout authorisation, period selection and the holdout log (``docs/HOLDOUT_PROTOCOL.md``).

The holdout run is allowed only from a clean working tree whose ``HEAD`` carries
the local tag ``spec-frozen`` (specification H3). Period selection is by
forecast origin: holdout origins are ``t >= H`` (H1). Nothing here changes a
model, feature, target or evaluation rule.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

TAG = "spec-frozen"
# Owner-approved corrective tags, oldest first. The original tag is never moved; the
# newest corrective tag that exists governs (docs/HOLDOUT_LOG.md, 2026-12-12 incident).
CORRECTIVE_TAGS = ("spec-frozen-fix1",)
REPO = Path(__file__).resolve().parents[2]
LOG = REPO / "docs" / "HOLDOUT_LOG.md"
PERIODS = ("development", "holdout")


class HoldoutError(RuntimeError):
    """The holdout run is not authorised or its inputs are inconsistent."""


def _git(*args: str, repo: Path = REPO) -> str:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise HoldoutError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def authorise(repo: Path = REPO) -> dict[str, str]:
    """Refuse unless the tree is clean and ``HEAD`` is the commit of the governing tag.

    The governing tag is the newest owner-approved corrective tag that exists, else
    ``spec-frozen``. Only one commit is ever authorised at a time.
    """
    # The run itself appends to the holdout log; that one file may differ from HEAD.
    dirty = [
        line
        for line in _git("status", "--porcelain", repo=repo).splitlines()
        # "XY path"; the output is stripped, so take the last whitespace-separated field
        if line.split(maxsplit=1)[-1] != "docs/HOLDOUT_LOG.md"
    ]
    if dirty:
        raise HoldoutError("the working tree is not clean; commit before the holdout run")
    head = _git("rev-parse", "HEAD", repo=repo)
    tag = TAG
    for candidate in CORRECTIVE_TAGS:
        if _git("tag", "--list", candidate, repo=repo):
            tag = candidate
    try:
        tagged = _git("rev-parse", f"{tag}^{{commit}}", repo=repo)
    except HoldoutError as exc:
        raise HoldoutError(f"no local tag {tag!r}; the holdout run needs it (H3)") from exc
    if tagged != head:
        raise HoldoutError(f"HEAD {head[:12]} is not the commit tagged {tag} ({tagged[:12]})")
    return {"commit": head, "tag": tag}


def restrict_run(run, start: pd.Timestamp):
    """A model run limited to origins on or after ``start`` (predictions and no-forecast rows)."""
    return replace(
        run,
        predictions=run.predictions[run.predictions["date"] >= start].reset_index(drop=True),
        no_forecast=run.no_forecast[run.no_forecast["date"] >= start].reset_index(drop=True),
    )


def append_log(entry: str, log: Path = LOG) -> None:
    """Append one dated entry to the holdout log (created with a header if absent)."""
    if not log.exists():
        log.write_text(
            "# Holdout log (specification H3)\n\n"
            "Each holdout execution is recorded here when it happens. Protocol: "
            "`docs/HOLDOUT_PROTOCOL.md`.\n",
            encoding="utf-8",
        )
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n## {stamp}\n\n{entry.rstrip()}\n")
