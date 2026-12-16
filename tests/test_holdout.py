"""Holdout plumbing on synthetic data: authorisation, period selection, boundary conventions."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_raw_set, pin_snapshot
from tests.test_backtest import _fake_predictions
from volengine import holdout
from volengine.cli import EXIT_FAILURE, main

# --------------------------------------------------------------------------- authorisation


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "test@example.invalid")
    _git(r, "config", "user.name", "test")
    (r / "a.txt").write_text("a")
    _git(r, "add", "a.txt")
    _git(r, "commit", "-q", "-m", "one")
    return r


def test_authorise_needs_the_tag_at_head_and_a_clean_tree(repo: Path):
    with pytest.raises(holdout.HoldoutError, match="no local tag"):
        holdout.authorise(repo)
    _git(repo, "tag", holdout.TAG)
    info = holdout.authorise(repo)
    assert info["commit"] == _git(repo, "rev-parse", "HEAD")
    (repo / "a.txt").write_text("changed")
    with pytest.raises(holdout.HoldoutError, match="not clean"):
        holdout.authorise(repo)
    _git(repo, "commit", "-q", "-am", "two")  # tag now points at an older commit
    with pytest.raises(holdout.HoldoutError, match="is not the commit tagged"):
        holdout.authorise(repo)


def test_corrective_tag_governs_and_the_original_no_longer_authorises(repo: Path):
    _git(repo, "tag", holdout.TAG)
    original = _git(repo, "rev-parse", "HEAD")
    (repo / "a.txt").write_text("fixed")
    _git(repo, "commit", "-q", "-am", "fix")
    with pytest.raises(holdout.HoldoutError, match="is not the commit tagged spec-frozen"):
        holdout.authorise(repo)
    _git(repo, "tag", holdout.CORRECTIVE_TAGS[0])
    assert holdout.authorise(repo)["tag"] == holdout.CORRECTIVE_TAGS[0]
    assert _git(repo, "rev-parse", f"{holdout.TAG}^{{commit}}") == original  # never moved
    _git(repo, "checkout", "-q", original)
    with pytest.raises(holdout.HoldoutError, match="is not the commit tagged spec-frozen-fix1"):
        holdout.authorise(repo)


def test_authorise_ignores_only_the_holdout_log(repo: Path):
    (repo / "docs").mkdir()
    (repo / "docs" / "HOLDOUT_LOG.md").write_text("log")
    _git(repo, "add", "docs")
    _git(repo, "commit", "-q", "-m", "log")
    _git(repo, "tag", holdout.TAG)
    (repo / "docs" / "HOLDOUT_LOG.md").write_text("log\nentry")
    holdout.authorise(repo)  # the run's own log entry is allowed
    (repo / "docs" / "other.md").write_text("x")
    with pytest.raises(holdout.HoldoutError, match="not clean"):
        holdout.authorise(repo)


def test_append_log_creates_and_appends(tmp_path: Path):
    log = tmp_path / "HOLDOUT_LOG.md"
    holdout.append_log("- stage: `a`", log)
    holdout.append_log("- stage: `b`", log)
    text = log.read_text()
    assert text.startswith("# Holdout log") and text.index("`a`") < text.index("`b`")


def test_cli_holdout_flags_are_refused_without_authorisation(tmp_configs, monkeypatch):
    def refuse(*_a, **_k):
        raise holdout.HoldoutError("not authorised")

    monkeypatch.setattr(holdout, "authorise", refuse)
    a, b = str(tmp_configs["A"]), str(tmp_configs["B"])
    for argv in (
        ["features", "build", "--config", a, "--holdout"],
        ["walkforward", "--config", a, "--holdout"],
        ["evaluate", "--config", a, "--holdout"],
        ["robustness", "evaluate", "--config", a, "--model", "har_log", "--holdout"],
        ["backtest", "--config", a, "--config", b, "--holdout"],
        ["var", "--config", a, "--config", b, "--holdout"],
    ):
        assert main(argv) == EXIT_FAILURE, argv


# --------------------------------------------------------------------------- end to end


@pytest.fixture
def stored(tmp_configs, cfg_a, cfg_b):
    """Snapshot, development and full-calendar feature sets, synthetic forecasts in both modes."""
    from volengine.data.store import create_snapshot, snapshots_root
    from volengine.features.build import build_and_store, load_feature_set

    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    pinned = {k: pin_snapshot(tmp_configs[k], snapshot) for k in ("A", "B")}
    for cfg in pinned.values():
        build_and_store(cfg)
        build_and_store(cfg, include_holdout=True)
    first = np.sort(load_feature_set(pinned["A"]).features["date"].unique())[300]
    for cfg in pinned.values():
        _fake_predictions(cfg, first, exact_ewma=True)
        _fake_predictions(cfg, first, exact_ewma=True, holdout=True)
    return pinned


def _h(cfg) -> pd.Timestamp:
    from volengine.data.store import load_dataset

    return load_dataset(cfg).dates.holdout_start


def test_features_before_the_boundary_match_the_development_set(stored):
    from volengine.features.build import load_feature_set

    cfg = stored["A"]
    dev = load_feature_set(cfg).features
    full = load_feature_set(cfg, include_holdout=True).features
    h = _h(cfg)
    assert dev["date"].max() < h <= full["date"].max()
    key = ["ticker", "date"]
    pre = full[full["date"] < h].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(pre, dev.sort_values(key).reset_index(drop=True))


def test_prediction_stores_are_separate_and_mode_checked(stored):
    from volengine.validation import walkforward as wf

    cfg = stored["A"]
    assert wf.predictions_root(cfg) != wf.predictions_root(cfg, holdout=True)
    assert wf.read_model_manifest(cfg, "rw", holdout=True)["includes_holdout"] is True
    assert wf.load_model_run(cfg, "rw").predictions["date"].max() < _h(cfg)
    assert wf.load_model_run(cfg, "rw", holdout=True).predictions["date"].max() >= _h(cfg)


def test_holdout_evaluation_scores_only_holdout_origins(stored, tmp_path, monkeypatch):
    from volengine.reporting import tables

    evs = [tables.evaluate_experiment(c, period="holdout") for c in stored.values()]
    for ev, cfg in zip(evs, stored.values(), strict=True):
        assert ev.common["date"].min() >= _h(cfg)
        assert (ev.losses["date"] >= _h(cfg)).all()
    # Regression: the report's schedule sections rebuild the schedule from row-aligned
    # features and targets; the holdout evaluation must keep them aligned.
    for ev in evs:
        assert len(ev.features) == len(ev.targets)
        assert len(tables.split_examples(ev)) and len(tables.activation_table(ev))
    dev = tables.evaluate_experiment(stored["A"])
    assert dev.common["date"].max() < _h(stored["A"])
    # The fake runs carry no fit tables; the sections that read them are not under test here.
    monkeypatch.setattr(tables, "experiment_section", lambda ev: [])
    monkeypatch.setattr(tables, "identical_dates_section", lambda a, b: [])
    directory = tables.write_evaluation(evs, tmp_path, title="Holdout evaluation")
    assert directory.name.startswith("holdout-ten-")
    import json

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["includes_holdout"] is True and manifest["period"] == "holdout"
    assert "Holdout period" in (directory / "report.md").read_text()
    with pytest.raises(ValueError, match="different periods"):
        tables.write_evaluation([evs[0], dev], tmp_path)


def test_holdout_backtest_starts_fresh_at_the_boundary(stored, tmp_path):
    from volengine.reporting import backtest as RB
    from volengine.reporting import holdout as rh

    a, b = stored["A"], stored["B"]
    res = rh.build_holdout_backtest(a, b)
    o = res.tables["origins"].set_index("view")
    assert (o["first_origin"] >= _h(a)).all()
    assert o.loc["A", "first_origin"] == o.loc["B_on_A", "first_origin"]
    sl = res.tables["slice"]
    assert set(sl["view"]) == {
        "A_continuous_slice",
        "B_on_A_continuous_slice",
        "B_continuous_slice",
    }
    stats = res.tables["stats"]
    assert not (set(stats["series"]) & {"garch_tol", "xgb_close"})
    assert "sensitivity" not in res.tables  # development only (7.6)
    assert res.provenance["includes_holdout"] is True
    directory, written = RB.write_backtest(
        res, tmp_path, rh.holdout_backtest_report(res), "holdout"
    )
    assert written and directory.name.startswith("holdout-A")
    assert "Initialisation" in (directory / "report.md").read_text()


def test_holdout_var_keeps_the_residual_history(stored, tmp_path):
    from volengine.reporting import holdout as rh
    from volengine.reporting import var as RV

    a, b = stored["A"], stored["B"]
    res = rh.build_holdout_var(a, b)
    f = res.tables["forecasts"]
    assert (f.loc[f["view"] != "B", "origin"] >= _h(a)).all()
    o = res.tables["origins"]
    # The residual history carries over: more residuals at H than holdout origins before it.
    assert (o["residuals_at_first_holdout_origin"] > 0).all()
    comb = res.tables["combined_coverage"]
    cov = res.tables["coverage"]
    key = ["view", "ticker", "model", "method"]
    both = cov.merge(comb, on=key, suffixes=("_h", "_c"))
    assert (both["T_c"] > both["T_h"]).all()
    directory, written = RV.write_var(res, tmp_path, rh.holdout_var_report(res), "holdout")
    assert written and directory.name.startswith("holdout-A")
