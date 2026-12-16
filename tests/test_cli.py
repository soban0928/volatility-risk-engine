from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from volengine import __version__
from volengine.cli import EXIT_CONFIG_ERROR, EXIT_FAILURE, EXIT_OK, main
from volengine.config import load_config


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"volengine {__version__}"


def test_no_command_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_config_hash_prints_only_the_hash(config_a_path, capsys):
    assert main(["config", "hash", "--config", str(config_a_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert out == load_config(config_a_path).config_hash() + "\n"


def test_config_show_prints_valid_json(config_b_path, capsys):
    assert main(["config", "show", "--config", str(config_b_path)]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    cfg = load_config(config_b_path)
    assert payload["config_hash"] == cfg.config_hash()
    assert payload["config"] == cfg.to_dict()
    assert payload["config"]["experiment"] == "B"


def test_missing_config_file_exits_2_with_message(tmp_path, capsys):
    code = main(["config", "show", "--config", str(tmp_path / "absent.yaml")])
    captured = capsys.readouterr()
    assert code == EXIT_CONFIG_ERROR
    assert captured.out == ""
    assert "cannot read config file" in captured.err


def test_invalid_config_exits_2_with_message(raw_config_a, write_config, capsys):
    raw_config_a["surprise"] = True
    code = main(["config", "hash", "--config", str(write_config(raw_config_a))])
    captured = capsys.readouterr()
    assert code == EXIT_CONFIG_ERROR
    assert captured.out == ""
    assert "surprise" in captured.err


def test_log_level_debug_emits_debug_line(config_a_path, capsys):
    main(["--log-level", "DEBUG", "config", "hash", "--config", str(config_a_path)])
    assert "loaded experiment A" in capsys.readouterr().err


def test_log_file_option_writes_file(config_a_path, tmp_path, capsys):
    log_path = tmp_path / "cli.log"
    args = ["--log-level", "DEBUG", "--log-file", str(log_path)]
    main([*args, "config", "hash", "--config", str(config_a_path)])
    capsys.readouterr()
    assert "loaded experiment A" in log_path.read_text(encoding="utf-8")


def test_module_runs_as_a_subprocess(config_a_path):
    """End to end through a real interpreter: exit code, stdout and stderr separation."""
    result = subprocess.run(
        [sys.executable, "-m", "volengine.cli", "config", "hash", "--config", str(config_a_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == load_config(config_a_path).config_hash()


# --- snapshot commands ------------------------------------------------------------


@pytest.fixture
def fake_download(monkeypatch, tmp_configs):
    """Replace the network download with the synthetic dataset; count the calls."""
    from tests.conftest import make_raw_set
    from volengine.data import sources

    calls = []

    def fetch_all(data):
        calls.append(data)
        return make_raw_set(load_config(tmp_configs["A"]))

    monkeypatch.setattr(sources, "fetch_all", fetch_all)
    return calls


def _create(tmp_configs, capsys, *extra: str) -> str:
    args = [
        "snapshot",
        "create",
        "--config",
        str(tmp_configs["A"]),
        "--config",
        str(tmp_configs["B"]),
    ]
    assert main([*args, *extra]) == EXIT_OK
    return capsys.readouterr().out.strip()


def test_snapshot_create_downloads_once_and_prints_the_identifier(
    tmp_configs, fake_download, capsys
):
    from volengine.data import store

    snapshot_id = _create(tmp_configs, capsys)
    assert len(fake_download) == 1
    root = store.snapshots_root(load_config(tmp_configs["A"]))
    manifest = store.read_manifest(root, snapshot_id)
    assert manifest["status"] == "complete"
    assert set(manifest["dates"]["experiments"]) == {"A", "B"}
    assert (root / snapshot_id / "quality_report.md").is_file()


def test_snapshot_create_from_raw_does_not_download(tmp_configs, fake_download, capsys):
    import time

    from volengine.data import store

    first = _create(tmp_configs, capsys)
    time.sleep(1.1)  # identifiers have one-second resolution
    second = _create(tmp_configs, capsys, "--from-raw", first)
    assert len(fake_download) == 1  # the second snapshot re-used stored raw data
    assert second != first
    root = store.snapshots_root(load_config(tmp_configs["A"]))
    assert store.read_manifest(root, second)["derived_from"] == first
    assert (
        store.read_manifest(root, second)["clean"]["dataset_sha256"]
        == store.read_manifest(root, first)["clean"]["dataset_sha256"]
    )


def test_snapshot_create_from_unknown_snapshot_fails_cleanly(tmp_configs, fake_download, capsys):
    args = ["snapshot", "create", "--config", str(tmp_configs["A"]), "--from-raw", "nope"]
    assert main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not found" in captured.err
    assert fake_download == []


def test_snapshot_create_reports_a_download_failure(tmp_configs, monkeypatch, capsys):
    from volengine.data import sources

    def fetch_all(data):
        raise sources.DownloadError("yfinance returned nothing usable for SPY: empty frame")

    monkeypatch.setattr(sources, "fetch_all", fetch_all)
    assert main(["snapshot", "create", "--config", str(tmp_configs["A"])]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nothing usable for SPY" in captured.err


def test_snapshot_list_and_verify(tmp_configs, fake_download, capsys):
    from tests.conftest import pin_snapshot
    from volengine.data import store

    snapshot_id = _create(tmp_configs, capsys)
    config = str(tmp_configs["A"])

    assert main(["snapshot", "list", "--config", config]) == EXIT_OK
    listing = capsys.readouterr().out
    assert snapshot_id in listing
    assert "status=complete" in listing
    assert "pinned" not in listing

    assert main(["snapshot", "verify", "--config", config]) == 1  # nothing pinned, none given
    assert "snapshot_id is not set" in capsys.readouterr().err

    pin_snapshot(tmp_configs["A"], snapshot_id)
    assert main(["snapshot", "list", "--config", config]) == EXIT_OK
    assert "<- pinned in this config" in capsys.readouterr().out
    assert main(["snapshot", "verify", "--config", config]) == EXIT_OK
    assert "all recorded hashes match" in capsys.readouterr().out

    root = store.snapshots_root(load_config(tmp_configs["A"]))
    (root / snapshot_id / "clean" / "tbill.parquet").write_bytes(b"corrupted")
    assert main(["snapshot", "verify", "--config", config, "--snapshot", snapshot_id]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "clean/tbill.parquet: file hash does not match the manifest" in captured.err


def test_snapshot_list_is_empty_before_any_snapshot(tmp_configs, capsys):
    assert main(["snapshot", "list", "--config", str(tmp_configs["A"])]) == EXIT_OK
    assert capsys.readouterr().out == ""


def test_features_build_writes_once_and_rebuilds_identically(cfg_a, cfg_b, tmp_configs, capsys):
    from tests.conftest import make_raw_set, pin_snapshot
    from volengine.data.store import create_snapshot, snapshots_root

    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    pinned = pin_snapshot(tmp_configs["A"], snapshot)
    args = ["features", "build", "--config", str(tmp_configs["A"])]
    assert main(args) == EXIT_OK
    identifier = capsys.readouterr().out.strip()
    assert identifier == f"A-{pinned.config_hash()[:12]}-dev"
    assert main(args) == EXIT_OK
    assert capsys.readouterr().out.strip() == identifier


def test_features_build_without_snapshot_fails_cleanly(tmp_configs):
    assert main(["features", "build", "--config", str(tmp_configs["A"])]) == EXIT_FAILURE


def _small_xgb(monkeypatch):
    """Keep the end-to-end run fast: two grid points and at most 60 rounds."""
    import types

    from volengine.models import xgb

    real = xgb.xgb_models

    def small(cfg, target=None):
        models = real(cfg, target)
        for m in models:
            m.grid = m.grid[:2]
            m.cfg = types.SimpleNamespace(
                **{**m.cfg.model_dump(), "max_rounds": 60, "early_stopping_rounds": 10}
            )
        return models

    monkeypatch.setattr(xgb, "xgb_models", small)


def test_walkforward_and_evaluate_end_to_end(cfg_a, cfg_b, tmp_configs, capsys, monkeypatch):
    """Synthetic pinned snapshot, real config (756 rows, 21-session refits)."""
    _small_xgb(monkeypatch)
    from tests.conftest import make_raw_set, pin_snapshot
    from volengine.data.store import create_snapshot, snapshots_root
    from volengine.validation.walkforward import load_model_run, stored_models

    snapshot = create_snapshot(make_raw_set(cfg_a), [cfg_a, cfg_b], snapshots_root(cfg_a))
    pinned = pin_snapshot(tmp_configs["A"], snapshot)
    path = str(tmp_configs["A"])
    assert main(["features", "build", "--config", path]) == EXIT_OK
    assert main(["walkforward", "--config", path]) == EXIT_OK
    ten = sorted(tables_order())
    assert stored_models(pinned) == ten
    first = load_model_run(pinned, "har").predictions
    assert main(["walkforward", "--config", path]) == EXIT_OK  # identical rerun, nothing written
    assert load_model_run(pinned, "har").predictions.equals(first)
    capsys.readouterr()
    assert main(["evaluate", "--config", path]) == EXIT_OK
    directory = capsys.readouterr().out.strip()
    report = (Path(directory) / "report.md").read_text()
    assert "## Experiment A" in report and "Diebold-Mariano" in report
    assert "### GARCH(1,1) fits" in report and "### XGBoost fits and tuning" in report
    assert "frozen E3 family" in report
    assert "### Reporting cuts (E4)" in report and "Pooling decomposition" in report
    assert main(["evaluate", "--config", path]) == EXIT_FAILURE  # never overwritten
    original = {p.name: p.read_bytes() for p in Path(directory).iterdir()}

    # Robustness follow-up: a new model, a separate evaluation, originals untouched.
    assert main(["walkforward", "--config", path, "--model", "nope"]) == EXIT_FAILURE
    assert main(["walkforward", "--config", path, "--model", "har_log"]) == EXIT_OK
    assert stored_models(pinned) == sorted([*ten, "har_log"])
    assert load_model_run(pinned, "har").predictions.equals(first)
    capsys.readouterr()
    assert main(["robustness", "evaluate", "--config", path, "--model", "har_log"]) == EXIT_OK
    robust = Path(capsys.readouterr().out.strip())
    assert robust.parent.name == "robustness" and "har_log" in robust.name
    text = (robust / "report.md").read_text()
    assert "## Log-HAR" in text and "robustness" in text
    assert {p.name: p.read_bytes() for p in Path(directory).iterdir()} == original
    assert main(["walkforward", "--config", path, "--model", "garch_rolling"]) == EXIT_OK
    capsys.readouterr()
    args = ["robustness", "evaluate", "--config", path, "--model", "garch_rolling"]
    assert main(args) == EXIT_OK
    text = (Path(capsys.readouterr().out.strip()) / "report.md").read_text()
    assert "`garch_rolling` (rolling 1,260)" in text

    from volengine.reporting import tables
    from volengine.reporting.robustness import har_diagnostics
    from volengine.validation.splits import schedule_for

    ev = tables.evaluate_experiment(pinned)
    refits = schedule_for(pinned, ev.features, ev.targets, ev.calendar)
    frames, report_text = har_diagnostics(ev, ev, focus=refits[1].date)
    assert "Experiment B on the same origins" in report_text
    assert set(frames["coefficients"]["refit"]) == {r.date for r in refits[:3]}
    assert (frames["distributions"]["new_rows"] == 21).all()


def tables_order():
    from volengine.reporting.tables import MODEL_ORDER

    return MODEL_ORDER


def test_walkforward_without_feature_set_fails_cleanly(tmp_configs):
    assert main(["walkforward", "--config", str(tmp_configs["A"])]) == EXIT_FAILURE


def test_robustness_dm_calibration_command(tmp_configs, monkeypatch, capsys):
    from volengine.validation import calibration as cal

    small = cal.Design(sizes=(60,), seeds=(1, 2), reps=40)
    monkeypatch.setattr(cal, "Design", lambda: small)
    path = str(tmp_configs["A"])
    assert main(["robustness", "dm-calibration", "--config", path]) == EXIT_OK
    directory = Path(capsys.readouterr().out.strip())
    report = (directory / "report.md").read_text()
    assert "## Size (target 5%)" in report and "`ewc`" in report
    assert main(["robustness", "dm-calibration", "--config", path]) == EXIT_FAILURE


def test_robustness_confirmation_and_mz_commands(tmp_configs, monkeypatch, capsys):
    from volengine.validation import calibration as cal
    from volengine.validation import mz_calibration as mz

    monkeypatch.setattr(cal, "CONFIRMATION", cal.Design(sizes=(60,), seeds=(7,), reps=30))
    small_mz = mz.Design(sizes=(60,), seeds=(7,), reps=30)
    monkeypatch.setattr(mz, "Design", lambda: small_mz)
    path = str(tmp_configs["A"])
    assert main(["robustness", "dm-confirmation", "--config", path]) == EXIT_OK
    directory = Path(capsys.readouterr().out.strip())
    assert directory.name.startswith("dm-confirmation-")
    report = (directory / "report.md").read_text()
    assert "qlike_garch" in report and "Criterion" in report
    assert main(["robustness", "mz-calibration", "--config", path]) == EXIT_OK
    directory = Path(capsys.readouterr().out.strip())
    assert "ewc_f" in (directory / "report.md").read_text()
    assert main(["robustness", "mz-calibration", "--config", path]) == EXIT_FAILURE
