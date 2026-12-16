"""Command-line entry point.

Commands exist only for implemented milestones. Pipeline stages (features,
walkforward, evaluate, backtest, var, report) are added by the milestone that
implements them; no placeholder commands are registered.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from volengine import __version__
from volengine.config import Config, ConfigError, load_config
from volengine.logging_setup import LEVELS, setup_logging

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_CONFIG_ERROR = 2


def _cmd_config_show(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    payload = {"config_hash": cfg.config_hash(), "config": cfg.to_dict()}
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return EXIT_OK


def _cmd_config_hash(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    log.debug("loaded experiment %s", cfg.experiment)
    sys.stdout.write(cfg.config_hash() + "\n")
    return EXIT_OK


def _cmd_snapshot_create(args: argparse.Namespace) -> int:
    from volengine.data import sources, store

    configs: list[Config] = [load_config(path) for path in args.config]
    root = store.snapshots_root(configs[0])
    try:
        if args.from_raw is None:
            log.info("downloading new data; this needs network access")
            raw = sources.fetch_all(configs[0].data)
        else:
            log.info("re-using raw data of snapshot %s; no download", args.from_raw)
            raw = store.load_raw(root, args.from_raw)
        snapshot_id = store.create_snapshot(raw, configs, root, derived_from=args.from_raw)
    except (sources.DownloadError, store.SnapshotError, ValueError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    log.info("report: %s", root / snapshot_id / store.REPORT_NAME)
    log.info("to use it, set data.snapshot_id to this identifier in the experiment configs")
    sys.stdout.write(snapshot_id + "\n")
    return EXIT_OK


def _cmd_snapshot_list(args: argparse.Namespace) -> int:
    from volengine.data import store

    cfg = load_config(args.config)
    for manifest in store.list_snapshots(store.snapshots_root(cfg)):
        d_end = manifest.get("dates", {}).get("d_end", "-")
        pinned = (
            "  <- pinned in this config" if manifest["snapshot_id"] == cfg.data.snapshot_id else ""
        )
        line = f"{manifest['snapshot_id']}  status={manifest['status']}  d_end={d_end}{pinned}"
        sys.stdout.write(line + "\n")
    return EXIT_OK


def _cmd_snapshot_verify(args: argparse.Namespace) -> int:
    from volengine.data import store

    cfg = load_config(args.config)
    snapshot_id = args.snapshot or cfg.data.snapshot_id
    if snapshot_id is None:
        log.error("no snapshot given and data.snapshot_id is not set in the config")
        return EXIT_FAILURE
    try:
        problems = store.verify_snapshot(store.snapshots_root(cfg), snapshot_id)
    except store.SnapshotError as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    for problem in problems:
        log.error("%s", problem)
    if problems:
        return EXIT_FAILURE
    sys.stdout.write(f"{snapshot_id}: all recorded hashes match\n")
    return EXIT_OK


def _holdout_gate(args: argparse.Namespace, stage: str) -> bool | None:
    """``None`` if a requested holdout run is refused; else whether it is a holdout run."""
    if not getattr(args, "holdout", False):
        return False
    from volengine import holdout

    try:
        info = holdout.authorise()
    except holdout.HoldoutError as exc:
        log.error("holdout run refused: %s", exc)
        return None
    holdout.append_log(f"- stage: `{stage}`\n- commit: `{info['commit']}` (tag `{info['tag']}`)")
    return True


def _cmd_features_build(args: argparse.Namespace) -> int:
    from volengine.data.store import SnapshotError
    from volengine.features import build

    cfg = load_config(args.config)
    mode = _holdout_gate(args, f"features build {cfg.experiment}")
    if mode is None:
        return EXIT_FAILURE
    try:
        identifier, written, feature_set, _ = build.build_and_store(cfg, include_holdout=mode)
    except (SnapshotError, build.FeatureSetError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    location = build.features_root(cfg) / identifier
    if written:
        log.info("wrote %s", location)
    else:
        log.info("%s already exists and the rebuild is identical; nothing written", location)
    for tier, rows in build.feature_summary(feature_set).items():
        log.info("usable rows, tier %s: %d", tier, rows)
    sys.stdout.write(identifier + "\n")
    return EXIT_OK


def _cmd_walkforward(args: argparse.Namespace) -> int:
    from volengine.data.store import SnapshotError, load_dataset
    from volengine.features.build import (
        FeatureSetError,
        feature_set_id,
        load_feature_set,
        read_feature_manifest,
    )
    from volengine.models.base import ROBUSTNESS
    from volengine.models.baselines import baseline_models
    from volengine.models.garch import garch_models
    from volengine.models.robustness import robustness_models
    from volengine.models.xgb import xgb_models
    from volengine.validation import walkforward as wf

    cfg = load_config(args.config)
    every = [
        *baseline_models(cfg),
        *garch_models(cfg),
        *xgb_models(cfg),
        *robustness_models(cfg),
    ]
    available = {m.name: m for m in every}
    # Default: every primary and secondary model implemented so far.
    names = args.model or [m.name for m in every if m.role != ROBUSTNESS]
    unknown = sorted(set(names) - set(available))
    if unknown:
        log.error("unknown model(s): %s; available: %s", unknown, sorted(available))
        return EXIT_FAILURE
    mode = _holdout_gate(args, f"walkforward {cfg.experiment} {' '.join(names)}")
    if mode is None:
        return EXIT_FAILURE
    try:
        # Development data only unless this is the authorised holdout run.
        dataset = load_dataset(cfg, include_holdout=mode)
        feature_set = load_feature_set(cfg, include_holdout=mode)
        manifest = read_feature_manifest(cfg, feature_set_id(cfg, mode))
        models = [available[n] for n in names]
        runs = wf.run_walkforward(cfg, feature_set, dataset.calendar, models, holdout=mode)
        for run in runs:
            directory, written = wf.write_model_run(cfg, manifest, run, holdout=mode)
            state = "wrote" if written else "identical to stored; nothing written for"
            log.info("%s %s (%d forecasts)", state, directory, len(run.predictions))
    except (SnapshotError, FeatureSetError, wf.PredictionStoreError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(wf.predictions_root(cfg, mode)) + "\n")
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.data.store import SnapshotError
    from volengine.features.build import FeatureSetError
    from volengine.reporting import tables
    from volengine.validation.walkforward import PredictionStoreError

    cfgs = [load_config(path) for path in args.config]
    mode = _holdout_gate(args, "evaluate " + " ".join(c.experiment for c in cfgs))
    if mode is None:
        return EXIT_FAILURE
    period = "holdout" if mode else "development"
    try:
        models = tuple(args.model) if args.model else tables.MODEL_ORDER
        evaluations = [tables.evaluate_experiment(cfg, models, period) for cfg in cfgs]
        directory = tables.write_evaluation(evaluations, Path(cfgs[0].paths.artifacts_dir))
    except (SnapshotError, FeatureSetError, PredictionStoreError, FileExistsError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_backtest(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.backtest.engine import BacktestError
    from volengine.data.store import SnapshotError
    from volengine.features.build import FeatureSetError
    from volengine.reporting import backtest
    from volengine.validation.walkforward import PredictionStoreError

    if len(args.config) != 2:
        log.error("backtest needs two configs: experiment A, then experiment B")
        return EXIT_CONFIG_ERROR
    cfg_a, cfg_b = (load_config(path) for path in args.config)
    if cfg_a.strategy != cfg_b.strategy:
        log.error("the two configs have different strategy settings")
        return EXIT_CONFIG_ERROR
    mode = _holdout_gate(args, "backtest")
    if mode is None:
        return EXIT_FAILURE
    try:
        if mode:
            from volengine.reporting import holdout as rh

            res = rh.build_holdout_backtest(cfg_a, cfg_b)
            report, prefix = rh.holdout_backtest_report(res), "holdout"
        else:
            res = backtest.build_results(cfg_a, cfg_b)
            report, prefix = backtest.build_report(res), "dev"
        directory, written = backtest.write_backtest(
            res, Path(cfg_a.paths.artifacts_dir), report, prefix
        )
    except (
        SnapshotError,
        FeatureSetError,
        PredictionStoreError,
        BacktestError,
        FileExistsError,
    ) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    if not written:
        log.info("identical backtest already stored; nothing written")
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from volengine.api.app import create_app_from_configs
    from volengine.api.artifacts import ArtifactError

    if len(args.config) != 2:
        log.error("serve needs two configs: experiment A, then experiment B")
        return EXIT_CONFIG_ERROR
    try:
        # Development artifacts are required; the holdout period is served if present.
        app = create_app_from_configs(*args.config)
    except ArtifactError as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(f"dashboard: http://{args.host}:{args.port}/dashboard\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    """Build the synthetic demonstration if it is missing, then serve it (docs/DEMO.md)."""
    from volengine import demo

    root = Path(args.root).resolve()
    if not (root / "artifacts").exists():
        sys.stdout.write(f"building the synthetic demonstration in {root} (a few minutes, once)\n")
        t0 = time.perf_counter()
        demo.build(root, progress=lambda m: sys.stdout.write(f"  {m}\n"))
        sys.stdout.write(f"built in {time.perf_counter() - t0:.0f}s\n")
    if args.build_only:
        return EXIT_OK
    a, b = demo.config_paths(root)
    args.config = [str(a), str(b)]
    return _cmd_serve(args)


def _cmd_var(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.backtest.engine import BacktestError
    from volengine.data.store import SnapshotError
    from volengine.features.build import FeatureSetError
    from volengine.reporting import var
    from volengine.risk.var import VarError
    from volengine.validation.walkforward import PredictionStoreError

    if len(args.config) != 2:
        log.error("var needs two configs: experiment A, then experiment B")
        return EXIT_CONFIG_ERROR
    cfg_a, cfg_b = (load_config(path) for path in args.config)
    if cfg_a.var != cfg_b.var:
        log.error("the two configs have different var settings")
        return EXIT_CONFIG_ERROR
    mode = _holdout_gate(args, "var")
    if mode is None:
        return EXIT_FAILURE
    try:
        if mode:
            from volengine.reporting import holdout as rh

            res = rh.build_holdout_var(cfg_a, cfg_b)
            report, prefix = rh.holdout_var_report(res), "holdout"
        else:
            res = var.build_results(cfg_a, cfg_b)
            report, prefix = var.build_report(res), "dev"
        directory, written = var.write_var(res, Path(cfg_a.paths.artifacts_dir), report, prefix)
    except (
        SnapshotError,
        FeatureSetError,
        PredictionStoreError,
        BacktestError,
        VarError,
        FileExistsError,
    ) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    if not written:
        log.info("identical VaR evaluation already stored; nothing written")
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_robustness_dm(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.reporting.robustness import write_dm_calibration

    cfg = load_config(args.config)
    try:
        directory = write_dm_calibration(Path(cfg.paths.artifacts_dir))
    except FileExistsError as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_robustness_study(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.reporting import robustness as rob

    writer = {
        "dm-confirmation": rob.write_dm_confirmation,
        "mz-calibration": rob.write_mz_calibration,
    }[args.robustness_command]
    cfg = load_config(args.config)
    try:
        directory = writer(Path(cfg.paths.artifacts_dir))
    except FileExistsError as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_robustness_har(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.data.store import SnapshotError
    from volengine.features.build import FeatureSetError
    from volengine.reporting import tables
    from volengine.reporting.robustness import write_har_diagnostics
    from volengine.validation.walkforward import PredictionStoreError

    cfgs = [load_config(path) for path in args.config]
    if [c.experiment for c in cfgs] != ["A", "B"]:
        log.error("give the experiment A config, then the experiment B config")
        return EXIT_FAILURE
    try:
        a, b = (tables.evaluate_experiment(c) for c in cfgs)
        directory = write_har_diagnostics(a, b, Path(cfgs[0].paths.artifacts_dir))
    except (SnapshotError, FeatureSetError, PredictionStoreError, FileExistsError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def _cmd_robustness_evaluate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from volengine.data.store import SnapshotError
    from volengine.features.build import FeatureSetError
    from volengine.reporting import tables
    from volengine.reporting.robustness import log_har_section
    from volengine.validation.walkforward import PredictionStoreError

    cfgs = [load_config(path) for path in args.config]
    models = (*tables.MODEL_ORDER, *args.model)
    mode = _holdout_gate(args, "robustness evaluate " + " ".join(args.model))
    if mode is None:
        return EXIT_FAILURE
    period = "holdout" if mode else "development"
    try:
        evaluations = [tables.evaluate_experiment(cfg, models, period) for cfg in cfgs]
        directory = tables.write_evaluation(
            evaluations,
            Path(cfgs[0].paths.artifacts_dir),
            robustness=True,
            title="Robustness evaluation: "
            + ", ".join(tables.MODEL_ORDER)
            + " and "
            + ", ".join(args.model),
            preamble=log_har_section(evaluations) if "har_log" in args.model else "",
        )
    except (SnapshotError, FeatureSetError, PredictionStoreError, FileExistsError) as exc:
        log.error("%s", exc)
        return EXIT_FAILURE
    sys.stdout.write(str(directory) + "\n")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="volengine",
        description="Volatility forecasting and risk targeting engine.",
    )
    parser.add_argument("--version", action="version", version=f"volengine {__version__}")
    parser.add_argument("--log-level", default="INFO", choices=LEVELS, help="default: INFO")
    parser.add_argument("--log-file", default=None, help="also write log lines to this file")
    commands = parser.add_subparsers(dest="command", required=True)
    config_help = "path to an experiment YAML file"

    config = commands.add_parser("config", help="inspect a configuration file")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    show = config_commands.add_parser("show", help="validate a config and print it as JSON")
    show.add_argument("--config", required=True, help=config_help)
    show.set_defaults(handler=_cmd_config_show)
    hash_ = config_commands.add_parser("hash", help="validate a config and print its hash")
    hash_.add_argument("--config", required=True, help=config_help)
    hash_.set_defaults(handler=_cmd_config_hash)

    snapshot = commands.add_parser("snapshot", help="create, list and verify data snapshots")
    snapshot_commands = snapshot.add_subparsers(dest="snapshot_command", required=True)
    create = snapshot_commands.add_parser(
        "create",
        help="download data (or re-use a snapshot's raw data) and write a new snapshot",
    )
    create.add_argument(
        "--config",
        required=True,
        action="append",
        help=config_help + "; repeat to record several experiments' windows in one snapshot",
    )
    create.add_argument(
        "--from-raw",
        metavar="SNAPSHOT_ID",
        default=None,
        help="do not download: re-clean the raw data of this existing snapshot into a new one",
    )
    create.set_defaults(handler=_cmd_snapshot_create)
    list_ = snapshot_commands.add_parser("list", help="list snapshots on disk")
    list_.add_argument("--config", required=True, help=config_help)
    list_.set_defaults(handler=_cmd_snapshot_list)
    verify = snapshot_commands.add_parser("verify", help="recompute and check a snapshot's hashes")
    verify.add_argument("--config", required=True, help=config_help)
    verify.add_argument("--snapshot", default=None, help="default: data.snapshot_id of the config")
    verify.set_defaults(handler=_cmd_snapshot_verify)

    features = commands.add_parser("features", help="build feature and target datasets")
    features_commands = features.add_subparsers(dest="features_command", required=True)
    fbuild = features_commands.add_parser(
        "build",
        help="build features and targets from the pinned snapshot (development by default)",
    )
    fbuild.add_argument("--config", required=True, help=config_help)
    fbuild.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    fbuild.set_defaults(handler=_cmd_features_build)

    walk = commands.add_parser(
        "walkforward",
        help="run models over the walk-forward schedule (development by default)",
    )
    walk.add_argument("--config", required=True, help=config_help)
    walk.add_argument(
        "--model",
        action="append",
        default=None,
        help="model to run (repeatable); default: every primary and secondary model",
    )
    walk.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    walk.set_defaults(handler=_cmd_walkforward)

    evaluate = commands.add_parser(
        "evaluate",
        help="evaluate stored predictions of one or two experiments (development by default)",
    )
    evaluate.add_argument("--config", required=True, action="append", help=config_help)
    evaluate.add_argument(
        "--model", action="append", help="model to evaluate (repeatable; default: primary set)"
    )
    evaluate.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    evaluate.set_defaults(handler=_cmd_evaluate)

    bt = commands.add_parser(
        "backtest",
        help="backtest of the volatility-targeted SPY strategies (development by default)",
    )
    bt.add_argument(
        "--config", required=True, action="append", help="experiment A config, then experiment B"
    )
    bt.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    bt.set_defaults(handler=_cmd_backtest)

    vr = commands.add_parser(
        "var",
        help="one-day 95%% VaR and coverage tests (development by default)",
    )
    vr.add_argument("--config", required=True, action="append", help="A config, then B config")
    vr.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    vr.set_defaults(handler=_cmd_var)

    srv = commands.add_parser(
        "serve", help="read-only research API and dashboard over stored artifacts (milestone 8)"
    )
    srv.add_argument("--config", required=True, action="append", help="A config, then B config")
    srv.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(handler=_cmd_serve)

    dm = commands.add_parser(
        "demo",
        help="build (once) and serve the synthetic demonstration dashboard; offline (docs/DEMO.md)",
    )
    dm.add_argument("--root", default="demo", help="demonstration directory (default ./demo)")
    dm.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    dm.add_argument("--port", type=int, default=8000)
    dm.add_argument("--build-only", action="store_true", help="build the artifacts and exit")
    dm.set_defaults(handler=_cmd_demo)

    robust = commands.add_parser(
        "robustness", help="milestone 3 follow-up: separately identified robustness artifacts"
    )
    robust_commands = robust.add_subparsers(dest="robustness_command", required=True)
    rdm = robust_commands.add_parser(
        "dm-calibration", help="Monte Carlo calibration of DM inference (synthetic data only)"
    )
    rdm.add_argument("--config", required=True, help=config_help + " (artifacts location only)")
    rdm.set_defaults(handler=_cmd_robustness_dm)
    for name, text in (
        ("dm-confirmation", "confirmation run of the adopted EWC DM test on new seeds"),
        ("mz-calibration", "Monte Carlo calibration of the Mincer-Zarnowitz joint test"),
    ):
        sub = robust_commands.add_parser(name, help=text + " (synthetic data only)")
        sub.add_argument("--config", required=True, help=config_help + " (artifacts location only)")
        sub.set_defaults(handler=_cmd_robustness_study)
    rhar = robust_commands.add_parser(
        "har-diagnostics", help="diagnose experiment A's har refit of 2020-03-27"
    )
    rhar.add_argument("--config", required=True, action="append", help="A config, then B config")
    rhar.set_defaults(handler=_cmd_robustness_har)
    reval = robust_commands.add_parser(
        "evaluate", help="evaluate the baselines plus robustness models (separate directory)"
    )
    reval.add_argument("--config", required=True, action="append", help=config_help)
    reval.add_argument("--model", action="append", required=True, help="robustness model to add")
    reval.add_argument(
        "--holdout",
        action="store_true",
        help="the single authorised holdout run: full snapshot; needs a clean tree at the "
        "local tag spec-frozen (docs/HOLDOUT_PROTOCOL.md)",
    )
    reval.set_defaults(handler=_cmd_robustness_evaluate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, args.log_file)
    try:
        return args.handler(args)
    except ConfigError as exc:
        log.error("%s", exc)
        return EXIT_CONFIG_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
