"""Artifact discovery, compatibility checks and verified, cached loading (``docs/API.md`` 2).

Every directory is derived from the two experiment configs (their hashes and
pinned snapshot); nothing here accepts a path from a request. Files are read
lazily, verified against their manifest's SHA-256 on first read, and cached.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from volengine.config import Config

PRIMARY_MODELS = ("rw", "ewma", "har", "garch", "xgb_full")
ROLES = ("primary", "secondary", "robustness")
VIEWS = ("A", "B_on_A", "B")
INFERENCE = "ewc"
PERIODS = ("development", "holdout")
PREFIX = {"development": "dev", "holdout": "holdout"}


class ArtifactError(RuntimeError):
    """An artifact is missing, inconsistent or fails verification."""

    def __init__(self, message: str, artifact: str | None = None):
        super().__init__(message)
        self.artifact = artifact


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(directory: Path, artifact_id: str, period: str = "development") -> dict[str, Any]:
    """Read a manifest; its ``includes_holdout`` flag must match the requested period."""
    path = directory / "manifest.json"
    if not path.is_file():
        raise ArtifactError(f"artifact {artifact_id} has no manifest", artifact_id)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = period == "holdout"
    if manifest.get("includes_holdout") is not expected:
        raise ArtifactError(
            f"artifact {artifact_id} is not marked "
            + ("as a holdout artifact" if expected else "development-only")
            + f"; it cannot be served as {period} data",
            artifact_id,
        )
    return manifest


def _file_hash(entry: Any) -> str:
    """Manifest file entries are a hex string or a dict with ``sha256``."""
    return entry if isinstance(entry, str) else entry["sha256"]


@dataclass
class Artifact:
    """One stored artifact directory: its id, manifest and expected file hashes."""

    group: str  # predictions, features, evaluation, robustness, backtest, var, snapshot
    artifact_id: str
    directory: Path
    manifest: dict[str, Any]
    hashes: dict[str, str]  # file name -> sha256

    def path(self, name: str) -> Path:
        if name not in self.hashes:
            raise ArtifactError(f"{self.artifact_id} does not list {name}", self.artifact_id)
        return self.directory / name


@dataclass
class ArtifactSet:
    """The internally consistent set of artifacts named by configs A and B."""

    cfgs: dict[str, Config]
    snapshot: Artifact
    features: dict[str, Artifact]
    predictions: dict[str, dict[str, Artifact]]  # experiment -> model -> artifact
    roles: dict[str, str]  # model -> role
    evaluation: Artifact | None = None
    robustness: list[Artifact] = field(default_factory=list)
    backtest: Artifact | None = None
    var: Artifact | None = None
    missing: dict[str, str] = field(default_factory=dict)  # group -> expected id
    period: str = "development"
    _cache: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---------------------------------------------------------------- loading

    def table(self, artifact: Artifact, name: str) -> pd.DataFrame:
        """A parquet table, hash-verified on first read and cached in memory."""
        key = (str(artifact.directory), name)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            path = artifact.path(name)
            if not path.is_file():
                raise ArtifactError(
                    f"{artifact.artifact_id}/{name} is missing", artifact.artifact_id
                )
            if _sha256(path) != artifact.hashes[name]:
                raise ArtifactError(
                    f"{artifact.artifact_id}/{name} does not match its manifest hash",
                    artifact.artifact_id,
                )
            frame = pd.read_parquet(path)
            self._cache[key] = frame
            return frame

    def require(self, group: str) -> Artifact:
        art = getattr(self, group)
        if art is None:
            raise ArtifactError(
                f"the {group} artifact is not available", self.missing.get(group, group)
            )
        return art

    # ---------------------------------------------------------------- provenance

    @property
    def snapshot_id(self) -> str:
        return self.snapshot.artifact_id

    def config_hash(self, experiment: str) -> str:
        return self.cfgs[experiment].config_hash()


def verify_all(aset: ArtifactSet) -> dict[str, Any]:
    """Recompute the SHA-256 of every file every served artifact lists (read-only).

    The served tables are also verified lazily on first read; this checks all files at
    once, including those not yet read, and the snapshot through its own verifier.
    """
    from volengine.data.store import verify_snapshot

    arts: list[Artifact] = [*aset.features.values()]
    for e in ("A", "B"):
        arts += list(aset.predictions[e].values())
    arts += [x for x in (aset.evaluation, aset.backtest, aset.var) if x is not None]
    arts += aset.robustness
    rows, files, bad = [], 0, 0
    for art in arts:
        wrong = [
            name
            for name, expected in sorted(art.hashes.items())
            if not (art.directory / name).is_file() or _sha256(art.directory / name) != expected
        ]
        files += len(art.hashes)
        bad += len(wrong)
        rows.append(
            {
                "group": art.group,
                "id": art.artifact_id,
                "files": len(art.hashes),
                "mismatched": wrong,
            }
        )
    try:
        problems = verify_snapshot(aset.snapshot.directory.parent, aset.snapshot_id)
    except (KeyError, OSError, ValueError) as exc:  # an unreadable manifest is a finding
        problems = [f"snapshot manifest could not be verified: {exc!r}"]
    man = aset.snapshot.manifest
    rows.insert(
        0,
        {
            "group": "snapshot",
            "id": aset.snapshot_id,
            "files": sum(len(x.get("files", [])) for x in man.get("raw", {}).get("series", []))
            + len(man.get("clean", {}).get("files", [])),
            "mismatched": problems,
        },
    )
    return {
        "artifacts": rows,
        "files_checked": files,
        "mismatches": bad,
        "snapshot_problems": len(problems),
        "ok": bad == 0 and not problems,
    }


def _hash_map(manifest: dict[str, Any]) -> dict[str, str]:
    files = manifest.get("files", {})
    out = {}
    for key, entry in files.items():
        if isinstance(entry, dict) and "path" in entry:
            out[entry["path"]] = entry["sha256"]
        else:
            out[key] = _file_hash(entry)
    return out


def _single(root: Path, pattern: str, group: str) -> Path | None:
    found = sorted(p for p in root.glob(pattern) if p.is_dir())
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ArtifactError(f"more than one {group} artifact matches: {names}", group)
    return found[0] if found else None


def discover(cfg_a: Config, cfg_b: Config, period: str = "development") -> ArtifactSet:
    """Find and check every artifact of one evaluation period named by the two configs.

    ``development`` (the default) serves only artifacts marked development-only;
    ``holdout`` only those of the logged holdout run (``docs/HOLDOUT_LOG.md``).
    Fails fast on any inconsistency.
    """
    if period not in PERIODS:
        raise ArtifactError(f"unknown period {period!r}")
    mode = prefix = PREFIX[period]
    cfgs = {"A": cfg_a, "B": cfg_b}
    if cfg_a.experiment != "A" or cfg_b.experiment != "B":
        raise ArtifactError("configs must be experiment A, then experiment B")
    root = Path(cfg_a.paths.artifacts_dir)
    if Path(cfg_b.paths.artifacts_dir) != root:
        raise ArtifactError("the two configs name different artifact directories")
    snap = cfg_a.data.snapshot_id
    if not snap or snap != cfg_b.data.snapshot_id:
        raise ArtifactError("both configs must pin the same data snapshot")

    sdir = root / "snapshots" / snap
    smanifest = json.loads((sdir / "manifest.json").read_text()) if sdir.is_dir() else None
    if smanifest is None:
        raise ArtifactError(f"snapshot {snap} is not available", snap)
    snapshot = Artifact("snapshot", snap, sdir, smanifest, {})

    features, predictions, roles = {}, {}, {}
    for e, cfg in cfgs.items():
        h = cfg.config_hash()
        fid = f"{e}-{h[:12]}-{mode}"
        fdir = root / "features" / fid
        if not fdir.is_dir():
            raise ArtifactError(f"feature set {fid} is not available", fid)
        fman = _manifest(fdir, fid, period)
        _check(fman.get("config_hash") == h and fman.get("snapshot_id") == snap, fid)
        features[e] = Artifact("features", fid, fdir, fman, _hash_map(fman))
        predictions[e] = {}
        pdir = root / "predictions" / fid
        for mdir in sorted(p for p in pdir.glob("*") if p.is_dir()):
            man = _manifest(mdir, f"{fid}/{mdir.name}", period)
            _check(
                man.get("config_hash") == h and man.get("snapshot_id") == snap,
                f"{fid}/{mdir.name}",
            )
            model, role = man["model"], man["role"]
            if role not in ROLES:
                raise ArtifactError(f"{fid}/{model} has unknown role {role!r}")
            if roles.setdefault(model, role) != role:
                raise ArtifactError(f"{model} is stored with different roles in A and B")
            predictions[e][model] = Artifact(
                "predictions", f"{fid}/{model}", mdir, man, _hash_map(man)
            )
        for m in PRIMARY_MODELS:
            if predictions[e].get(m) is None or roles.get(m) != "primary":
                raise ArtifactError(f"primary model {m} is not stored for experiment {e}")

    aset = ArtifactSet(cfgs, snapshot, features, predictions, roles, period=period)
    stamp = f"A{cfg_a.config_hash()[:8]}-B{cfg_b.config_hash()[:8]}"

    eid = f"{prefix}-ten-{stamp}-{INFERENCE}"
    edir = root / "evaluation" / eid
    if edir.is_dir():
        aset.evaluation = Artifact("evaluation", eid, edir, _manifest(edir, eid, period), {})
        aset.evaluation.hashes = _hash_map(aset.evaluation.manifest)
    else:
        aset.missing["evaluation"] = eid

    for rdir in sorted((root / "robustness").glob(f"evaluation-*-{stamp}-{INFERENCE}")):
        if rdir.name.startswith("evaluation-holdout-") != (period == "holdout"):
            continue  # each period serves only its own robustness evaluations
        man = _manifest(rdir, rdir.name, period)
        aset.robustness.append(Artifact("robustness", rdir.name, rdir, man, _hash_map(man)))

    for group in ("backtest", "var"):
        d = _single(root / group, f"{prefix}-{stamp}-*", group)
        if d is None:
            aset.missing[group] = f"{group}/{prefix}-{stamp}-<predictions>"
            continue
        man = _manifest(d, d.name, period)
        _check_derived(man, aset, d.name)
        setattr(aset, group, Artifact(group, d.name, d, man, _hash_map(man)))
    return aset


def _check(ok: bool, artifact_id: str) -> None:
    if not ok:
        raise ArtifactError(
            f"artifact {artifact_id} was built from a different config or snapshot", artifact_id
        )


def _check_derived(man: dict[str, Any], aset: ArtifactSet, artifact_id: str) -> None:
    """A backtest or VaR artifact must come from these configs, snapshot and forecasts."""
    for e in ("A", "B"):
        _check(man["config_hash"][e] == aset.config_hash(e), artifact_id)
        _check(man["snapshot_id"][e] == aset.snapshot_id, artifact_id)
    for key, rec in man["predictions"].items():
        e, model = key.split("/", 1)
        stored = aset.predictions[e].get(model)
        if stored is None or stored.manifest["content_sha256"] != rec["content_sha256"]:
            raise ArtifactError(
                f"artifact {artifact_id} was built from different {key} forecasts", artifact_id
            )
