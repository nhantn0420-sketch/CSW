"""Run directory bookkeeping: status files, conflict detection and protocol locks.

Layout::

    artifacts/<profile>/<run_id>/best_model/       (Transformer)  | baseline.joblib (baseline)
    results/<profile>/<run_id>/{resolved_config.yaml, environment.json, data_manifest_ref.json,
                                train_history.csv, val_metrics.json, test_metrics.json,
                                test_predictions.csv, efficiency.json, status.json}

Status values: PENDING, RUNNING, COMPLETE, FAILED, NOT_RUN (tracked separately for train and test).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import resolve_paths, spec_head
from .utils import environment_info, now_iso, read_json, stable_hash, write_json

STATUSES = ("PENDING", "RUNNING", "COMPLETE", "FAILED", "NOT_RUN")
STATUS_FILE = "status.json"


class RunConflictError(RuntimeError):
    pass


class ProtocolError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    results: Path
    artifacts: Path

    @property
    def best_model(self) -> Path:
        return self.artifacts / "best_model"

    @property
    def checkpoints(self) -> Path:
        return self.artifacts / "checkpoints"

    @property
    def baseline_model(self) -> Path:
        return self.artifacts / "baseline.joblib"


def run_paths(cfg: dict[str, Any], run_id: str) -> RunPaths:
    p = resolve_paths(cfg)
    return RunPaths(run_id=run_id, results=p.results_dir / run_id, artifacts=p.artifacts_dir / run_id)


def read_status(rp: RunPaths) -> dict[str, Any] | None:
    path = rp.results / STATUS_FILE
    return read_json(path) if path.is_file() else None


def update_status(rp: RunPaths, **fields: Any) -> dict[str, Any]:
    status = read_status(rp) or {}
    for key in ("train_status", "test_status"):
        if key in fields and fields[key] not in STATUSES:
            raise ValueError(f"Invalid {key}: {fields[key]}")
    status.update(fields)
    status["updated_at"] = now_iso()
    write_json(rp.results / STATUS_FILE, status)
    return status


def init_run(cfg: dict[str, Any], run_id: str, spec: dict[str, Any], manifest: dict[str, Any],
             resume: bool = False, experiment_id: str | None = None) -> tuple[RunPaths, str]:
    """Prepare run dirs. Returns ``(paths, action)`` with action in {"start", "resume", "skip"}."""
    rp = run_paths(cfg, run_id)
    spec_hash = stable_hash(spec, 16)
    status = read_status(rp)
    if status is not None:
        if status.get("spec_hash") != spec_hash:
            raise RunConflictError(
                f"Run {run_id} exists with a different configuration (spec hash {status.get('spec_hash')} != "
                f"{spec_hash}). Refusing to overwrite; delete {rp.results} and {rp.artifacts} manually if intended.")
        if status.get("manifest_fingerprint") != manifest["manifest_fingerprint"]:
            raise RunConflictError(f"Run {run_id} was trained on a different data manifest.")
        if status.get("train_status") == "COMPLETE":
            return rp, "skip"
        if not resume:
            raise RunConflictError(
                f"Run {run_id} has train_status={status.get('train_status')}. Re-run with --resume to continue "
                "from the last checkpoint (or delete the run directories to start over).")
        action = "resume"
    else:
        action = "start"
    rp.results.mkdir(parents=True, exist_ok=True)
    rp.artifacts.mkdir(parents=True, exist_ok=True)
    resolved = {k: v for k, v in cfg.items() if not k.startswith("_")}
    resolved["run"] = {"run_id": run_id, "experiment_id": experiment_id, "spec": spec, "spec_hash": spec_hash}
    with open(rp.results / "resolved_config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(resolved, fh, sort_keys=False, allow_unicode=True)
    write_json(rp.results / "environment.json", environment_info())
    write_json(rp.results / "data_manifest_ref.json", {
        "profile": manifest["profile"],
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "split_fingerprints": manifest["split_fingerprints"],
        "counts": manifest["counts"],
        "source": manifest["source"],
    })
    if status is None:
        update_status(rp, run_id=run_id, experiment_id=experiment_id, kind=spec["kind"],
                      model_alias=spec["model_alias"], loss=spec.get("loss"), seed=spec["seed"],
                      head=spec_head(spec),
                      spec_hash=spec_hash, manifest_fingerprint=manifest["manifest_fingerprint"],
                      created_at=now_iso(), train_status="PENDING", test_status="NOT_RUN", attempts=0)
    return rp, action


def write_predictions(path: Path, sample_ids: Any, y_true: Any, y_pred: Any,
                      clip_min: float = 1.0, clip_max: float = 5.0) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    df = pd.DataFrame({
        "sample_id": list(sample_ids),
        "y_true": y_true,
        "y_pred_raw": y_pred,
        "y_pred_clipped": np.clip(y_pred, clip_min, clip_max),
        "residual": y_pred - y_true,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    return df


def list_runs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base = resolve_paths(cfg).results_dir
    out = []
    if base.is_dir():
        for d in sorted(base.iterdir()):
            if (d / STATUS_FILE).is_file():
                out.append(read_json(d / STATUS_FILE))
    return out


def lock_path(cfg: dict[str, Any], suite: str) -> Path:
    return resolve_paths(cfg).results_dir / f"PROTOCOL_LOCK_{suite}.json"


def read_locks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base = resolve_paths(cfg).results_dir
    return [read_json(p) for p in sorted(base.glob("PROTOCOL_LOCK_*.json"))] if base.is_dir() else []


def locked_run_ids(cfg: dict[str, Any]) -> set[str]:
    return {r["run_id"] for lock in read_locks(cfg) for r in lock["runs"]}
