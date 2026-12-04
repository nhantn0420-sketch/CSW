"""Configuration loading, path resolution and run-id derivation.

Path resolution (all relative paths are resolved against the project root):

* ``YELP_PROJECT_ROOT``  - project root (default: current working directory)
* ``YELP_DATA_DIR``      - base for processed data (default: ``<root>/data/processed``)
* ``YELP_ARTIFACTS_DIR`` - base for checkpoints / baseline models (default: ``<root>/artifacts``)
* ``YELP_RESULTS_DIR``   - base for metrics, predictions, plots (default: ``<root>/results``)
* ``YELP_RAW_REVIEW_PATH`` - path to ``yelp_academic_dataset_review.json`` (overrides config)
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .utils import stable_hash

MODEL_ALIASES: dict[str, str] = {
    "bert": "google-bert/bert-base-uncased",
    "roberta": "FacebookAI/roberta-base",
    "distilbert": "distilbert/distilbert-base-uncased",
}

SUPPORTED_LOSSES = ("mse", "smooth_l1")

DEFAULTS: dict[str, Any] = {
    "profile": "custom",
    "seed": 42,
    "data": {
        "source": "kaggle",
        "raw_path": "data/raw/yelp_academic_dataset_review.json",
        "train_size": 40000,
        "val_size": 5000,
        "test_size": 5000,
        "split_seed": 42,
        "subset_of": None,
        "max_rows": None,
        "synthetic_pool_size": 300,
    },
    "models": dict(MODEL_ALIASES),
    "training": {
        "device": "auto",
        "max_length": 128,
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "gradient_accumulation_steps": 2,
        "epochs": 3,
        "max_steps": None,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "scheduler": "linear",
        "max_grad_norm": 1.0,
        "optimizer": "adamw_torch",
        "precision": "auto",
        "early_stopping_patience": 2,
        "best_metric": "mae",
        "greater_is_better": False,
        "loss": "mse",
        "smooth_l1_beta": 1.0,
        "save_total_limit": 2,
        "dataloader_num_workers": 0,
        "logging_steps": 50,
        "oom_fallback": True,
        "cleanup_checkpoints": True,
        "head": "native",
        "linear_head_dropout": 0.1,
    },
    "baseline": {
        "tfidf": {"ngram_range": [1, 2], "max_features": 50000, "min_df": 2, "sublinear_tf": True},
        "ridge_alpha": 1.0,
        "ridge_solver": "lsqr",
        "tune_alpha": False,
        "alpha_grid": [0.1, 1.0, 10.0],
    },
    "evaluation": {"clip_min": 1.0, "clip_max": 5.0, "predict_batch_size": 64},
    "benchmark": {"n_warmup": 10, "n_latency": 100, "throughput_batch_size": 32, "n_throughput_batches": 10},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config, merge it over DEFAULTS, apply overrides and validate."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")
    cfg = deep_merge(DEFAULTS, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["_config_path"] = path.as_posix()
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    data = cfg["data"]
    if data["source"] not in ("kaggle", "synthetic"):
        raise ValueError(f"data.source must be 'kaggle' or 'synthetic', got {data['source']!r}")
    for key in ("train_size", "val_size", "test_size"):
        if not isinstance(data[key], int) or data[key] <= 0:
            raise ValueError(f"data.{key} must be a positive integer, got {data[key]!r}")
    tr = cfg["training"]
    if tr["loss"] not in SUPPORTED_LOSSES:
        raise ValueError(f"training.loss must be one of {SUPPORTED_LOSSES}, got {tr['loss']!r}")
    if tr["precision"] not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"training.precision must be auto|bf16|fp16|fp32, got {tr['precision']!r}")
    if tr["device"] not in ("auto", "cuda", "cpu"):
        raise ValueError(f"training.device must be auto|cuda|cpu, got {tr['device']!r}")
    if tr["head"] not in ("native", "linear"):
        raise ValueError(f"training.head must be native|linear, got {tr['head']!r}")
    if tr["smooth_l1_beta"] <= 0:
        raise ValueError("training.smooth_l1_beta must be > 0")
    if tr["best_metric"] != "mae" or tr["greater_is_better"]:
        raise ValueError("This project selects checkpoints by validation MAE (lower is better).")


@dataclass(frozen=True)
class Paths:
    project_root: Path
    processed_dir: Path
    artifacts_dir: Path
    results_dir: Path
    raw_path: Path

    def processed_for(self, profile: str) -> Path:
        return self.processed_dir.parent / profile


def project_root() -> Path:
    return Path(os.environ.get("YELP_PROJECT_ROOT", Path.cwd())).resolve()


def _resolve(base: Path, value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base / p)


def resolve_paths(cfg: dict[str, Any], raw_path: str | Path | None = None) -> Paths:
    root = project_root()
    profile = cfg["profile"]
    data_base = _resolve(root, os.environ.get("YELP_DATA_DIR", "data/processed"))
    artifacts_base = _resolve(root, os.environ.get("YELP_ARTIFACTS_DIR", "artifacts"))
    results_base = _resolve(root, os.environ.get("YELP_RESULTS_DIR", "results"))
    raw = raw_path or os.environ.get("YELP_RAW_REVIEW_PATH") or cfg["data"]["raw_path"]
    return Paths(
        project_root=root,
        processed_dir=data_base / profile,
        artifacts_dir=artifacts_base / profile,
        results_dir=results_base / profile,
        raw_path=_resolve(root, raw),
    )


def resolve_model_id(cfg: dict[str, Any], model: str) -> str:
    """Map an alias (bert/roberta/distilbert) to a HF id; anything else is used as-is (id or local path)."""
    return cfg.get("models", {}).get(model, MODEL_ALIASES.get(model, model))


EXPERIMENTS: dict[str, dict[str, Any]] = {
    "E01": {"kind": "baseline", "model": "mean", "loss": None, "suite": "core", "head": None},
    "E02": {"kind": "baseline", "model": "ridge", "loss": None, "suite": "core", "head": None},
    "E03": {"kind": "transformer", "model": "bert", "loss": "mse", "suite": "core", "head": "native"},
    "E04": {"kind": "transformer", "model": "roberta", "loss": "mse", "suite": "core", "head": "native"},
    "E05": {"kind": "transformer", "model": "distilbert", "loss": "mse", "suite": "core", "head": "native"},
    "E06": {"kind": "transformer", "model": "bert", "loss": "smooth_l1", "suite": "extension", "head": "native"},
    "E07": {"kind": "transformer", "model": "roberta", "loss": "smooth_l1", "suite": "extension", "head": "native"},
    "E08": {"kind": "transformer", "model": "distilbert", "loss": "smooth_l1", "suite": "extension", "head": "native"},
    # Follow-up added after the core/extension test results were seen: identical linear head for all
    # encoders (first token -> dropout -> Linear(hidden, 1)), MSE, same data and hyper-parameters.
    "E09": {"kind": "transformer", "model": "bert", "loss": "mse", "suite": "linear_head", "head": "linear"},
    "E10": {"kind": "transformer", "model": "roberta", "loss": "mse", "suite": "linear_head", "head": "linear"},
    "E11": {"kind": "transformer", "model": "distilbert", "loss": "mse", "suite": "linear_head", "head": "linear"},
}
SUITES = ("core", "extension", "linear_head")
FOLLOWUP_SUITES = {"linear_head": "Uniform linear regression head (first token -> dropout -> Linear(hidden, 1)) "
                                  "for all encoders; designed and run after the core/extension test results "
                                  "were seen - exploratory follow-up, reported separately."}


def experiment_id_for(model: str, loss: str | None, head: str | None = None) -> str:
    for exp_id, spec in EXPERIMENTS.items():
        if spec["model"] == model and spec["loss"] == loss and (spec["head"] or "native") == (head or "native"):
            return exp_id
    return "EXX"


def suite_experiments(suite: str) -> list[str]:
    if suite == "all":  # the pre-registered suites only; follow-ups are run explicitly
        return [k for k, v in EXPERIMENTS.items() if v["suite"] not in FOLLOWUP_SUITES]
    ids = [k for k, v in EXPERIMENTS.items() if v["suite"] == suite]
    if not ids:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {SUITES} or all")
    return ids


def transformer_run_spec(cfg: dict[str, Any], model: str, loss: str, seed: int, manifest_fingerprint: str,
                         max_steps: int | None = None) -> dict[str, Any]:
    """Everything that determines a Transformer run's outcome. Its hash is part of the run id."""
    training = dict(cfg["training"])
    training["loss"] = loss
    if max_steps is not None:
        training["max_steps"] = max_steps
    # Runtime-only knobs that do not change the experiment definition.
    for key in ("device", "dataloader_num_workers", "logging_steps", "cleanup_checkpoints", "oom_fallback",
                "save_total_limit"):
        training.pop(key, None)
    if loss != "smooth_l1":
        training.pop("smooth_l1_beta", None)
    # Head keys only enter the spec for the non-default head, so native run ids stay unchanged.
    if training.get("head", "native") == "native":
        training.pop("head", None)
        training.pop("linear_head_dropout", None)
    return {
        "kind": "transformer",
        "model_alias": model,
        "model_id": resolve_model_id(cfg, model),
        "loss": loss,
        "seed": seed,
        "training": training,
        "manifest_fingerprint": manifest_fingerprint,
    }


def baseline_run_spec(cfg: dict[str, Any], model: str, seed: int, manifest_fingerprint: str,
                      tune_alpha: bool | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {"kind": "baseline", "model_alias": model, "seed": seed,
                            "manifest_fingerprint": manifest_fingerprint}
    if model == "ridge":
        b = dict(cfg["baseline"])
        b["tune_alpha"] = b["tune_alpha"] if tune_alpha is None else tune_alpha
        if not b["tune_alpha"]:
            b.pop("alpha_grid", None)
        spec["baseline"] = b
    return spec


def spec_head(spec: dict[str, Any]) -> str | None:
    if spec.get("kind") != "transformer":
        return None
    return spec.get("training", {}).get("head", "native")


def make_run_id(spec: dict[str, Any]) -> str:
    head = spec_head(spec)
    exp = experiment_id_for(spec["model_alias"], spec.get("loss"), head)
    loss = spec.get("loss") or "na"
    model = spec["model_alias"] + ("-linhead" if head == "linear" else "")
    return f"{exp}_{model}_{loss}_s{spec['seed']}_{stable_hash(spec, 8)}"
