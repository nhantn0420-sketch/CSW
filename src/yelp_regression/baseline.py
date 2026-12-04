"""Classical baselines: E01 mean predictor and E02 TF-IDF + Ridge regression.

Both are fit on the training split only (TF-IDF vocabulary included). Optional alpha
tuning uses the validation split only.

Adapted from the TF-IDF baseline idea in YuhanWang03/Yelp-Project
(s1_baseline_scripts/baseline_tfidf.ipynb, MIT License) - the classifier was replaced by
Ridge regression and the vectorizer settings follow this project's specification.

CLI::

    python -m yelp_regression.baseline --config configs/main.yaml --model ridge [--tune-alpha]
"""

from __future__ import annotations

import argparse
import time
import traceback
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .config import baseline_run_spec, experiment_id_for, load_config, make_run_id
from .data import load_manifest, load_split
from .evaluate import evaluate_run
from .metrics import regression_metrics
from .runs import init_run, update_status
from .utils import dir_size_bytes, get_logger, now_iso, setup_logging, write_json

log = get_logger("baseline")


def build_baseline(model: str, cfg: dict[str, Any], alpha: float | None = None):
    if model == "mean":
        return DummyRegressor(strategy="mean")
    if model == "ridge":
        t = cfg["baseline"]["tfidf"]
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=tuple(t["ngram_range"]), max_features=t["max_features"],
                                      min_df=t["min_df"], sublinear_tf=t["sublinear_tf"])),
            ("ridge", Ridge(alpha=cfg["baseline"]["ridge_alpha"] if alpha is None else alpha,
                            solver=cfg["baseline"]["ridge_solver"])),
        ])
    raise ValueError(f"Unknown baseline {model!r}; expected 'mean' or 'ridge'")


def _texts(df: pd.DataFrame) -> list[str]:
    return df["text"].astype(str).tolist()


def train_baseline(cfg: dict[str, Any], model: str, tune_alpha: bool | None = None,
                   seed: int | None = None, resume: bool = False) -> str:
    seed = cfg["seed"] if seed is None else seed
    manifest = load_manifest(cfg)
    spec = baseline_run_spec(cfg, model, seed, manifest["manifest_fingerprint"], tune_alpha)
    run_id = make_run_id(spec)
    rp, action = init_run(cfg, run_id, spec, manifest, resume=resume,
                          experiment_id=experiment_id_for(model, None))
    if action == "skip":
        log.info("%s already complete - skipping", run_id)
        return run_id
    update_status(rp, train_status="RUNNING", started_at=now_iso())
    try:
        train_df, val_df = load_split(cfg, "train"), load_split(cfg, "val")
        x_tr, y_tr = _texts(train_df), train_df["rating"].to_numpy(np.float64)
        x_va, y_va = _texts(val_df), val_df["rating"].to_numpy(np.float64)
        chosen_alpha = None
        if model == "ridge" and spec["baseline"]["tune_alpha"]:
            history = []
            for alpha in spec["baseline"]["alpha_grid"]:
                est = build_baseline("ridge", cfg, alpha=alpha).fit(x_tr, y_tr)
                m = regression_metrics(y_va, est.predict(x_va))
                history.append({"alpha": alpha, "val_mae": m["mae"], "val_rmse": m["rmse"], "val_r2": m["r2"]})
                log.info("alpha=%s val MAE=%.4f", alpha, m["mae"])
            pd.DataFrame(history).to_csv(rp.results / "alpha_history.csv", index=False)
            chosen_alpha = float(min(history, key=lambda r: r["val_mae"])["alpha"])
            log.info("Selected alpha=%s by validation MAE", chosen_alpha)
        elif model == "ridge":
            chosen_alpha = float(cfg["baseline"]["ridge_alpha"])
        t0 = time.perf_counter()
        est = build_baseline(model, cfg, alpha=chosen_alpha).fit(x_tr, y_tr)
        fit_seconds = time.perf_counter() - t0
        joblib.dump(est, rp.baseline_model)
        in_memory_val = est.predict(x_va)
        reloaded = joblib.load(rp.baseline_model)
        if not np.allclose(reloaded.predict(x_va), in_memory_val):
            raise RuntimeError("Reloaded baseline predictions differ from the in-memory model")
        eff: dict[str, Any] = {"kind": "baseline", "model": model, "device": "cpu",
                               "train_seconds": round(fit_seconds, 3),
                               "model_size_bytes": dir_size_bytes(rp.baseline_model)}
        if model == "ridge":
            ridge = est.named_steps["ridge"]
            eff.update({"alpha": chosen_alpha, "n_features": int(len(est.named_steps["tfidf"].vocabulary_)),
                        "total_params": int(np.size(ridge.coef_) + 1), "trainable_params": int(np.size(ridge.coef_) + 1)})
        else:
            eff.update({"mean_value": float(est.constant_.ravel()[0]), "total_params": 1, "trainable_params": 1})
        write_json(rp.results / "efficiency.json", {"training": eff})
        update_status(rp, train_status="COMPLETE", finished_at=now_iso(), precision="fp64", alpha=chosen_alpha)
    except Exception as exc:
        update_status(rp, train_status="FAILED", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc(limit=5))
        raise
    evaluate_run(cfg, run_id, "val", device="cpu")
    log.info("Baseline %s complete -> %s", model, rp.results)
    return run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a classical regression baseline (fit on train only).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, choices=["mean", "ridge"])
    parser.add_argument("--tune-alpha", action="store_true", help="Grid-search Ridge alpha on validation MAE")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    run_id = train_baseline(cfg, args.model, tune_alpha=True if args.tune_alpha else None, seed=args.seed)
    print(f"Run id: {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
