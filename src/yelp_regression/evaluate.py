"""Evaluate a saved run on the validation or (locked) test split.

Loads the persisted artifact (never calls ``trainer.train``), writes
``{split}_predictions.csv`` and ``{split}_metrics.json`` and cross-checks the metrics by
recomputing them from the CSV.

CLI::

    python -m yelp_regression.evaluate --config configs/main.yaml --run-id <run_id> --split val
    python -m yelp_regression.evaluate --config configs/main.yaml --run-id <run_id> --split test
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import pandas as pd

from .config import load_config
from .data import load_manifest, load_split
from .inference import load_predictor
from .metrics import full_report, regression_metrics
from .runs import (ProtocolError, locked_run_ids, read_status, run_paths, update_status,
                   write_predictions)
from .utils import get_logger, now_iso, setup_logging, write_json

log = get_logger("evaluate")


def verify_predictions(pred_df: pd.DataFrame, split_df: pd.DataFrame) -> None:
    if len(pred_df) != len(split_df):
        raise ValueError(f"Prediction count {len(pred_df)} != split size {len(split_df)}")
    if pred_df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in predictions")
    if set(pred_df["sample_id"].astype(str)) != set(split_df["sample_id"].astype(str)):
        raise ValueError("Prediction sample_ids do not match the split manifest")


def recompute_check(csv_path, report: dict[str, Any], tol: float = 1e-5) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    again = regression_metrics(df["y_true"], df["y_pred_raw"])
    diffs = {k: abs(again[k] - report["raw"][k]) for k in ("mae", "mse", "rmse")}
    if report["raw"]["r2"] is not None:
        diffs["r2"] = abs(again["r2"] - report["raw"]["r2"])
    ok = all(v <= tol for v in diffs.values())
    if not ok:
        raise ValueError(f"Metrics recomputed from {csv_path.name} disagree with in-memory metrics: {diffs}")
    return {"ok": ok, "max_abs_diff": max(diffs.values()), "tolerance": tol}


def evaluate_run(cfg: dict[str, Any], run_id: str, split: str, force: bool = False,
                 device: str = "auto") -> dict[str, Any]:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test' (train-split metrics are not reported)")
    rp = run_paths(cfg, run_id)
    status = read_status(rp)
    if status is None:
        raise FileNotFoundError(f"Unknown run {run_id}: {rp.results / 'status.json'} not found")
    if status.get("train_status") != "COMPLETE":
        raise ProtocolError(f"Run {run_id} has train_status={status.get('train_status')}; cannot evaluate")
    manifest = load_manifest(cfg)
    if status.get("manifest_fingerprint") != manifest["manifest_fingerprint"]:
        raise ProtocolError(f"Run {run_id} was trained on a different manifest than the current data")
    out_metrics = rp.results / f"{split}_metrics.json"
    if split == "test":
        if run_id not in locked_run_ids(cfg):
            raise ProtocolError(
                f"Run {run_id} is not part of a protocol lock. Lock the protocol first: "
                "python -m yelp_regression.run_experiments --config <cfg> --suite <suite> --stage lock")
        if out_metrics.is_file() and not force:
            raise ProtocolError(f"Test metrics for {run_id} already exist; the test set is evaluated once. "
                                "(--force re-evaluates the same frozen model, it does not allow re-tuning.)")
        update_status(rp, test_status="RUNNING")
    try:
        df = load_split(cfg, split)
        precision = status.get("precision", "auto")
        try:
            predictor = load_predictor(rp.artifacts, device=device, precision=precision)
        except ValueError:  # e.g. bf16 recorded on another GPU type
            predictor = load_predictor(rp.artifacts, device=device, precision="auto")
        t0 = time.perf_counter()
        preds = predictor.predict(df["text"].tolist(), batch_size=cfg["evaluation"]["predict_batch_size"])
        elapsed = time.perf_counter() - t0
        ev = cfg["evaluation"]
        pred_path = rp.results / f"{split}_predictions.csv"
        pred_df = write_predictions(pred_path, df["sample_id"], df["rating"], preds, ev["clip_min"], ev["clip_max"])
        verify_predictions(pred_df, df)
        report = full_report(df["rating"].to_numpy(), preds, ev["clip_min"], ev["clip_max"])
        report["recompute_check"] = recompute_check(pred_path, report)
        report.update({
            "run_id": run_id,
            "split": split,
            "evaluated_at": now_iso(),
            "split_fingerprint": manifest["split_fingerprints"][split],
            "manifest_fingerprint": manifest["manifest_fingerprint"],
            "prediction_policy": "raw model output, no rounding; 'clipped' section uses clip(pred, 1, 5)",
            "device": str(predictor.device),
            "precision": predictor.precision,
            "prediction_seconds": round(elapsed, 3),
        })
        write_json(out_metrics, report)
    except Exception as exc:
        if split == "test":
            update_status(rp, test_status="FAILED", test_error=f"{type(exc).__name__}: {exc}")
        raise
    if split == "test":
        update_status(rp, test_status="COMPLETE", tested_at=now_iso())
    log.info("%s | %s MAE=%.4f RMSE=%.4f R2=%s (n=%d)", run_id, split, report["raw"]["mae"],
             report["raw"]["rmse"], None if report["raw"]["r2"] is None else round(report["raw"]["r2"], 4),
             report["n_samples"])
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained run on val or the locked test split.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--force", action="store_true", help="Overwrite existing metrics for this split")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    report = evaluate_run(cfg, args.run_id, args.split, force=args.force, device=args.device)
    rp = run_paths(cfg, args.run_id)
    print(f"Wrote {rp.results / (args.split + '_metrics.json')} (MAE={report['raw']['mae']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
