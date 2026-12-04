"""Regression metrics on the original 1-5 star scale.

All metrics are computed on *raw* (unrounded, unclipped) predictions unless a
``clipped`` section is explicitly requested. Raw and clipped values are reported in
separate sub-dictionaries and must never be mixed in one table.
"""

from __future__ import annotations

from typing import Any

import numpy as np

METRIC_VERSION = "1.0"


def validate_arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-D float64 arrays or raise ``ValueError`` on bad input (shape mismatch, empty, NaN/Inf)."""
    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if t.ndim == 2 and t.shape[1] == 1:
        t = t[:, 0]
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    if t.ndim == 0:
        t = t.reshape(1)
    if p.ndim == 0:
        p = p.reshape(1)
    if t.ndim != 1 or p.ndim != 1:
        raise ValueError(f"Expected 1-D arrays, got shapes {t.shape} and {p.shape}")
    if t.shape != p.shape:
        raise ValueError(f"Shape mismatch: y_true {t.shape} vs y_pred {p.shape}")
    if t.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays")
    if not np.all(np.isfinite(t)):
        raise ValueError("y_true contains NaN or Inf")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"y_pred contains {int((~np.isfinite(p)).sum())} NaN/Inf values")
    return t, p


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """MAE, MSE, RMSE and R^2 (``None`` when the target has zero variance)."""
    t, p = validate_arrays(y_true, y_pred)
    err = p - t
    mse = float(np.mean(err**2))
    sst = float(np.sum((t - t.mean()) ** 2))
    out: dict[str, Any] = {
        "n": int(t.size),
        "mae": float(np.mean(np.abs(err))),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }
    if sst > 0:
        out["r2"] = float(1.0 - np.sum(err**2) / sst)
        out["r2_note"] = None
    else:
        out["r2"] = None
        out["r2_note"] = "undefined: y_true has zero variance"
    return out


def _spearman(t: np.ndarray, p: np.ndarray) -> float | None:
    if t.size < 2 or np.all(t == t[0]) or np.all(p == p[0]):
        return None
    from scipy.stats import spearmanr

    value = spearmanr(t, p).statistic
    return None if not np.isfinite(value) else float(value)


def by_rating(t: np.ndarray, p: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for rating in np.unique(t):
        mask = t == rating
        err = p[mask] - t[mask]
        rows.append({
            "rating": float(rating),
            "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mean_signed_residual": float(np.mean(err)),
        })
    return rows


def full_report(y_true: Any, y_pred: Any, clip_min: float = 1.0, clip_max: float = 5.0) -> dict[str, Any]:
    """Complete metric bundle written to ``{split}_metrics.json``."""
    t, p = validate_arrays(y_true, y_pred)
    clipped = np.clip(p, clip_min, clip_max)
    abs_err = np.abs(p - t)
    return {
        "metric_version": METRIC_VERSION,
        "n_samples": int(t.size),
        "clip_range": [clip_min, clip_max],
        "raw": regression_metrics(t, p),
        "clipped": regression_metrics(t, clipped),
        "out_of_range_rate": float(np.mean((p < clip_min) | (p > clip_max))),
        "below_min_rate": float(np.mean(p < clip_min)),
        "above_max_rate": float(np.mean(p > clip_max)),
        "mean_signed_residual": float(np.mean(p - t)),
        "spearman": _spearman(t, p),
        "within_0_5": float(np.mean(abs_err <= 0.5)),
        "within_1_0": float(np.mean(abs_err <= 1.0)),
        "by_rating": by_rating(t, p),
        "prediction_stats": {
            "min": float(p.min()), "max": float(p.max()), "mean": float(p.mean()), "std": float(p.std()),
        },
    }


def trainer_compute_metrics(eval_pred: Any) -> dict[str, float]:
    """``compute_metrics`` callback for the HF Trainer (validation only, raw predictions)."""
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids
    if isinstance(predictions, (tuple, list)):
        predictions = predictions[0]
    preds = np.asarray(predictions, dtype=np.float64).reshape(-1)
    m = regression_metrics(np.asarray(labels).reshape(-1), preds)
    return {"mae": m["mae"], "mse": m["mse"], "rmse": m["rmse"],
            "r2": m["r2"] if m["r2"] is not None else float("nan")}
