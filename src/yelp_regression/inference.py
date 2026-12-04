"""Inference from saved artifacts (Transformer ``best_model/`` or ``baseline.joblib``).

Only load checkpoints / joblib files you produced yourself: joblib uses pickle.

CLI::

    python -m yelp_regression.inference --model-dir artifacts/main/<run_id>/best_model --text "Great food!"
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .modeling import REGRESSION_META_FILE, regression_output, resolve_device, resolve_precision
from .utils import read_json, setup_logging

CLIP_MIN, CLIP_MAX = 1.0, 5.0


def _autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision in ("bf16", "fp16"):
        return torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16)
    return contextlib.nullcontext()


class TransformerPredictor:
    kind = "transformer"

    def __init__(self, model_dir: str | Path, device: str = "auto", precision: str = "auto",
                 max_length: int | None = None):
        from transformers import AutoTokenizer

        from .modeling import load_saved_model

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"No saved Transformer checkpoint at {model_dir} (config.json missing). "
                                    "Train the run first or check --run-id / --profile.")
        meta_path = model_dir / REGRESSION_META_FILE
        self.meta: dict[str, Any] = read_json(meta_path) if meta_path.is_file() else {}
        self.max_length = int(max_length or self.meta.get("max_length", 128))
        self.device = resolve_device(device)
        self.precision = resolve_precision(precision, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = load_saved_model(model_dir)  # native or linear head; raises if not scalar regression
        self.head = getattr(self.model, "regression_head", "native")
        self.model.to(self.device).eval()
        self.model_dir = model_dir

    def _encode(self, texts: Sequence[str]):
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_length, padding=True,
                             return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    @torch.inference_mode()
    def forward_encoded(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        with _autocast(self.device, self.precision):
            logits = self.model(**enc).logits
        return regression_output(logits).float()

    @torch.inference_mode()
    def predict(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros(0, dtype=np.float32)
        lengths = [len(t) for t in texts]
        order = np.argsort(lengths, kind="stable")  # length bucketing -> less padding
        out = np.empty(len(texts), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            preds = self.forward_encoded(self._encode([texts[i] for i in idx]))
            out[idx] = preds.cpu().numpy()
        return out


class BaselinePredictor:
    kind = "baseline"

    def __init__(self, joblib_path: str | Path):
        import joblib

        joblib_path = Path(joblib_path)
        if not joblib_path.is_file():
            raise FileNotFoundError(f"No baseline model at {joblib_path}. Run yelp_regression.baseline first.")
        self.model = joblib.load(joblib_path)
        self.device = torch.device("cpu")
        self.precision = "fp64"
        self.model_dir = joblib_path.parent

    def predict(self, texts: Sequence[str], batch_size: int = 0) -> np.ndarray:
        return np.asarray(self.model.predict(list(texts)), dtype=np.float32)


def load_predictor(artifact_run_dir: str | Path, device: str = "auto", precision: str = "auto"):
    """Load whichever artifact exists in ``artifacts/<profile>/<run_id>/``."""
    run_dir = Path(artifact_run_dir)
    if (run_dir / "best_model" / "config.json").is_file():
        return TransformerPredictor(run_dir / "best_model", device=device, precision=precision)
    if (run_dir / "baseline.joblib").is_file():
        return BaselinePredictor(run_dir / "baseline.joblib")
    raise FileNotFoundError(f"No best_model/ or baseline.joblib found in {run_dir}")


def predict_one(predictor, text: str) -> dict[str, float]:
    if text is None or not str(text).strip():
        raise ValueError("Input text is empty. Please enter an English review.")
    raw = float(predictor.predict([str(text).strip()])[0])
    return {"raw": raw, "clipped": float(np.clip(raw, CLIP_MIN, CLIP_MAX))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict a 1-5 star score for review text(s).")
    parser.add_argument("--model-dir", required=True,
                        help="artifacts/<profile>/<run_id> (or its best_model/ subfolder)")
    parser.add_argument("--text", action="append", required=True, help="Review text (repeatable)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)
    setup_logging()
    path = Path(args.model_dir)
    predictor = (TransformerPredictor(path, device=args.device) if (path / "config.json").is_file()
                 else load_predictor(path, device=args.device))
    for text in args.text:
        res = predict_one(predictor, text)
        print(f"score={res['clipped']:.2f}  raw={res['raw']:.4f}  | {text[:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
