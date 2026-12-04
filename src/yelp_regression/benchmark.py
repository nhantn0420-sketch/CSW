"""Inference efficiency benchmark for a saved run.

Measures, on the current device and the run's training precision:

* batch-1 latency, *model-only* (pre-tokenised input, forward pass only) and
  *end-to-end* (tokenisation + forward + host copy); median and p95 over N texts;
* end-to-end throughput at a fixed batch size (samples / second).

Uses ``model.eval()``, ``torch.inference_mode()``, warm-up iterations and
``torch.cuda.synchronize()`` around every timed region. Texts come from the
validation split (latency does not depend on labels). Results from different devices
must not be compared as like-for-like.

CLI::

    python -m yelp_regression.benchmark --config configs/main.yaml --run-id <run_id>
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import torch

from .config import load_config
from .data import load_split
from .inference import TransformerPredictor, load_predictor
from .runs import read_status, run_paths
from .utils import get_logger, now_iso, read_json, setup_logging, write_json

log = get_logger("benchmark")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _summary(seconds: list[float]) -> dict[str, float]:
    ms = np.asarray(seconds) * 1000.0
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()), "n": int(ms.size)}


def benchmark_predictor(predictor, texts: list[str], n_warmup: int, n_latency: int, batch_size: int,
                        n_batches: int) -> dict[str, Any]:
    device = predictor.device
    lat_texts = texts[:n_latency]
    for t in texts[:n_warmup]:
        predictor.predict([t], batch_size=1)
    _sync(device)
    e2e = []
    for t in lat_texts:
        _sync(device)
        t0 = time.perf_counter()
        predictor.predict([t], batch_size=1)
        _sync(device)
        e2e.append(time.perf_counter() - t0)
    result: dict[str, Any] = {"latency_batch1_end_to_end": _summary(e2e)}
    if isinstance(predictor, TransformerPredictor):
        model_only = []
        for t in lat_texts:
            enc = predictor._encode([t])
            _sync(device)
            t0 = time.perf_counter()
            predictor.forward_encoded(enc)
            _sync(device)
            model_only.append(time.perf_counter() - t0)
        result["latency_batch1_model_only"] = _summary(model_only)
    else:
        result["latency_batch1_model_only"] = None
    n_tp = min(len(texts), batch_size * n_batches)
    tp_texts = texts[:n_tp]
    predictor.predict(tp_texts[:batch_size], batch_size=batch_size)  # warm-up
    _sync(device)
    t0 = time.perf_counter()
    predictor.predict(tp_texts, batch_size=batch_size)
    _sync(device)
    elapsed = time.perf_counter() - t0
    result["throughput_end_to_end"] = {"batch_size": batch_size, "n_samples": n_tp,
                                       "samples_per_second": float(n_tp / elapsed) if elapsed > 0 else None}
    return result


def benchmark_run(cfg: dict[str, Any], run_id: str, device: str = "auto") -> dict[str, Any]:
    rp = run_paths(cfg, run_id)
    status = read_status(rp)
    if status is None or status.get("train_status") != "COMPLETE":
        raise RuntimeError(f"Run {run_id} is not trained (status={None if status is None else status.get('train_status')})")
    b = cfg["benchmark"]
    precision = status.get("precision", "auto")
    if precision == "fp64":
        precision = "auto"
    try:
        predictor = load_predictor(rp.artifacts, device=device, precision=precision)
    except ValueError:
        predictor = load_predictor(rp.artifacts, device=device, precision="auto")
    val = load_split(cfg, "val").sort_values("sample_id").reset_index(drop=True)
    rng = np.random.default_rng(cfg["seed"])
    texts = val["text"].to_numpy()[rng.permutation(len(val))].tolist()
    res = benchmark_predictor(predictor, texts, b["n_warmup"], b["n_latency"], b["throughput_batch_size"],
                              b["n_throughput_batches"])
    dev = predictor.device
    res.update({
        "measured_at": now_iso(),
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "precision": predictor.precision,
        "max_length": getattr(predictor, "max_length", None),
        "text_source": "validation split (random order, seed=cfg.seed)",
        "notes": "end_to_end includes tokenisation/vectorisation and host transfer; model_only is the forward pass",
    })
    eff_path = rp.results / "efficiency.json"
    eff = read_json(eff_path) if eff_path.is_file() else {}
    eff["inference"] = res
    write_json(eff_path, eff)
    lat = res["latency_batch1_end_to_end"]["median_ms"]
    log.info("%s | %s | batch1 e2e median %.2f ms | throughput %.1f samples/s", run_id, res["device_name"], lat,
             res["throughput_end_to_end"]["samples_per_second"] or float("nan"))
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark inference latency/throughput of a trained run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)
    setup_logging()
    benchmark_run(load_config(args.config), args.run_id, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
