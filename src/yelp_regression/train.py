"""Fine-tune a Transformer encoder + scalar regression head (train/validation only).

* Checkpoint selection: lowest validation MAE (evaluated every epoch).
* Loss: MSE (default) or Smooth L1, both computed by :class:`RegressionTrainer`.
* Persists ``best_model/`` (weights as safetensors + tokenizer + config + regression_meta.json)
  and verifies it by reloading it from disk and re-scoring the validation split.
* Never touches the test split.

Loop structure inspired by s2_bert_scripts/train.py in YuhanWang03/Yelp-Project (MIT License);
rewritten for regression-only, validation-MAE selection, persistence and resume checks.

CLI::

    python -m yelp_regression.train --config configs/smoke.yaml --model bert --loss mse --max-steps 5
"""

from __future__ import annotations

import argparse
import gc
import inspect
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import experiment_id_for, load_config, make_run_id, resolve_model_id, transformer_run_spec
from .data import load_manifest, load_split
from .evaluate import evaluate_run
from .losses import get_loss_fn
from .metrics import trainer_compute_metrics
from .modeling import (REGRESSION_META_FILE, build_model, count_parameters, load_tokenizer,
                       regression_output, resolve_device, resolve_precision, resolved_revision,
                       tokenize_frame)
from .runs import RunPaths, init_run, read_status, update_status
from .utils import dir_size_bytes, get_logger, now_iso, set_seed, setup_logging, write_json

log = get_logger("train")

RELOAD_MAE_TOLERANCE = 0.01  # |MAE(reloaded) - MAE(trainer best)|; larger means a broken save/reload
# (only bf16/fp16 rounding and padding differences are expected, typically < 1e-3)


def make_regression_trainer_class():
    """Build the Trainer subclass lazily so that importing this module stays cheap."""
    from transformers import Trainer

    class RegressionTrainer(Trainer):
        """HF Trainer computing a per-batch mean regression loss on ``logits.squeeze(-1)``."""

        def __init__(self, *args, loss_name: str = "mse", smooth_l1_beta: float = 1.0, **kwargs):
            super().__init__(*args, **kwargs)
            self.regression_loss_name = loss_name
            self.regression_loss = get_loss_fn(loss_name, smooth_l1_beta)
            # Our loss is a plain batch mean, so the Trainer must divide by the gradient
            # accumulation steps itself (transformers 4.x uses model_accepts_loss_kwargs,
            # 5.x uses loss_is_scaled_for_ga).
            self.model_accepts_loss_kwargs = False
            self.loss_is_scaled_for_ga = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs = dict(inputs)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            preds = regression_output(outputs.logits)
            loss = self.regression_loss(preds, labels.to(device=preds.device, dtype=torch.float32))
            return (loss, outputs) if return_outputs else loss

    return RegressionTrainer


def build_training_args(tr: dict[str, Any], output_dir: Path, precision: str, device: torch.device, seed: int,
                        train_batch_size: int, grad_accum: int):
    from transformers import TrainingArguments

    sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=tr["eval_batch_size"],
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=tr["epochs"],
        learning_rate=tr["learning_rate"],
        weight_decay=tr["weight_decay"],
        lr_scheduler_type=tr["scheduler"],
        max_grad_norm=tr["max_grad_norm"],
        optim=tr["optimizer"],
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        load_best_model_at_end=True,
        metric_for_best_model="mae",
        greater_is_better=False,
        save_total_limit=tr["save_total_limit"],
        logging_strategy="steps",
        logging_steps=tr["logging_steps"],
        logging_first_step=True,
        report_to="none",
        dataloader_num_workers=tr["dataloader_num_workers"],
        seed=seed,
        data_seed=seed,
        label_names=["labels"],
        use_cpu=device.type == "cpu",
    )
    if "warmup_ratio" in sig:  # transformers 4.x
        kwargs["warmup_ratio"] = tr["warmup_ratio"]
    else:  # transformers 5.x: a float < 1 in warmup_steps is a ratio
        kwargs["warmup_steps"] = float(tr["warmup_ratio"])
    if tr.get("max_steps"):
        kwargs.update(max_steps=int(tr["max_steps"]), eval_strategy="steps", save_strategy="steps",
                      eval_steps=int(tr["max_steps"]), save_steps=int(tr["max_steps"]))
    else:
        kwargs.update(eval_strategy="epoch", save_strategy="epoch")
    if "save_safetensors" in sig:
        kwargs["save_safetensors"] = True
    return TrainingArguments(**kwargs)


def history_frame(log_history: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per evaluation: epoch, step, mean logged train loss since the previous eval, val metrics."""
    rows, pending_losses, last_lr = [], [], None
    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            pending_losses.append(float(entry["loss"]))
            last_lr = entry.get("learning_rate", last_lr)
        if "eval_loss" in entry:
            rows.append({
                "epoch": entry.get("epoch"),
                "step": entry.get("step"),
                "train_loss_mean_logged": float(np.mean(pending_losses)) if pending_losses else None,
                "learning_rate": last_lr,
                "val_loss": entry.get("eval_loss"),
                "val_mae": entry.get("eval_mae"),
                "val_rmse": entry.get("eval_rmse"),
                "val_mse": entry.get("eval_mse"),
                "val_r2": entry.get("eval_r2"),
            })
            pending_losses = []
    return pd.DataFrame(rows)


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_best_checkpoint(checkpoint_dir: str, head: str = "native", model_id: str | None = None,
                         dropout: float = 0.1):
    """Load a Trainer checkpoint exactly (never trust the in-memory model after load_best_model_at_end).

    * native head: transformers 5.x re-saves checkpoints that came from the Hub with legacy names (e.g.
      BERT's ``LayerNorm.gamma/beta``), while ``Trainer._load_best_model`` restores weights with a
      non-strict ``load_state_dict`` that silently skips those keys, so the in-memory "best" model can
      mix epochs. ``from_pretrained`` applies the key renaming.
    * linear head: the Trainer saves the wrapper's plain ``state_dict``; it is loaded with ``strict=True``
      into a freshly built model of the same architecture.
    """
    from .modeling import check_regression_head

    if head == "linear":
        from safetensors.torch import load_file

        from .modeling import build_linear_head_model

        model = build_linear_head_model(model_id, dropout=dropout)
        model.load_state_dict(load_file(str(Path(checkpoint_dir) / "model.safetensors")), strict=True)
        return model
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    check_regression_head(model)
    return model


def _fit_once(cfg, model_id, tokenizer, train_ds, val_ds, rp: RunPaths, loss: str, seed: int, device, precision,
              batch: int, grad_accum: int, resume_ckpt: str | None) -> dict[str, Any]:
    from transformers import DataCollatorWithPadding, EarlyStoppingCallback

    tr = cfg["training"]
    set_seed(seed)
    model = build_model(model_id, head=tr["head"], dropout=tr["linear_head_dropout"])
    args = build_training_args(tr, rp.checkpoints, precision, device, seed, batch, grad_accum)
    callbacks = []
    if tr.get("early_stopping_patience"):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(tr["early_stopping_patience"])))
    RegressionTrainer = make_regression_trainer_class()
    trainer = RegressionTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer), processing_class=tokenizer,
        compute_metrics=trainer_compute_metrics, callbacks=callbacks,
        loss_name=loss, smooth_l1_beta=tr["smooth_l1_beta"],
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=resume_ckpt)
    train_seconds = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
    best_dir = rp.best_model
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_ckpt = trainer.state.best_model_checkpoint
    # Do not trust the in-memory model after load_best_model_at_end: see load_best_checkpoint().
    final_model = (load_best_checkpoint(best_ckpt, tr["head"], model_id, tr["linear_head_dropout"])
                   if best_ckpt else trainer.model)
    final_model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    out = {
        "train_seconds": train_seconds,
        "train_metrics": dict(result.metrics),
        "best_metric_val_mae": trainer.state.best_metric,
        "best_checkpoint": Path(trainer.state.best_model_checkpoint).name if trainer.state.best_model_checkpoint else None,
        "global_step": trainer.state.global_step,
        "epochs_completed": trainer.state.epoch,
        "log_history": trainer.state.log_history,
        "peak_gpu_memory_mb": peak_mb,
        "params": count_parameters(final_model),
        "revision": resolved_revision(trainer.model, model_id),
    }
    del trainer, model, final_model
    _free_cuda()
    return out


def train_transformer(cfg: dict[str, Any], model_alias: str, loss: str | None = None, seed: int | None = None,
                      max_steps: int | None = None, resume: bool = False, head: str | None = None) -> str:
    from transformers.trainer_utils import get_last_checkpoint

    seed = cfg["seed"] if seed is None else seed
    loss = loss or cfg["training"]["loss"]
    if max_steps is not None:
        cfg = {**cfg, "training": {**cfg["training"], "max_steps": max_steps}}
    if head is not None:
        cfg = {**cfg, "training": {**cfg["training"], "head": head}}
    tr = cfg["training"]
    manifest = load_manifest(cfg)
    model_id = resolve_model_id(cfg, model_alias)
    spec = transformer_run_spec(cfg, model_alias, loss, seed, manifest["manifest_fingerprint"])
    run_id = make_run_id(spec)
    rp, action = init_run(cfg, run_id, spec, manifest, resume=resume,
                          experiment_id=experiment_id_for(model_alias, loss, tr["head"]))
    if action == "skip":
        log.info("%s already complete - skipping", run_id)
        return run_id
    status = read_status(rp) or {}
    device = resolve_device(tr["device"])
    precision = resolve_precision(tr["precision"], device)
    batch = int(status.get("runtime_train_batch_size") or tr["train_batch_size"])
    grad_accum = int(status.get("runtime_grad_accum") or tr["gradient_accumulation_steps"])
    resume_ckpt = get_last_checkpoint(str(rp.checkpoints)) if action == "resume" and rp.checkpoints.is_dir() else None
    update_status(rp, train_status="RUNNING", started_at=now_iso(), attempts=int(status.get("attempts", 0)) + 1,
                  device=str(device), precision=precision, model_id=model_id, resumed_from=resume_ckpt)
    log.info("Run %s | model=%s | loss=%s | device=%s | precision=%s | resume=%s",
             run_id, model_id, loss, device, precision, resume_ckpt)
    adjustments: list[dict[str, Any]] = list(status.get("runtime_adjustments", []))
    try:
        tokenizer = load_tokenizer(model_id)
        train_df, val_df = load_split(cfg, "train"), load_split(cfg, "val")
        train_ds = tokenize_frame(train_df, tokenizer, tr["max_length"])
        val_ds = tokenize_frame(val_df, tokenizer, tr["max_length"])
        while True:
            update_status(rp, runtime_train_batch_size=batch, runtime_grad_accum=grad_accum)
            try:
                fit = _fit_once(cfg, model_id, tokenizer, train_ds, val_ds, rp, loss, seed, device, precision,
                                batch, grad_accum, resume_ckpt)
                break
            except Exception as exc:  # noqa: BLE001
                if not (_is_oom(exc) and tr.get("oom_fallback") and batch > 1):
                    raise
                _free_cuda()
                new_batch, new_ga = batch // 2, grad_accum * 2
                log.warning("CUDA OOM at batch=%d; retrying with batch=%d, grad_accum=%d (effective batch kept %d)",
                            batch, new_batch, new_ga, batch * grad_accum)
                adjustments.append({"at": now_iso(), "reason": "cuda_oom", "from_batch": batch, "to_batch": new_batch,
                                    "from_grad_accum": grad_accum, "to_grad_accum": new_ga})
                update_status(rp, runtime_adjustments=adjustments)
                batch, grad_accum, resume_ckpt = new_batch, new_ga, None
                if rp.checkpoints.exists():
                    shutil.rmtree(rp.checkpoints)
        hist = history_frame(fit["log_history"])
        hist.to_csv(rp.results / "train_history.csv", index=False)
        write_json(rp.results / "log_history.json", fit["log_history"])
        meta = {
            "run_id": run_id, "profile": cfg["profile"], "model_alias": model_alias, "model_id": model_id,
            "model_revision": fit["revision"], "loss": loss, "head": tr["head"], "max_length": tr["max_length"],
            "precision": precision,
            "seed": seed, "trained_at": now_iso(), "output": "raw scalar rating on the 1-5 scale (unclipped)",
        }
        write_json(rp.best_model / REGRESSION_META_FILE, meta)
        if not (rp.best_model / "config.json").is_file():
            raise RuntimeError(f"best_model was not saved correctly in {rp.best_model}")
        eff = {
            "kind": "transformer", "model": model_alias, "model_id": model_id, "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "precision": precision, "max_length": tr["max_length"],
            "train_batch_size": batch, "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": batch * grad_accum, "n_train_samples": len(train_df),
            "train_seconds": round(fit["train_seconds"], 2),
            "train_samples_per_second": fit["train_metrics"].get("train_samples_per_second"),
            "peak_gpu_memory_mb": None if fit["peak_gpu_memory_mb"] is None else round(fit["peak_gpu_memory_mb"], 1),
            "best_model_size_bytes": dir_size_bytes(rp.best_model),
            "global_step": fit["global_step"], "epochs_completed": fit["epochs_completed"],
            "best_checkpoint": fit["best_checkpoint"], "resumed": bool(resume_ckpt),
            **fit["params"],
        }
        write_json(rp.results / "efficiency.json", {"training": eff})
        update_status(rp, train_status="COMPLETE", finished_at=now_iso(), model_revision=fit["revision"],
                      best_val_mae_trainer=fit["best_metric_val_mae"], best_checkpoint=fit["best_checkpoint"])
    except Exception as exc:
        update_status(rp, train_status="FAILED", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc(limit=8))
        _free_cuda()
        raise

    # Reload the saved best model from disk and re-score validation (the persistence check).
    try:
        report = evaluate_run(cfg, run_id, "val", device=tr["device"])
    except Exception as exc:
        update_status(rp, train_status="FAILED", error=f"Reload/validation failed: {type(exc).__name__}: {exc}")
        raise
    best = fit["best_metric_val_mae"]
    diff = abs(report["raw"]["mae"] - best) if best is not None else None
    update_status(rp, reload_check={"val_mae_reloaded": report["raw"]["mae"], "val_mae_trainer": best,
                                    "abs_diff": diff, "tolerance": RELOAD_MAE_TOLERANCE})
    if diff is not None and diff > RELOAD_MAE_TOLERANCE:
        update_status(rp, train_status="FAILED",
                      error=f"Reloaded model val MAE {report['raw']['mae']:.4f} != trainer best {best:.4f}")
        raise RuntimeError(f"Reload check failed for {run_id}: diff={diff:.4f}")
    if tr.get("cleanup_checkpoints") and rp.checkpoints.exists():
        shutil.rmtree(rp.checkpoints)
        log.info("Removed intermediate checkpoints after successful reload check")
    log.info("Run %s complete | val MAE=%.4f (trainer best %.4f) | %s", run_id, report["raw"]["mae"],
             best if best is not None else float("nan"), rp.results)
    return run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer regression model (train/val only).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="bert | roberta | distilbert | HF id | local path")
    parser.add_argument("--loss", choices=["mse", "smooth_l1"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run from its last checkpoint")
    parser.add_argument("--head", choices=["native", "linear"], default=None,
                        help="Regression head (default: training.head from the config, i.e. native)")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    run_id = train_transformer(cfg, args.model, loss=args.loss, seed=args.seed, max_steps=args.max_steps,
                               resume=args.resume, head=args.head)
    print(f"Run id: {run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
