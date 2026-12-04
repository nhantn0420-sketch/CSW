import numpy as np
import pandas as pd
import pytest
import torch

from yelp_regression.config import load_config
from yelp_regression.data import load_split, prepare_data
from yelp_regression.modeling import (build_model, count_parameters, load_tokenizer, regression_output,
                                      resolve_precision, tokenize_frame)
from yelp_regression.train import make_regression_trainer_class


def test_regression_output_shapes():
    assert regression_output(torch.zeros(1, 1)).shape == (1,)  # batch size 1 stays 1-D
    assert regression_output(torch.zeros(5, 1)).shape == (5,)
    with pytest.raises(ValueError):
        regression_output(torch.zeros(5, 5))
    with pytest.raises(ValueError):
        regression_output(torch.zeros(5))


@pytest.mark.parametrize("batch", [1, 3])
def test_tiny_model_forward_backward(tiny_model_dir, batch):
    tok = load_tokenizer(str(tiny_model_dir))
    model = build_model(str(tiny_model_dir))
    assert model.config.num_labels == 1 and model.config.problem_type == "regression"
    enc = tok(["the food was great"] * batch, return_tensors="pt", padding=True)
    logits = model(**enc).logits
    assert logits.shape == (batch, 1)
    preds = regression_output(logits)
    loss = torch.mean((preds - torch.full((batch,), 4.0)) ** 2)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads) and all(torch.isfinite(g).all() for g in grads)
    assert count_parameters(model)["trainable_params"] > 0


def test_tokenize_frame_labels_float32_and_collator(tiny_model_dir):
    from transformers import DataCollatorWithPadding

    tok = load_tokenizer(str(tiny_model_dir))
    df = pd.DataFrame({"text": ["good", "the food was terrible and cold"], "rating": np.array([5, 1], np.float32)})
    ds = tokenize_frame(df, tok, max_length=8)
    assert ds.features["labels"].dtype == "float32"
    batch = DataCollatorWithPadding(tok)([ds[0], ds[1]])
    assert batch["labels"].dtype == torch.float32 and batch["labels"].shape == (2,)
    assert batch["input_ids"].shape[1] <= 8  # truncation + dynamic padding


def test_trainer_compute_loss_mse_and_smooth_l1(tiny_model_dir, tmp_path):
    from transformers import TrainingArguments

    tok = load_tokenizer(str(tiny_model_dir))
    model = build_model(str(tiny_model_dir))
    Trainer = make_regression_trainer_class()
    enc = tok(["the food was great"], return_tensors="pt", padding=True)
    inputs = {**enc, "labels": torch.tensor([5.0])}
    args = TrainingArguments(output_dir=str(tmp_path / "out"), use_cpu=True, report_to="none")
    for loss_name in ("mse", "smooth_l1"):
        tr = Trainer(model=model, args=args, loss_name=loss_name)
        assert tr.loss_is_scaled_for_ga is False and tr.model_accepts_loss_kwargs is False
        loss, out = tr.compute_loss(model, dict(inputs), return_outputs=True)
        pred = out.logits.squeeze(-1)
        expected = (torch.mean((pred - 5.0) ** 2) if loss_name == "mse"
                    else torch.nn.functional.smooth_l1_loss(pred, torch.tensor([5.0])))
        assert torch.allclose(loss, expected)
        assert "labels" in inputs  # caller's dict is not mutated


def test_best_checkpoint_restores_legacy_layernorm_names(tmp_path):
    """Regression test: Hub BERT checkpoints use LayerNorm.gamma/beta; transformers 5 re-saves them that way
    and a non-strict load_state_dict (as in Trainer._load_best_model) silently skips them."""
    from safetensors.torch import load_file, save_file
    from transformers import BertConfig, BertForSequenceClassification

    from yelp_regression.train import load_best_checkpoint

    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, num_labels=1, problem_type="regression")
    src = tmp_path / "hub"
    BertForSequenceClassification(cfg).save_pretrained(src)
    sd = load_file(src / "model.safetensors")
    legacy = {k.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): v
              for k, v in sd.items()}
    save_file(legacy, src / "model.safetensors", metadata={"format": "pt"})
    model = build_model(str(src))  # like loading google-bert/bert-base-uncased
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "LayerNorm" in name:
                p.fill_(0.77)  # "best epoch" LayerNorm values
    ckpt = tmp_path / "checkpoint-1"
    model.save_pretrained(ckpt)
    saved = load_file(ckpt / "model.safetensors")
    partial = BertForSequenceClassification(cfg).load_state_dict(saved, strict=False)
    if partial.missing_keys:  # the transformers behaviour this guards against
        assert any("LayerNorm" in k for k in partial.missing_keys)
    restored = load_best_checkpoint(str(ckpt))
    for (n1, a), (n2, b) in zip(model.state_dict().items(), restored.state_dict().items()):
        assert n1 == n2 and torch.equal(a, b), n1


@pytest.mark.parametrize("major,expected", [(7, "fp16"), (8, "bf16"), (9, "bf16")])  # T4=7.5, A100/L4=8.x
def test_precision_auto_uses_native_bf16_only(monkeypatch, major, expected):
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(major=major, minor=5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # emulation would say True
    assert resolve_precision("auto", torch.device("cuda")) == expected
    if expected == "fp16":
        with pytest.raises(ValueError, match="native bf16"):
            resolve_precision("bf16", torch.device("cuda"))


def test_precision_resolution_cpu():
    assert resolve_precision("auto", torch.device("cpu")) == "fp32"
    with pytest.raises(ValueError):
        resolve_precision("bf16", torch.device("cpu"))


def test_train_transformer_tiny_end_to_end(project):
    """Tiny-model training on CPU: train -> save -> reload -> validation metrics (no test access)."""
    from yelp_regression.runs import read_status, run_paths
    from yelp_regression.train import train_transformer
    from yelp_regression.utils import read_json

    cfg = load_config(project)
    prepare_data(cfg)
    run_id = train_transformer(cfg, "tiny", loss="smooth_l1")
    rp = run_paths(cfg, run_id)
    st = read_status(rp)
    assert st["train_status"] == "COMPLETE" and st["test_status"] == "NOT_RUN"
    assert (rp.best_model / "config.json").is_file()
    assert (rp.best_model / "model.safetensors").is_file()
    assert (rp.best_model / "regression_meta.json").is_file()
    assert not rp.checkpoints.exists()  # cleaned only after reload check
    val = read_json(rp.results / "val_metrics.json")
    assert val["n_samples"] == len(load_split(cfg, "val")) and np.isfinite(val["raw"]["mae"])
    assert st["reload_check"]["abs_diff"] <= st["reload_check"]["tolerance"]
    assert not (rp.results / "test_metrics.json").exists()
    hist = pd.read_csv(rp.results / "train_history.csv")
    assert {"val_mae", "val_loss", "train_loss_mean_logged"} <= set(hist.columns)
    for name in ("resolved_config.yaml", "environment.json", "data_manifest_ref.json", "efficiency.json"):
        assert (rp.results / name).is_file()
    # Re-running is a no-op (does not overwrite a completed run)
    assert train_transformer(cfg, "tiny", loss="smooth_l1") == run_id
