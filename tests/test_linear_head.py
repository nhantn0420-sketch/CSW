"""Uniform linear regression head (follow-up E09-E11)."""

import numpy as np
import pytest
import torch

from yelp_regression.config import load_config, transformer_run_spec
from yelp_regression.data import prepare_data
from yelp_regression.modeling import (LINEAR_HEAD_CONFIG, LinearHeadRegressor, build_model, load_saved_model,
                                      load_tokenizer, regression_output)


@pytest.fixture(scope="module")
def tiny_distilbert_dir(tmp_path_factory, tiny_model_dir):
    """Tiny DistilBERT (no token_type_ids, no pooler) sharing the tiny BERT vocabulary."""
    from transformers import BertTokenizerFast, DistilBertConfig, DistilBertModel

    d = tmp_path_factory.mktemp("tiny_distilbert")
    tok = BertTokenizerFast.from_pretrained(tiny_model_dir)
    cfg = DistilBertConfig(vocab_size=tok.vocab_size, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                           max_position_embeddings=128)
    DistilBertModel(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return d


@pytest.mark.parametrize("which", ["bert", "distilbert"])
@pytest.mark.parametrize("batch", [1, 3])
def test_linear_head_structure_forward_backward(tiny_model_dir, tiny_distilbert_dir, which, batch):
    path = str(tiny_model_dir if which == "bert" else tiny_distilbert_dir)
    model = build_model(path, head="linear", dropout=0.1)
    assert isinstance(model, LinearHeadRegressor)
    # the head is exactly one Linear(hidden, 1) (+ dropout); BERT's pooler is not used/created
    assert isinstance(model.regressor, torch.nn.Linear) and model.regressor.out_features == 1
    assert model.regressor.in_features == model.config.hidden_size
    assert getattr(model.encoder, "pooler", None) is None
    tok = load_tokenizer(path)
    enc = tok(["the food was great"] * batch, return_tensors="pt", padding=True)
    logits = model(**enc).logits
    assert logits.shape == (batch, 1)
    loss = torch.mean((regression_output(logits) - 4.0) ** 2)
    loss.backward()
    assert model.regressor.weight.grad is not None
    layer_grads = [p.grad for n, p in model.encoder.named_parameters() if "layer" in n and p.ndim > 1]
    assert layer_grads and all(g is not None and torch.isfinite(g).all() for g in layer_grads)  # end-to-end


def test_linear_head_save_load_roundtrip(tiny_model_dir, tmp_path):
    model = build_model(str(tiny_model_dir), head="linear").eval()
    model.save_pretrained(tmp_path / "best")
    assert (tmp_path / "best" / LINEAR_HEAD_CONFIG).is_file() and (tmp_path / "best" / "config.json").is_file()
    again = load_saved_model(tmp_path / "best").eval()
    tok = load_tokenizer(str(tiny_model_dir))
    enc = tok(["great pizza", "terrible service and cold food"], return_tensors="pt", padding=True)
    with torch.no_grad():
        assert torch.allclose(model(**enc).logits, again(**enc).logits, atol=1e-6)


def test_native_run_ids_unaffected_by_head_option(project):
    cfg = load_config(project)
    native = transformer_run_spec(cfg, "bert", "mse", 42, "fp")
    without = {**cfg, "training": {k: v for k, v in cfg["training"].items()
                                   if k not in ("head", "linear_head_dropout")}}
    assert native == transformer_run_spec(without, "bert", "mse", 42, "fp")
    assert "head" not in native["training"]
    linear = transformer_run_spec({**cfg, "training": {**cfg["training"], "head": "linear"}}, "bert", "mse", 42, "fp")
    assert linear["training"]["head"] == "linear" and linear["training"]["linear_head_dropout"] == 0.1


def test_linear_head_train_lock_test_report(project):
    """Follow-up suite end to end on CPU: train -> reload check -> lock (flagged follow-up) -> test -> report."""
    from yelp_regression.config import resolve_paths
    from yelp_regression.inference import load_predictor
    from yelp_regression.run_experiments import _selected, main as rx_main, stage_lock
    from yelp_regression.runs import read_status, run_paths
    from yelp_regression.utils import read_json

    cfg = load_config(project)
    prepare_data(cfg)
    assert rx_main(["--config", str(project), "--suite", "core", "--only", "E03", "--stage", "train"]) == 0
    assert rx_main(["--config", str(project), "--suite", "linear_head", "--only", "E09", "--stage", "train"]) == 0
    core = _selected(cfg, "core", ["E03"], [42], None)
    lin = _selected(cfg, "linear_head", ["E09"], [42], None)
    assert lin[0]["run_id"].startswith("E09_bert-linhead_mse_s42_")
    rp = run_paths(cfg, lin[0]["run_id"])
    st = read_status(rp)
    assert st["train_status"] == "COMPLETE" and st["head"] == "linear"
    assert st["reload_check"]["abs_diff"] <= st["reload_check"]["tolerance"]
    assert (rp.best_model / LINEAR_HEAD_CONFIG).is_file()
    assert read_json(rp.best_model / "regression_meta.json")["head"] == "linear"
    assert load_predictor(rp.artifacts, device="cpu").head == "linear"
    stage_lock(cfg, "core", core)
    lock = stage_lock(cfg, "linear_head", lin)
    assert lock["followup"] is True and "PROTOCOL_LOCK_core.json" in lock["locked_after"]
    assert rx_main(["--config", str(project), "--suite", "core", "--stage", "test", "--skip-benchmark"]) == 0
    assert rx_main(["--config", str(project), "--suite", "linear_head", "--stage", "test", "--skip-benchmark"]) == 0
    from yelp_regression import report as report_mod
    assert report_mod.main(["--config", str(project)]) == 0
    summary = resolve_paths(cfg).results_dir / "summary"
    md = (summary / "comparison.md").read_text(encoding="utf-8")
    main_table = md.split("## Follow-up")[0]
    assert "linear head" not in main_table.split("## Error analysis")[0]  # main tables exclude the follow-up
    assert "## Follow-up (exploratory): uniform linear regression head" in md
    comp = __import__("pandas").read_csv(summary / "head_comparison.csv")
    assert set(comp["head"]) == {"native", "linear"} and np.isfinite(comp["test_mae"]).all()
    assert (summary / "figures" / "head_comparison.png").is_file()
