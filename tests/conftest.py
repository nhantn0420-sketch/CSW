"""Shared offline fixtures: an isolated project root and a tiny randomly initialised BERT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

WORDS = (
    "the food our server pizza this place coffee staff dinner burger ambiance service sushi brunch pasta bar "
    "was terrible cold and bland made me sick rude slow a total disaster disappointing below average not great "
    "overpriced for what it left lot to be desired okay fine but nothing special decent hit or miss really good "
    "tasty friendly quick well done pleasant amazing outstanding best in town absolutely perfect fantastic i would "
    "come back sure will return parking easy we waited ten minutes prices were reasonable busy on friday visit "
    "great love loved hate never again"
).split()


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory) -> Path:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    d = tmp_path_factory.mktemp("tiny_bert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "!", "?", "(", ")"]
    vocab += sorted(set(WORDS)) + [str(i) for i in range(10)] + [f"##{i}" for i in range(10)]
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=128, num_labels=1,
                        problem_type="regression")
    model = BertForSequenceClassification(config)
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return d


@pytest.fixture()
def project(tmp_path, monkeypatch, tiny_model_dir):
    """Isolated project root with a synthetic smoke config using the tiny model on CPU."""
    for var in ("YELP_DATA_DIR", "YELP_ARTIFACTS_DIR", "YELP_RESULTS_DIR", "YELP_RAW_REVIEW_PATH"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("YELP_PROJECT_ROOT", str(tmp_path))
    cfg = {
        "profile": "unittest",
        "seed": 42,
        "data": {"source": "synthetic", "train_size": 60, "val_size": 20, "test_size": 20,
                 "split_seed": 42, "synthetic_pool_size": 150},
        "models": {"tiny": str(tiny_model_dir), "bert": str(tiny_model_dir)},
        "training": {"device": "cpu", "max_length": 32, "train_batch_size": 4, "eval_batch_size": 8,
                     "gradient_accumulation_steps": 2, "epochs": 1, "max_steps": 3, "logging_steps": 1,
                     "save_total_limit": 1, "learning_rate": 1e-3},
        "baseline": {"tfidf": {"ngram_range": [1, 2], "max_features": 500, "min_df": 1, "sublinear_tf": True}},
        "evaluation": {"predict_batch_size": 8},
        "benchmark": {"n_warmup": 1, "n_latency": 3, "throughput_batch_size": 4, "n_throughput_batches": 2},
    }
    path = tmp_path / "configs" / "unittest.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def write_kaggle_fixture(path: Path, n_valid: int = 400) -> dict:
    """JSONL mimicking yelp_academic_dataset_review.json with known defects."""
    import numpy as np

    rng = np.random.default_rng(0)
    lines = []
    for i in range(n_valid):
        stars = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.08, 0.1, 0.2, 0.47]))
        rec = {"review_id": f"r{i:05d}", "user_id": "u", "business_id": f"b{i % 37}", "stars": float(stars),
               "text": f"Review number {i} with {stars} stars. " + "good " * (i % 7), "date": "2020-01-01"}
        lines.append(json.dumps(rec))
    # exact duplicate (same normalised text, same rating) -> one copy dropped
    dup = json.loads(lines[0]); dup["review_id"] = "dup0"; dup["text"] = "  " + dup["text"].upper() + "  "
    lines.append(json.dumps(dup))
    # conflicting duplicate -> whole group dropped (2 rows)
    c1 = {"review_id": "c1", "business_id": "b", "stars": 1.0, "text": "Conflicting text here.", "date": "x"}
    c2 = {"review_id": "c2", "business_id": "b", "stars": 5.0, "text": "conflicting   TEXT here.", "date": "x"}
    lines += [json.dumps(c1), json.dumps(c2)]
    bad = [
        {"review_id": "x1", "stars": 0.0, "text": "zero stars"},
        {"review_id": "x2", "stars": 6.0, "text": "six stars"},
        {"review_id": "x3", "stars": 3.5, "text": "half star"},
        {"review_id": "x4", "stars": 4.0, "text": None},
        {"review_id": "x5", "stars": 4.0, "text": "   "},
        {"review_id": "x6", "stars": "five", "text": "string stars"},
        {"stars": 4.0, "text": "no id"},
    ]
    lines += [json.dumps(b) for b in bad]
    lines.append("{not valid json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"n_lines": len(lines), "n_valid_unique": n_valid}
