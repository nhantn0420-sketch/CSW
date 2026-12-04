import json

import numpy as np
import pandas as pd
import pytest

from yelp_regression.config import load_config
from yelp_regression.data import prepare_data
from yelp_regression.inference import TransformerPredictor, load_predictor, predict_one
from yelp_regression.runs import ProtocolError, RunConflictError, read_status, run_paths
from yelp_regression.utils import read_json


def test_predictor_batch_and_single(tiny_model_dir):
    pred = TransformerPredictor(tiny_model_dir, device="cpu", max_length=16)
    texts = ["good", "the food was terrible and cold and the staff was rude", "okay"]
    batched = pred.predict(texts, batch_size=2)
    single = np.array([pred.predict([t])[0] for t in texts])
    assert batched.shape == (3,) and batched.dtype == np.float32
    assert np.allclose(batched, single, atol=1e-4)  # length bucketing keeps the original order
    res = predict_one(pred, "great pizza")
    assert set(res) == {"raw", "clipped"} and 1.0 <= res["clipped"] <= 5.0


def test_empty_input_and_missing_checkpoint(tiny_model_dir, tmp_path):
    pred = TransformerPredictor(tiny_model_dir, device="cpu")
    with pytest.raises(ValueError, match="empty"):
        predict_one(pred, "   ")
    with pytest.raises(FileNotFoundError, match="config.json missing"):
        TransformerPredictor(tmp_path / "nope")
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "nope")


def test_full_protocol_baselines_lock_test_report(project):
    """smoke-scale run of the whole protocol: baselines + tiny transformer -> lock -> test -> report."""
    from yelp_regression import report as report_mod
    from yelp_regression.run_experiments import main as rx_main

    cfg = load_config(project)
    prepare_data(cfg)
    args = ["--config", str(project), "--suite", "core", "--only", "E01", "E02", "E03"]
    assert rx_main(args + ["--stage", "train"]) == 0
    from yelp_regression.run_experiments import _selected
    runs = _selected(cfg, "core", ["E01", "E02", "E03"], [42], None)
    # Test before lock is refused
    from yelp_regression.evaluate import evaluate_run
    with pytest.raises(ProtocolError, match="protocol lock"):
        evaluate_run(cfg, runs[0]["run_id"], "test")
    # Locking a suite with untrained runs (E04/E05) is refused
    with pytest.raises(ProtocolError, match="not trained"):
        rx_main(["--config", str(project), "--suite", "core", "--stage", "lock"])
    # Lock the trained subset via the API, then test once
    from yelp_regression.run_experiments import stage_lock
    stage_lock(cfg, "core", runs)
    assert rx_main(["--config", str(project), "--suite", "core", "--stage", "test"]) == 0
    for r in runs:
        rp = run_paths(cfg, r["run_id"])
        assert read_status(rp)["test_status"] == "COMPLETE"
        preds = pd.read_csv(rp.results / "test_predictions.csv")
        assert list(preds.columns) == ["sample_id", "y_true", "y_pred_raw", "y_pred_clipped", "residual"]
        assert len(preds) == 20 and preds["sample_id"].is_unique
        tm = read_json(rp.results / "test_metrics.json")
        assert tm["recompute_check"]["ok"] and tm["n_samples"] == 20
        assert abs(np.mean(np.abs(preds["residual"])) - tm["raw"]["mae"]) < 1e-5
        assert "inference" in read_json(rp.results / "efficiency.json")
    # Second test evaluation is refused
    with pytest.raises(ProtocolError, match="evaluated once"):
        evaluate_run(cfg, runs[2]["run_id"], "test")
    # Report aggregates real artifacts
    assert report_mod.main(["--config", str(project)]) == 0
    from yelp_regression.config import resolve_paths
    summary = resolve_paths(cfg).results_dir / "summary"
    metrics = pd.read_csv(summary / "metrics.csv")
    assert len(metrics) == 3 and metrics["test_mae"].notna().all()
    assert (summary / "comparison.md").is_file()
    assert any(summary.joinpath("figures").glob("*.png"))


def test_demo_lists_only_trained_models_sorted_by_validation(project):
    import importlib.util
    from pathlib import Path

    from yelp_regression.baseline import train_baseline

    spec = importlib.util.spec_from_file_location("demo_app", Path(__file__).resolve().parents[1] / "demo" / "app.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)  # gradio is imported lazily, so this works without it
    cfg = load_config(project)
    prepare_data(cfg)
    assert demo.available_models(cfg) == []
    train_baseline(cfg, "mean")
    train_baseline(cfg, "ridge")
    models = demo.available_models(cfg)
    assert len(models) == 2
    assert models[0]["val_mae"] <= models[1]["val_mae"]
    pred = load_predictor(models[0]["artifact_dir"])
    assert 0.0 < predict_one(pred, "the food was amazing")["clipped"] <= 5.0


def test_conflicting_run_is_not_overwritten(project):
    from yelp_regression.baseline import train_baseline

    cfg = load_config(project)
    prepare_data(cfg)
    run_id = train_baseline(cfg, "mean")
    rp = run_paths(cfg, run_id)
    status = read_json(rp.results / "status.json")
    status["spec_hash"] = "tampered"
    (rp.results / "status.json").write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(RunConflictError, match="different configuration"):
        train_baseline(cfg, "mean")
