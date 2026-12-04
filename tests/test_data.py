import numpy as np
import pandas as pd
import pytest

from yelp_regression.config import load_config, resolve_paths
from yelp_regression.data import (SPLITS, clean_text, dedupe_pool, generate_synthetic, load_manifest, load_split,
                                  normalize_for_hash, prepare_data, stratified_split, text_hash, validate_record,
                                  validate_splits, verify_processed)

from .conftest import write_kaggle_fixture


def test_hash_normalisation_and_cleaning():
    assert normalize_for_hash("  Ｇｒｅａｔ\tFOOD \n ") == "great food"
    assert text_hash("Great food") == text_hash("  great   FOOD ")
    assert text_hash("not good") != text_hash("good")
    assert clean_text("  I did NOT like it!\x00 ") == "I did NOT like it!"  # negation & punctuation kept


@pytest.mark.parametrize("text,stars,reason", [
    (None, 4, "text_null"), (123, 4, "text_wrong_type"), ("ok", None, "rating_null"), ("ok", "5", "rating_wrong_type"),
    ("ok", 0, "rating_out_of_range"), ("ok", 6.0, "rating_out_of_range"), ("ok", 3.5, "rating_not_integer"),
    ("   ", 3, "text_empty"), ("ok", True, "rating_wrong_type"),
])
def test_validate_record_rejects(text, stars, reason):
    assert validate_record(text, stars)[2] == reason


def test_validate_record_accepts_float_and_int():
    assert validate_record(" fine ", 5.0) == ("fine", 5.0, None)
    assert validate_record("fine", 1) == ("fine", 1.0, None)


def test_dedupe_drops_conflicts_and_keeps_first():
    pool = pd.DataFrame({"order": [0, 1, 2, 3, 4], "rating": [5.0, 5.0, 1.0, 2.0, 3.0],
                         "hash64": [10, 10, 20, 20, 30]})
    out, stats = dedupe_pool(pool)
    assert out["order"].tolist() == [0, 4]
    assert stats["conflicting_groups"] == 1 and stats["rows_dropped_conflicting_labels"] == 2
    assert stats["rows_dropped_exact_duplicates"] == 1


def test_stratified_split_preserves_distribution_and_refuses_shortfall():
    df = generate_synthetic(2000, seed=1)
    sizes = {"train": 800, "val": 100, "test": 100}
    splits = stratified_split(df, sizes, seed=42)
    assert {k: len(v) for k, v in splits.items()} == sizes
    full = df["rating"].value_counts(normalize=True)
    tr = splits["train"]["rating"].value_counts(normalize=True)
    assert np.allclose(full.sort_index(), tr.sort_index(), atol=0.02)
    validate_splits(splits)
    again = stratified_split(df, sizes, seed=42)
    assert splits["test"]["sample_id"].tolist() == again["test"]["sample_id"].tolist()  # deterministic
    with pytest.raises(ValueError, match="Not enough"):
        stratified_split(df, {"train": 5000, "val": 10, "test": 10}, seed=42)


def test_validate_splits_detects_leakage():
    df = generate_synthetic(200, seed=2)
    splits = stratified_split(df, {"train": 100, "val": 20, "test": 20}, seed=0)
    splits["test"] = pd.concat([splits["test"].iloc[:-1], splits["train"].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Leakage"):
        validate_splits(splits)


def test_prepare_synthetic_end_to_end(project):
    cfg = load_config(project)
    out = prepare_data(cfg)
    manifest = load_manifest(cfg)
    assert manifest["counts"] == {"train": 60, "val": 20, "test": 20}
    for s in SPLITS:
        df = load_split(cfg, s)
        assert df["rating"].dtype == np.float32
        assert list(df.columns[:5]) == ["sample_id", "text", "rating", "text_hash", "source_split"]
    assert all(v["text_hash_overlap"] == 0 for v in manifest["overlap_check"].values())
    assert (out / "split_statistics.csv").is_file()
    # immutable: second call does not rebuild
    fp = manifest["manifest_fingerprint"]
    prepare_data(cfg)
    assert load_manifest(cfg)["manifest_fingerprint"] == fp
    verify_processed(cfg)


def test_prepare_kaggle_fixture(project, tmp_path):
    raw = tmp_path / "data" / "raw" / "reviews.json"
    raw.parent.mkdir(parents=True)
    info = write_kaggle_fixture(raw, n_valid=400)
    cfg = load_config(project, {"data": {"source": "kaggle", "raw_path": str(raw), "train_size": 200,
                                         "val_size": 50, "test_size": 50}})
    prepare_data(cfg)
    m = load_manifest(cfg)
    c = m["cleaning"]
    assert c["n_lines_read"] == info["n_lines"]
    assert c["dropped_by_reason"] == {
        "rating_out_of_range": 2, "rating_not_integer": 1, "text_null": 1, "text_empty": 1,
        "rating_wrong_type": 1, "missing_review_id": 1, "json_decode_error": 1}
    assert c["conflicting_groups"] == 1 and c["rows_dropped_conflicting_labels"] == 2
    assert c["rows_dropped_exact_duplicates"] == 1
    assert c["rows_after_dedupe"] == 400
    assert m["raw_file"]["sha256"] and m["rating_mapping"] == "rating = float(stars)"
    test = load_split(cfg, "test")
    assert set(test["rating"].unique()) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    assert not set(test["sample_id"]) & {"c1", "c2"}
    assert "business_id" in test.columns
    verify_processed(cfg)


def test_missing_raw_file_has_helpful_error(project):
    cfg = load_config(project, {"data": {"source": "kaggle", "raw_path": "does/not/exist.json"}})
    with pytest.raises(FileNotFoundError, match="kaggle.com/datasets/yelp-dataset"):
        prepare_data(cfg)


def test_subset_profile(project, tmp_path):
    parent = load_config(project)
    prepare_data(parent)
    sub_cfg = load_config(project, {"profile": "unittest_sub", "data": {"subset_of": "unittest", "train_size": 30,
                                                                         "val_size": 10, "test_size": 10}})
    prepare_data(sub_cfg)
    for s in SPLITS:
        assert set(load_split(sub_cfg, s)["sample_id"]) <= set(load_split(parent, s)["sample_id"])
    assert load_manifest(sub_cfg)["subset_of"]["profile"] == "unittest"
    assert resolve_paths(sub_cfg).processed_dir.name == "unittest_sub"
