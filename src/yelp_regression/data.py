"""Data preparation: load, validate, deduplicate, split and persist immutable manifests.

Sources
-------
* ``kaggle``    - Yelp Open Dataset ``yelp_academic_dataset_review.json`` (JSON Lines,
  ~7M reviews). Streamed in two passes so that the full file never sits in RAM:
  pass 1 validates every line and keeps only ``(line_no, stars, 64-bit text hash)``;
  pass 2 re-reads only the selected lines. ``rating = float(stars)`` (no +1 shift).
* ``synthetic`` - small offline, template-generated reviews for smoke tests. Never
  used for reporting.

Canonical schema of every split parquet:
``sample_id, text, rating (float32), text_hash, source_split`` (+ ``business_id``,
``date`` for Kaggle).

CLI::

    python -m yelp_regression.data --config configs/main.yaml [--raw-path PATH] [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
import unicodedata
from array import array
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Paths, load_config, resolve_paths
from .utils import get_logger, now_iso, read_json, setup_logging, sha256_bytes, write_json

log = get_logger("data")

SPLITS = ("train", "val", "test")
VALID_RATINGS = (1.0, 2.0, 3.0, 4.0, 5.0)
SCHEMA_COLUMNS = ["sample_id", "text", "rating", "text_hash", "source_split"]
DATA_FORMAT_VERSION = "1.0"

_WS_RE = re.compile(r"\s+")

try:  # orjson is ~3x faster for pass 1 but optional
    import orjson as _orjson

    def _loads(line: bytes) -> Any:
        return _orjson.loads(line)
except ImportError:  # pragma: no cover - depends on environment
    def _loads(line: bytes) -> Any:
        return json.loads(line)


# --------------------------------------------------------------------------- text utils
def clean_text(text: str) -> str:
    """Minimal cleaning: drop NUL / replace broken surrogates and strip outer whitespace.

    Negations, stop words, punctuation and casing are intentionally preserved.
    """
    if "\x00" in text:
        text = text.replace("\x00", "")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = text.encode("utf-8", "replace").decode("utf-8")
    return text.strip()


def normalize_for_hash(text: str) -> str:
    """NFKC + casefold + collapse whitespace. Only used for duplicate detection."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def text_hash64(text: str) -> int:
    """64-bit hash used for memory-efficient dedupe over the full dataset."""
    digest = hashlib.blake2b(normalize_for_hash(text).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def validate_record(text: Any, stars: Any) -> tuple[str | None, float | None, str | None]:
    """Return ``(clean_text, rating, None)`` or ``(None, None, reason)``."""
    if text is None:
        return None, None, "text_null"
    if not isinstance(text, str):
        return None, None, "text_wrong_type"
    if stars is None:
        return None, None, "rating_null"
    if isinstance(stars, bool) or not isinstance(stars, (int, float)):
        return None, None, "rating_wrong_type"
    rating = float(stars)
    if not np.isfinite(rating) or rating < 1.0 or rating > 5.0:
        return None, None, "rating_out_of_range"
    if rating not in VALID_RATINGS:
        return None, None, "rating_not_integer"
    cleaned = clean_text(text)
    if not cleaned:
        return None, None, "text_empty"
    return cleaned, rating, None


# --------------------------------------------------------------------------- dedupe & split
def dedupe_pool(pool: pd.DataFrame, key: str = "hash64") -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicate texts. Groups whose duplicates disagree on rating are dropped entirely.

    ``pool`` needs columns ``order`` (stable position), ``rating`` and ``key``.
    Within consistent groups the first occurrence (lowest ``order``) is kept.
    """
    grouped = pool.groupby(key, sort=False)["rating"]
    n_unique = grouped.transform("nunique")
    group_size = grouped.transform("size")
    conflict_mask = n_unique > 1
    stats = {
        "rows_before_dedupe": int(len(pool)),
        "duplicate_groups": int(pool.loc[group_size > 1, key].nunique()),
        "conflicting_groups": int(pool.loc[conflict_mask, key].nunique()),
        "rows_dropped_conflicting_labels": int(conflict_mask.sum()),
    }
    consistent = pool.loc[~conflict_mask].sort_values("order", kind="stable")
    deduped = consistent.drop_duplicates(subset=key, keep="first")
    stats["rows_dropped_exact_duplicates"] = int(len(consistent) - len(deduped))
    stats["rows_after_dedupe"] = int(len(deduped))
    return deduped.reset_index(drop=True), stats


def stratified_split(pool: pd.DataFrame, sizes: dict[str, int], seed: int,
                     label_col: str = "rating") -> dict[str, pd.DataFrame]:
    """Stratified (by rating) selection of ``sum(sizes)`` rows, then test -> val -> train.

    Keeps the natural rating distribution of the pool. Raises if the pool is too small.
    """
    total = sum(sizes[s] for s in SPLITS)
    if len(pool) < total:
        raise ValueError(
            f"Not enough clean, deduplicated rows: need {total} (train={sizes['train']}, "
            f"val={sizes['val']}, test={sizes['test']}) but only {len(pool)} available. "
            "Refusing to silently shrink the splits."
        )
    pool = pool.sort_values("order", kind="stable").reset_index(drop=True)
    if len(pool) > total:
        selected, _ = train_test_split(pool, train_size=total, stratify=pool[label_col], random_state=seed)
    else:
        selected = pool
    rest, test = train_test_split(selected, test_size=sizes["test"], stratify=selected[label_col],
                                  random_state=seed)
    train, val = train_test_split(rest, test_size=sizes["val"], stratify=rest[label_col], random_state=seed)
    out = {"train": train, "val": val, "test": test}
    return {k: v.sort_values("order", kind="stable").reset_index(drop=True) for k, v in out.items()}


def stratified_subset(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional (largest-remainder) per-rating allocation; works even for tiny classes."""
    if n > len(df):
        raise ValueError(f"Requested subset of {n} rows but parent split only has {len(df)}")
    if n == len(df):
        return df.sort_values("sample_id", kind="stable").reset_index(drop=True)
    df = df.sort_values("sample_id", kind="stable").reset_index(drop=True)
    counts = df["rating"].value_counts().sort_index()
    exact = counts / counts.sum() * n
    alloc = np.floor(exact).astype(int)
    remainder = (exact - alloc).sort_values(ascending=False, kind="stable")
    for rating in remainder.index[: n - int(alloc.sum())]:
        alloc[rating] += 1
    rng = np.random.default_rng(seed)
    picks = []
    for rating, k in alloc.items():
        idx = df.index[df["rating"] == rating].to_numpy()
        picks.append(rng.choice(idx, size=int(k), replace=False))
    sub = df.loc[np.sort(np.concatenate(picks))]
    return sub.reset_index(drop=True)


# --------------------------------------------------------------------------- kaggle loader
def scan_kaggle(raw_path: Path, max_rows: int | None = None, log_every: int = 500_000) -> dict[str, Any]:
    """Pass 1: validate every line and record (line_no, stars, hash64). Also fingerprints the file."""
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Kaggle review file not found: {raw_path}\n"
            "Download 'yelp_academic_dataset_review.json' from "
            "https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset and place it there, or pass "
            "--raw-path / set YELP_RAW_REVIEW_PATH."
        )
    line_nos, ratings, hashes = array("q"), array("b"), array("Q")
    drops: Counter[str] = Counter()
    file_hasher = hashlib.sha256()
    n_lines = 0
    t0 = time.time()
    with open(raw_path, "rb") as fh:
        for line_no, line in enumerate(fh):
            if max_rows is not None and line_no >= max_rows:
                break
            file_hasher.update(line)
            n_lines += 1
            if not line.strip():
                drops["blank_line"] += 1
                continue
            try:
                rec = _loads(line)
            except ValueError:
                drops["json_decode_error"] += 1
                continue
            if not isinstance(rec, dict):
                drops["json_not_object"] += 1
                continue
            if not rec.get("review_id"):
                drops["missing_review_id"] += 1
                continue
            text, rating, reason = validate_record(rec.get("text"), rec.get("stars"))
            if reason:
                drops[reason] += 1
                continue
            line_nos.append(line_no)
            ratings.append(int(rating))
            hashes.append(text_hash64(text))
            if n_lines % log_every == 0:
                log.info("pass 1: %s lines scanned (%.0fs)", f"{n_lines:,}", time.time() - t0)
    log.info("pass 1 done: %s lines, %s valid, %.0fs", f"{n_lines:,}", f"{len(line_nos):,}", time.time() - t0)
    return {
        "pool": pd.DataFrame({
            "order": np.frombuffer(line_nos, dtype=np.int64) if len(line_nos) else np.zeros(0, np.int64),
            "rating": np.frombuffer(ratings, dtype=np.int8).astype(np.float32) if len(ratings) else np.zeros(0, np.float32),
            "hash64": np.frombuffer(hashes, dtype=np.uint64) if len(hashes) else np.zeros(0, np.uint64),
        }),
        "n_lines_read": n_lines,
        "drops": dict(drops),
        "raw_sha256": file_hasher.hexdigest() if max_rows is None else None,
        "raw_sha256_prefix_rows": file_hasher.hexdigest() if max_rows is not None else None,
    }


def extract_kaggle_rows(raw_path: Path, line_numbers: Iterable[int]) -> pd.DataFrame:
    """Pass 2: re-read only the selected lines and build canonical records."""
    wanted = set(int(x) for x in line_numbers)
    last = max(wanted) if wanted else -1
    rows = []
    with open(raw_path, "rb") as fh:
        for line_no, line in enumerate(fh):
            if line_no > last:
                break
            if line_no not in wanted:
                continue
            rec = _loads(line)
            text, rating, reason = validate_record(rec.get("text"), rec.get("stars"))
            if reason:  # pragma: no cover - file changed between passes
                raise RuntimeError(f"Line {line_no} became invalid between passes ({reason}); was the file modified?")
            rows.append({
                "order": line_no,
                "sample_id": str(rec["review_id"]),
                "text": text,
                "rating": np.float32(rating),
                "text_hash": text_hash(text),
                "source_split": "kaggle_full",
                "business_id": rec.get("business_id"),
                "date": rec.get("date"),
            })
    if len(rows) != len(wanted):
        raise RuntimeError(f"Expected {len(wanted)} rows in pass 2, found {len(rows)}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- synthetic source
_SYN_SUBJECTS = ["The food", "Our server", "The pizza", "This place", "The coffee", "The staff", "Dinner",
                 "The burger", "The ambiance", "Service", "The sushi", "Brunch", "The pasta", "The bar"]
_SYN_PHRASES = {
    1: ["was terrible", "was cold and bland", "made me sick", "was rude and slow", "was a total disaster"],
    2: ["was disappointing", "was below average", "was not great", "was overpriced for what it was",
        "left a lot to be desired"],
    3: ["was okay", "was average", "was fine but nothing special", "was decent", "was hit or miss"],
    4: ["was really good", "was tasty", "was friendly and quick", "was well done", "was pleasant"],
    5: ["was amazing", "was outstanding", "was the best in town", "was absolutely perfect", "was fantastic"],
}
_SYN_TAILS = ["", " I would come back.", " Not sure I will return.", " Parking was easy.",
              " We waited ten minutes.", " Prices were reasonable.", " It was busy on Friday."]


def generate_synthetic(n: int, seed: int) -> pd.DataFrame:
    """Deterministic synthetic reviews with roughly Yelp-like skew towards 5 stars."""
    rng = np.random.default_rng(seed)
    probs = np.array([0.15, 0.08, 0.10, 0.20, 0.47])
    rows = []
    for i in range(n):
        rating = int(rng.choice([1, 2, 3, 4, 5], p=probs))
        k = int(rng.integers(1, 4))
        parts = [f"{rng.choice(_SYN_SUBJECTS)} {rng.choice(_SYN_PHRASES[rating])}." for _ in range(k)]
        text = " ".join(parts) + str(rng.choice(_SYN_TAILS)) + f" (visit {i})"
        rows.append({"order": i, "sample_id": f"synthetic-{i:06d}", "text": text, "rating": np.float32(rating),
                     "source_split": "synthetic"})
    df = pd.DataFrame(rows)
    df["text_hash"] = df["text"].map(text_hash)
    return df


# --------------------------------------------------------------------------- validation & IO
def split_fingerprint(df: pd.DataFrame) -> str:
    payload = "\n".join(f"{s}\t{h}\t{r:.1f}" for s, h, r in
                        sorted(zip(df["sample_id"], df["text_hash"], df["rating"].astype(float))))
    return sha256_bytes(payload.encode("utf-8"))


def manifest_fingerprint(split_fps: dict[str, str]) -> str:
    return sha256_bytes(json.dumps({k: split_fps[k] for k in SPLITS}, sort_keys=True).encode("utf-8"))


def validate_splits(splits: dict[str, pd.DataFrame], expected_sizes: dict[str, int] | None = None) -> dict[str, Any]:
    """Raise ``ValueError`` on any schema / leakage problem; return overlap statistics."""
    for name in SPLITS:
        df = splits[name]
        missing = [c for c in SCHEMA_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")
        if expected_sizes and len(df) != expected_sizes[name]:
            raise ValueError(f"{name}: expected {expected_sizes[name]} rows, got {len(df)}")
        if df["sample_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate sample_id values")
        if df["text_hash"].duplicated().any():
            raise ValueError(f"{name}: duplicate text_hash values (dedupe failed)")
        if df["rating"].dtype != np.float32:
            raise ValueError(f"{name}: rating dtype must be float32, got {df['rating'].dtype}")
        if not df["rating"].isin(VALID_RATINGS).all():
            raise ValueError(f"{name}: ratings outside {{1,2,3,4,5}}")
        if (df["text"].str.len() == 0).any():
            raise ValueError(f"{name}: empty texts")
    overlaps: dict[str, Any] = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            id_ov = len(set(splits[a]["sample_id"]) & set(splits[b]["sample_id"]))
            hash_ov = len(set(splits[a]["text_hash"]) & set(splits[b]["text_hash"]))
            overlaps[f"{a}_{b}"] = {"sample_id_overlap": id_ov, "text_hash_overlap": hash_ov}
            if id_ov or hash_ov:
                raise ValueError(f"Leakage between {a} and {b}: ids={id_ov}, hashes={hash_ov}")
    return overlaps


def split_statistics(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in SPLITS:
        df = splits[name]
        counts = df["rating"].value_counts().reindex(VALID_RATINGS, fill_value=0)
        row: dict[str, Any] = {"split": name, "n": len(df), "rating_mean": float(df["rating"].mean()),
                               "rating_std": float(df["rating"].std(ddof=0)),
                               "chars_mean": float(df["text"].str.len().mean())}
        for r, c in counts.items():
            row[f"n_{int(r)}star"] = int(c)
            row[f"p_{int(r)}star"] = float(c / len(df))
        rows.append(row)
    return pd.DataFrame(rows)


def _write_splits(out_dir: Path, splits: dict[str, pd.DataFrame], manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_cols = SCHEMA_COLUMNS + [c for c in ("business_id", "date") if c in splits["train"].columns]
    for name in SPLITS:
        splits[name][keep_cols].to_parquet(out_dir / f"{name}.parquet", index=False)
    split_statistics(splits).to_csv(out_dir / "split_statistics.csv", index=False)
    write_json(out_dir / "manifest.json", manifest)  # written last: its presence marks completion


def _build_manifest(cfg: dict[str, Any], splits: dict[str, pd.DataFrame], extra: dict[str, Any]) -> dict[str, Any]:
    fps = {name: split_fingerprint(splits[name]) for name in SPLITS}
    overlaps = validate_splits(splits, {s: cfg["data"][f"{s}_size"] for s in SPLITS})
    return {
        "data_format_version": DATA_FORMAT_VERSION,
        "profile": cfg["profile"],
        "created_at": now_iso(),
        "source": cfg["data"]["source"],
        "split_seed": cfg["data"]["split_seed"],
        "rating_mapping": "rating = float(stars)" if cfg["data"]["source"] == "kaggle" else "synthetic integer",
        "counts": {name: int(len(splits[name])) for name in SPLITS},
        "rating_distribution": {
            name: {str(int(k)): int(v) for k, v in splits[name]["rating"].value_counts().sort_index().items()}
            for name in SPLITS
        },
        "split_fingerprints": fps,
        "manifest_fingerprint": manifest_fingerprint(fps),
        "overlap_check": overlaps,
        **extra,
    }


def prepare_kaggle(cfg: dict[str, Any], paths: Paths) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    d = cfg["data"]
    t0 = time.time()
    scan = scan_kaggle(paths.raw_path, max_rows=d.get("max_rows"))
    pool, dedupe_stats = dedupe_pool(scan["pool"])
    sizes = {s: d[f"{s}_size"] for s in SPLITS}
    selected = stratified_split(pool, sizes, seed=d["split_seed"])
    all_lines = np.concatenate([selected[s]["order"].to_numpy() for s in SPLITS])
    log.info("pass 2: extracting %d selected reviews", len(all_lines))
    rows = extract_kaggle_rows(paths.raw_path, all_lines).set_index("order")
    splits = {s: rows.loc[selected[s]["order"].to_numpy()].reset_index() for s in SPLITS}
    for s in SPLITS:  # sanity: pass-2 hashes must agree with pass 1
        h64 = splits[s]["text"].map(text_hash64).to_numpy(dtype=np.uint64)
        if not np.array_equal(h64, selected[s]["hash64"].to_numpy(dtype=np.uint64)):
            raise RuntimeError(f"Hash mismatch between passes for split {s}")
    pool_dist = pool["rating"].value_counts().sort_index()
    extra = {
        "raw_file": {
            "name": paths.raw_path.name,
            "size_bytes": paths.raw_path.stat().st_size,
            "sha256": scan["raw_sha256"],
            "sha256_of_first_max_rows": scan["raw_sha256_prefix_rows"],
            "max_rows": d.get("max_rows"),
            "dataset_url": "https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset",
        },
        "cleaning": {
            "n_lines_read": scan["n_lines_read"],
            "dropped_by_reason": scan["drops"],
            "valid_rows": int(len(scan["pool"])),
            **dedupe_stats,
            "pool_rating_distribution": {str(int(k)): int(v) for k, v in pool_dist.items()},
        },
        "dedupe_scope": "global over all valid rows of the raw file, before splitting",
        "split_method": "stratified by rating; natural distribution of the deduplicated pool",
        "build_seconds": round(time.time() - t0, 1),
    }
    return splits, extra


def prepare_synthetic(cfg: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    d = cfg["data"]
    raw = generate_synthetic(int(d.get("synthetic_pool_size", 300)), seed=d["split_seed"])
    raw["hash64"] = raw["text"].map(text_hash64).astype(np.uint64)
    pool, dedupe_stats = dedupe_pool(raw)
    sizes = {s: d[f"{s}_size"] for s in SPLITS}
    splits = stratified_split(pool, sizes, seed=d["split_seed"])
    extra = {"cleaning": {"dropped_by_reason": {}, **dedupe_stats},
             "split_method": "stratified by rating (synthetic smoke data, not for reporting)"}
    return splits, extra


def prepare_subset(cfg: dict[str, Any], paths: Paths) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    parent = cfg["data"]["subset_of"]
    parent_dir = paths.processed_for(parent)
    if not (parent_dir / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Profile '{cfg['profile']}' is a subset of '{parent}', but {parent_dir / 'manifest.json'} "
            f"does not exist. Run: python -m yelp_regression.data --config configs/{parent}.yaml"
        )
    parent_manifest = read_json(parent_dir / "manifest.json")
    seed = cfg["data"]["split_seed"]
    splits = {}
    for s in SPLITS:
        parent_df = pd.read_parquet(parent_dir / f"{s}.parquet")
        sub = stratified_subset(parent_df, cfg["data"][f"{s}_size"], seed)
        sub.insert(0, "order", np.arange(len(sub)))
        splits[s] = sub
    extra = {"subset_of": {"profile": parent, "manifest_fingerprint": parent_manifest["manifest_fingerprint"]},
             "split_method": f"fixed stratified subset of each '{parent}' split",
             "raw_file": parent_manifest.get("raw_file"), "cleaning": parent_manifest.get("cleaning")}
    return splits, extra


def prepare_data(cfg: dict[str, Any], raw_path: str | Path | None = None, force: bool = False) -> Path:
    paths = resolve_paths(cfg, raw_path)
    out_dir = paths.processed_dir
    if (out_dir / "manifest.json").is_file() and not force:
        manifest = read_json(out_dir / "manifest.json")
        log.info("Processed data already exists at %s (fingerprint %s). Splits are immutable; "
                 "use --force to rebuild.", out_dir, manifest["manifest_fingerprint"][:12])
        verify_processed(cfg)
        return out_dir
    if force and out_dir.exists():
        log.warning("--force: rebuilding %s (existing runs referencing the old manifest become invalid)", out_dir)
        shutil.rmtree(out_dir)
    if cfg["data"].get("subset_of"):
        splits, extra = prepare_subset(cfg, paths)
    elif cfg["data"]["source"] == "kaggle":
        splits, extra = prepare_kaggle(cfg, paths)
    else:
        splits, extra = prepare_synthetic(cfg)
    for s in SPLITS:
        splits[s]["rating"] = splits[s]["rating"].astype(np.float32)
    manifest = _build_manifest(cfg, splits, extra)
    _write_splits(out_dir, splits, manifest)
    log.info("Wrote %s | counts=%s | fingerprint=%s", out_dir, manifest["counts"],
             manifest["manifest_fingerprint"][:12])
    return out_dir


# --------------------------------------------------------------------------- loading
def load_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve_paths(cfg).processed_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No processed data for profile '{cfg['profile']}' ({path}). "
            f"Run: python -m yelp_regression.data --config {cfg.get('_config_path', 'configs/<profile>.yaml')}"
        )
    return read_json(path)


def load_split(cfg: dict[str, Any], split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    manifest = load_manifest(cfg)
    df = pd.read_parquet(resolve_paths(cfg).processed_dir / f"{split}.parquet")
    df["rating"] = df["rating"].astype(np.float32)
    if len(df) != manifest["counts"][split]:
        raise ValueError(f"{split}.parquet has {len(df)} rows but manifest says {manifest['counts'][split]}")
    return df


def verify_processed(cfg: dict[str, Any]) -> dict[str, Any]:
    """Re-validate persisted splits against the manifest (fingerprints, leakage, schema)."""
    manifest = load_manifest(cfg)
    splits = {s: load_split(cfg, s) for s in SPLITS}
    validate_splits(splits, manifest["counts"])
    for s in SPLITS:
        if split_fingerprint(splits[s]) != manifest["split_fingerprints"][s]:
            raise ValueError(f"{s}.parquet does not match the manifest fingerprint (file modified?)")
    log.info("Verified processed data: %s", manifest["counts"])
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare immutable train/val/test splits for Yelp regression.")
    parser.add_argument("--config", required=True, help="Path to a profile YAML (configs/*.yaml)")
    parser.add_argument("--raw-path", default=None, help="Path to yelp_academic_dataset_review.json")
    parser.add_argument("--max-rows", type=int, default=None, help="Debug: only read the first N raw lines")
    parser.add_argument("--test-size", type=int, default=None, help="Override data.test_size")
    parser.add_argument("--force", action="store_true", help="Rebuild even if a manifest exists")
    parser.add_argument("--verify", action="store_true", help="Only verify existing processed data")
    args = parser.parse_args(argv)
    setup_logging()
    overrides: dict[str, Any] = {"data": {}}
    if args.max_rows is not None:
        overrides["data"]["max_rows"] = args.max_rows
    if args.test_size is not None:
        overrides["data"]["test_size"] = args.test_size
    cfg = load_config(args.config, overrides)
    if args.verify:
        verify_processed(cfg)
        return 0
    out = prepare_data(cfg, raw_path=args.raw_path, force=args.force)
    print(f"Processed data directory: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
