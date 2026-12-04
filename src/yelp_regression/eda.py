"""Exploratory data analysis on the training split (val/test: distribution sanity checks only).

Outputs to ``results/<profile>/eda/``: rating distribution, character/word length
statistics, token lengths per tokenizer with truncation rates at 128/256/512, length by
rating, and the data-quality report from cleaning. Each PNG has a matching CSV.

CLI::

    python -m yelp_regression.eda --config configs/main.yaml [--skip-tokenizers]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MODEL_ALIASES, load_config, resolve_model_id, resolve_paths
from .data import SPLITS, VALID_RATINGS, load_manifest, load_split
from .plotting import RATING_COLORS, TEXT_SECONDARY, apply_style, model_color, plt, save
from .utils import get_logger, now_iso, setup_logging, write_json

log = get_logger("eda")
TRUNCATION_LENGTHS = (128, 256, 512)


def _describe(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(values.mean()), "std": float(values.std()), "min": int(values.min()),
            "p25": float(np.percentile(values, 25)), "median": float(np.median(values)),
            "p75": float(np.percentile(values, 75)), "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
            "max": int(values.max())}


def rating_distribution(splits: dict[str, pd.DataFrame], out: Path) -> pd.DataFrame:
    rows = []
    for s in SPLITS:
        vc = splits[s]["rating"].value_counts().reindex(VALID_RATINGS, fill_value=0)
        for r, c in vc.items():
            rows.append({"split": s, "rating": int(r), "count": int(c), "share": float(c / len(splits[s]))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "rating_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.26
    x = np.arange(5)
    split_colors = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}  # categorical slots 1-3
    for i, s in enumerate(SPLITS):
        share = df[df["split"] == s]["share"].to_numpy()
        bars = ax.bar(x + (i - 1) * width, share * 100, width - 0.02, label=f"{s} (n={len(splits[s]):,})",
                      color=split_colors[s])
        if s == "train":
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=TEXT_SECONDARY, padding=2)
    ax.set_xticks(x, [f"{r} star" for r in range(1, 6)])
    ax.set_ylabel("Share of reviews (%)")
    ax.set_title("Rating distribution by split (stratified)")
    ax.legend(loc="upper left")
    save(fig, out / "rating_distribution.png")
    return df


def length_stats(train: pd.DataFrame, out: Path) -> pd.DataFrame:
    chars = train["text"].str.len().to_numpy()
    words = train["text"].str.split().str.len().to_numpy()
    rows = [{"measure": "chars", "rating": "all", **_describe(chars)},
            {"measure": "words", "rating": "all", **_describe(words)}]
    for r in VALID_RATINGS:
        m = train["rating"].to_numpy() == r
        if m.any():
            rows.append({"measure": "words", "rating": int(r), **_describe(words[m])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "length_stats.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    clip = np.percentile(words, 99)
    ax.hist(np.minimum(words, clip), bins=60, color=RATING_COLORS[2], edgecolor="white", linewidth=0.5)
    ax.axvline(np.median(words), color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.text(np.median(words), ax.get_ylim()[1] * 0.95, f" median {np.median(words):.0f} words",
            color=TEXT_SECONDARY, fontsize=9, va="top")
    ax.set_xlabel("Words per review (clipped at the 99th percentile)")
    ax.set_ylabel("Reviews")
    ax.set_title("Review length (train)")
    save(fig, out / "length_hist_words.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    data = [words[train["rating"].to_numpy() == r] for r in VALID_RATINGS]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], RATING_COLORS):
        patch.set_facecolor(c)
        patch.set_edgecolor("white")
    for med in bp["medians"]:
        med.set_color("#191919")
    ax.set_xticks(range(1, 6), [f"{r} star" for r in range(1, 6)])
    ax.set_ylabel("Words per review (outliers hidden)")
    ax.set_title("Review length by rating (train)")
    save(fig, out / "length_boxplot_by_rating.png")
    return df


def token_lengths(cfg: dict[str, Any], train: pd.DataFrame, models: list[str], out: Path) -> pd.DataFrame:
    from transformers import logging as hf_logging

    from .modeling import load_tokenizer

    hf_logging.set_verbosity_error()
    texts = train["text"].tolist()
    rows, lengths_by_model = [], {}
    for alias in models:
        model_id = resolve_model_id(cfg, alias)
        try:
            tok = load_tokenizer(model_id)
        except Exception as exc:  # noqa: BLE001 - offline / gated
            log.warning("Skipping tokenizer %s (%s): %s", alias, model_id, exc)
            rows.append({"model": alias, "model_id": model_id, "status": f"NOT_RUN: {type(exc).__name__}"})
            continue
        lens = np.array([len(ids) for ids in tok(texts, truncation=False, add_special_tokens=True)["input_ids"]])
        lengths_by_model[alias] = lens
        row = {"model": alias, "model_id": model_id, "status": "OK", **_describe(lens)}
        for L in TRUNCATION_LENGTHS:
            row[f"truncated_at_{L}"] = float(np.mean(lens > L))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "token_lengths.csv", index=False)
    if lengths_by_model:
        fig, ax = plt.subplots(figsize=(7, 4))
        upper = 600
        bins = np.linspace(0, upper, 61)
        for alias, lens in lengths_by_model.items():
            ax.hist(np.minimum(lens, upper), bins=bins, histtype="step", linewidth=2, color=model_color(alias),
                    label=f"{alias} (median {np.median(lens):.0f})")
        for L in (128, 256):
            ax.axvline(L, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            ax.text(L, ax.get_ylim()[1] * 0.97, f" {L}", color=TEXT_SECONDARY, fontsize=9, va="top")
        ax.set_xlabel(f"Tokens per review incl. special tokens (values > {upper} shown at {upper})")
        ax.set_ylabel("Reviews")
        ax.set_title("Token length per tokenizer (train)")
        ax.legend(loc="upper right")
        save(fig, out / "token_length_hist.png")
    return df


def data_quality(manifest: dict[str, Any], out: Path) -> pd.DataFrame:
    c = manifest.get("cleaning") or {}
    rows = [{"item": f"dropped: {k}", "count": v} for k, v in (c.get("dropped_by_reason") or {}).items()]
    for key in ("n_lines_read", "valid_rows", "rows_before_dedupe", "duplicate_groups", "conflicting_groups",
                "rows_dropped_conflicting_labels", "rows_dropped_exact_duplicates", "rows_after_dedupe"):
        if key in c:
            rows.append({"item": key, "count": c[key]})
    for pair, ov in manifest["overlap_check"].items():
        rows.append({"item": f"text_hash_overlap {pair}", "count": ov["text_hash_overlap"]})
        rows.append({"item": f"sample_id_overlap {pair}", "count": ov["sample_id_overlap"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "data_quality.csv", index=False)
    return df


def run_eda(cfg: dict[str, Any], models: list[str] | None = None, skip_tokenizers: bool = False) -> Path:
    apply_style()
    out = resolve_paths(cfg).results_dir / "eda"
    out.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(cfg)
    splits = {s: load_split(cfg, s) for s in SPLITS}
    train = splits["train"]
    rating_distribution(splits, out)
    lengths = length_stats(train, out)
    data_quality(manifest, out)
    summary: dict[str, Any] = {"created_at": now_iso(), "profile": cfg["profile"],
                               "manifest_fingerprint": manifest["manifest_fingerprint"], "counts": manifest["counts"],
                               "scope": "statistics computed on train; val/test only for distribution checks",
                               "words_median_train": float(lengths.query("measure == 'words' and rating == 'all'")["median"].iloc[0])}
    if skip_tokenizers:
        summary["token_lengths"] = "NOT_RUN (--skip-tokenizers)"
    else:
        tl = token_lengths(cfg, train, models or list(MODEL_ALIASES), out)
        ok = tl[tl["status"] == "OK"] if "status" in tl else tl
        summary["truncation"] = {r["model"]: {f"at_{L}": r[f"truncated_at_{L}"] for L in TRUNCATION_LENGTHS}
                                 for r in ok.to_dict("records")}
        summary["configured_max_length"] = cfg["training"]["max_length"]
    write_json(out / "eda_summary.json", summary)
    log.info("EDA written to %s", out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EDA for the prepared splits (train-focused).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="+", default=None, help="Tokenizers to profile (default: all three)")
    parser.add_argument("--skip-tokenizers", action="store_true", help="Skip token-length analysis (offline)")
    args = parser.parse_args(argv)
    setup_logging()
    out = run_eda(load_config(args.config), args.models, args.skip_tokenizers)
    print(f"EDA directory: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
