"""Aggregate real run artifacts into tables, figures and an error analysis.

Only runs whose test evaluation is COMPLETE and whose manifest fingerprint and metric
version match the current data are included in the comparison; everything else is listed
as NOT_RUN / excluded. Nothing is imputed.

Outputs ``results/<profile>/summary/``: ``metrics.csv``, ``metrics_by_experiment.csv``,
``efficiency.csv``, ``comparison.md``, ``error_*.csv`` and ``figures/*.png``.

Review text snippets are NOT exported unless ``--include-text-snippets`` is passed (Yelp
Dataset terms restrict redistribution of review text; keep such files private).

CLI::

    python -m yelp_regression.report --config configs/main.yaml
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import EXPERIMENTS, FOLLOWUP_SUITES, load_config, resolve_paths
from .data import load_manifest, load_split
from .metrics import METRIC_VERSION, regression_metrics
from .plotting import (LOSS_HATCH, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, model_color, plt,
                       save)
from .runs import list_runs, run_paths
from .utils import get_logger, now_iso, read_json, setup_logging

log = get_logger("report")

MODEL_LABELS = {"mean": "Mean (Dummy)", "ridge": "TF-IDF + Ridge", "bert": "BERT", "roberta": "RoBERTa",
                "distilbert": "DistilBERT"}
NEGATION_RE = re.compile(r"\b(?:not|no|never|nothing|nobody|none|neither|nor|without|hardly|barely)\b|n't\b", re.I)
CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|yet|except|despite|unfortunately)\b", re.I)


def _read(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.is_file() else None


def _label(row) -> str:
    base = MODEL_LABELS.get(row["model"], row["model"])
    if row.get("loss") == "smooth_l1":
        base += " (Smooth L1)"
    if row.get("head") == "linear":
        base += " + linear head"
    if row.get("n_seeds_in_report", 1) > 1:
        base += f" s{row['seed']}"
    return base


def collect(cfg: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    manifest = load_manifest(cfg)
    rows, notes = [], []
    for st in list_runs(cfg):
        rp = run_paths(cfg, st["run_id"])
        val = _read(rp.results / "val_metrics.json")
        test = _read(rp.results / "test_metrics.json")
        eff = _read(rp.results / "efficiency.json") or {}
        tr_eff, inf = eff.get("training", {}), eff.get("inference") or {}
        valid = (st.get("test_status") == "COMPLETE" and test is not None
                 and test.get("manifest_fingerprint") == manifest["manifest_fingerprint"]
                 and test.get("metric_version") == METRIC_VERSION)
        if st.get("test_status") == "COMPLETE" and not valid:
            notes.append(f"{st['run_id']} excluded: test artifacts do not match current manifest/metric version")
        row: dict[str, Any] = {
            "run_id": st["run_id"], "experiment_id": st.get("experiment_id"), "kind": st.get("kind"),
            "model": st.get("model_alias"), "loss": st.get("loss"), "seed": st.get("seed"),
            "head": st.get("head") or ("native" if st.get("kind") == "transformer" else None),
            "suite": EXPERIMENTS.get(st.get("experiment_id"), {}).get("suite"),
            "train_status": st.get("train_status"), "test_status": st.get("test_status") if valid else "NOT_RUN",
            "val_mae": val["raw"]["mae"] if val else None, "val_rmse": val["raw"]["rmse"] if val else None,
            "val_r2": val["raw"]["r2"] if val else None,
        }
        for k in ("mae", "rmse", "mse", "r2"):
            row[f"test_{k}"] = test["raw"][k] if valid else None
            row[f"test_clipped_{k}"] = test["clipped"][k] if valid else None
        row.update({
            "n_test": test["n_samples"] if valid else None,
            "test_out_of_range_rate": test["out_of_range_rate"] if valid else None,
            "test_spearman": test["spearman"] if valid else None,
            "train_seconds": tr_eff.get("train_seconds"), "train_device": tr_eff.get("gpu_name") or tr_eff.get("device"),
            # resumed runs: train_seconds only covers the segment after resuming (Trainer train_runtime)
            "train_resumed_from": (Path(st["resumed_from"]).name if st.get("resumed_from") else None),
            "precision": tr_eff.get("precision"), "total_params": tr_eff.get("total_params"),
            "trainable_params": tr_eff.get("trainable_params"),
            "model_size_bytes": tr_eff.get("best_model_size_bytes") or tr_eff.get("model_size_bytes"),
            "peak_gpu_memory_mb": tr_eff.get("peak_gpu_memory_mb"),
            "latency_b1_e2e_median_ms": (inf.get("latency_batch1_end_to_end") or {}).get("median_ms"),
            "latency_b1_e2e_p95_ms": (inf.get("latency_batch1_end_to_end") or {}).get("p95_ms"),
            "latency_b1_model_median_ms": (inf.get("latency_batch1_model_only") or {}).get("median_ms"),
            "throughput_samples_per_s": (inf.get("throughput_end_to_end") or {}).get("samples_per_second"),
            "inference_device": inf.get("device_name"),
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["experiment_id", "seed"]).reset_index(drop=True)
        seeds_per_exp = df.groupby("experiment_id")["seed"].transform("nunique")
        df["n_seeds_in_report"] = seeds_per_exp
        df["label"] = df.apply(_label, axis=1)
        df["followup"] = df["suite"].isin(list(FOLLOWUP_SUITES))
    return df, notes


def _fmt(v, digits=4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NOT_RUN"
    return f"{v:.{digits}f}"


def _fmt_time(sec) -> str:
    if sec is None or not np.isfinite(sec):
        return "N/A"
    return f"{sec:.1f} s" if sec < 120 else f"{sec / 60:.1f} min"


def _fmt_params(n) -> str:
    if n is None or not np.isfinite(n):
        return "N/A"
    return f"{n / 1e6:.1f} M" if n >= 1e5 else f"{int(n):,}"


def comparison_markdown(cfg, df: pd.DataFrame, tested: pd.DataFrame, manifest, notes, error_md: str) -> str:
    seeds = sorted(df["seed"].dropna().unique().astype(int).tolist()) if not df.empty else []
    lines = [
        f"# Results - profile `{cfg['profile']}`", "",
        f"_Generated {now_iso()} by `yelp_regression.report` from saved artifacts only._", "",
        f"- Data source: `{manifest['source']}`; split seed {manifest['split_seed']}; "
        f"counts train/val/test = {manifest['counts']['train']:,} / {manifest['counts']['val']:,} / "
        f"{manifest['counts']['test']:,}",
        f"- Manifest fingerprint: `{manifest['manifest_fingerprint'][:16]}`; test split fingerprint "
        f"`{manifest['split_fingerprints']['test'][:16]}`",
        f"- Training seeds: {seeds}",
        "- Metrics are on **raw** predictions (no rounding, no clipping) on the 1-5 scale unless stated. "
        "Checkpoints were selected by validation MAE only.", "",
    ]
    if cfg["profile"] != "main":
        lines += [f"> **Note:** profile `{cfg['profile']}` is not the main experiment; do not report these "
                  "numbers as final results.", ""]
    lines += ["## Test set (primary: MAE)", "",
              "| Experiment | Model | MAE | RMSE | MSE | R² | Train time | Latency b=1 (median, e2e) | Params |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    best = tested["test_mae"].min() if not tested.empty else None
    for _, r in df.iterrows():
        is_tested = r["test_status"] == "COMPLETE"
        mae = _fmt(r["test_mae"]) if is_tested else "NOT_RUN"
        if is_tested and best is not None and np.isclose(r["test_mae"], best):
            mae = f"**{mae}**"
        lat = r["latency_b1_e2e_median_ms"]
        lines.append(
            f"| {r['experiment_id']} | {r['label']} | {mae} | {_fmt(r['test_rmse']) if is_tested else 'NOT_RUN'} | "
            f"{_fmt(r['test_mse']) if is_tested else 'NOT_RUN'} | {_fmt(r['test_r2']) if is_tested else 'NOT_RUN'} | "
            f"{_fmt_time(r['train_seconds'])} | "
            f"{'N/A' if lat is None or not np.isfinite(lat) else f'{lat:.1f} ms'} | {_fmt_params(r['total_params'])} |")
    if not tested.empty:
        lines += ["", f"Test size n = {int(tested['n_test'].iloc[0]):,}. Bold = lowest test MAE among completed, "
                  "valid runs (descriptive; no significance test).", ""]
        lines += ["### Clipped predictions (clip to [1, 5]) - reported separately", "",
                  "| Experiment | Model | MAE (clipped) | RMSE (clipped) | R² (clipped) | Raw out-of-range rate |",
                  "|---|---|---:|---:|---:|---:|"]
        for _, r in tested.iterrows():
            lines.append(f"| {r['experiment_id']} | {r['label']} | {_fmt(r['test_clipped_mae'])} | "
                         f"{_fmt(r['test_clipped_rmse'])} | {_fmt(r['test_clipped_r2'])} | "
                         f"{_fmt(r['test_out_of_range_rate'], 3)} |")
    lines += ["", "## Validation (used for model selection)", "",
              "| Experiment | Model | Val MAE | Val RMSE | Val R² | Train status |", "|---|---|---:|---:|---:|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['experiment_id']} | {r['label']} | {_fmt(r['val_mae'])} | {_fmt(r['val_rmse'])} | "
                     f"{_fmt(r['val_r2'])} | {r['train_status']} |")
    devices = sorted({str(d) for d in df["train_device"].dropna()} | {str(d) for d in df["inference_device"].dropna()})
    lines += ["", "## Efficiency notes", "",
              f"- Devices seen: {', '.join(devices) if devices else 'N/A'}. Baselines run on CPU and Transformers on GPU "
              "when available: latencies across different devices are **not** like-for-like.",
              "- Latency = batch size 1, end-to-end (tokenisation/vectorisation + forward + host copy), median over "
              "validation texts after warm-up; see `efficiency.csv` for p95, model-only latency and throughput.", ""]
    if (df["n_seeds_in_report"] > 1).any():
        lines += ["- Multiple seeds: see `metrics_by_experiment.csv` for mean ± std (seed variation on a fixed "
                  "split, not cross-validation).", ""]
    if notes:
        lines += ["## Excluded runs", ""] + [f"- {n}" for n in notes] + [""]
    lines += [error_md]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- figures
def fig_training_curves(cfg, df: pd.DataFrame, out: Path) -> None:
    tr = df[df["kind"] == "transformer"]
    curves = []
    for _, r in tr.iterrows():
        p = run_paths(cfg, r["run_id"]).results / "train_history.csv"
        if p.is_file():
            h = pd.read_csv(p)
            if not h.empty:
                curves.append((r, h))
    if not curves:
        return
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    losses = [lo for lo in ("mse", "smooth_l1") if any(r["loss"] == lo for r, _ in curves)]
    names = {"mse": "MSE", "smooth_l1": "Smooth L1"}
    fig, axes = plt.subplots(1, len(losses) + 1, figsize=(5.2 * (len(losses) + 1), 4.2))
    # Loss panels: one per objective (MSE and Smooth L1 are on different scales, never share an axis).
    for ax, lo in zip(axes, losses):
        for r, h in curves:
            if r["loss"] != lo:
                continue
            c = model_color(r["model"])
            ax.plot(h["epoch"], h["val_loss"], color=c, marker="o")
            if h["train_loss_mean_logged"].notna().any():
                ax.plot(h["epoch"], h["train_loss_mean_logged"], color=c, alpha=0.4, marker="s", markersize=4)
        ax.set_title(f"{names[lo]} loss: train vs validation")
        ax.set_ylabel(f"{names[lo]} loss")
    # Validation MAE panel: comparable across all runs.
    ax = axes[-1]
    for r, h in curves:
        c, ls = model_color(r["model"]), "--" if r["loss"] == "smooth_l1" else "-"
        ax.plot(h["epoch"], h["val_mae"], color=c, linestyle=ls, marker="o")
        best = h.loc[h["val_mae"].idxmin()]
        ax.scatter([best["epoch"]], [best["val_mae"]], s=90, facecolors="none", edgecolors=c, linewidths=1.5,
                   zorder=4)
    ax.set_title("Validation MAE (ring = selected checkpoint)")
    ax.set_ylabel("MAE (stars)")
    for a in axes:
        a.set_xlabel("Epoch")
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    models = list(dict.fromkeys(r["model"] for r, _ in curves))
    handles = [Line2D([], [], color=model_color(m), marker="o", label=MODEL_LABELS.get(m, m)) for m in models]
    handles += [Line2D([], [], color=TEXT_SECONDARY, marker="o", label="validation"),
                Line2D([], [], color=TEXT_SECONDARY, alpha=0.4, marker="s", markersize=4, label="train (mean logged)"),
                Line2D([], [], color=TEXT_SECONDARY, linestyle="-", label="MSE (MAE panel)"),
                Line2D([], [], color=TEXT_SECONDARY, linestyle="--", label="Smooth L1 (MAE panel)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, -0.06))
    save(fig, out / "training_curves.png")


def fig_bar_metrics(tested: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, metric, title in [(axes[0], "test_mae", "Test MAE (lower is better)"),
                              (axes[1], "test_rmse", "Test RMSE (lower is better)")]:
        bars = ax.bar(range(len(tested)), tested[metric], color=[model_color(m) for m in tested["model"]],
                      hatch=None, edgecolor="white", linewidth=2)
        for b, loss in zip(bars, tested["loss"]):
            if LOSS_HATCH.get(loss):
                b.set_hatch(LOSS_HATCH[loss])
        ax.bar_label(bars, fmt="%.3f", fontsize=8, color=TEXT_PRIMARY, padding=2)
        ax.set_xticks(range(len(tested)), tested["label"], rotation=25, ha="right")
        ax.set_ylabel("Stars")
        ax.set_title(title)
        ax.set_ylim(0, tested[metric].max() * 1.18)
    save(fig, out / "test_mae_rmse.png")


def _grid(n: int):
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def fig_predictions(cfg, tested: pd.DataFrame, out: Path, seed: int) -> None:
    preds = {r["run_id"]: pd.read_csv(run_paths(cfg, r["run_id"]).results / "test_predictions.csv")
             for _, r in tested.iterrows()}
    rng = np.random.default_rng(seed)
    fig, axes = _grid(len(tested))
    for ax, (_, r) in zip(axes, tested.iterrows()):
        p = preds[r["run_id"]]
        jitter = rng.uniform(-0.18, 0.18, len(p))  # display only; never used in metrics
        ax.scatter(p["y_true"] + jitter, p["y_pred_raw"], s=6, alpha=0.25, color=model_color(r["model"]),
                   linewidths=0)
        ax.plot([0.5, 5.5], [0.5, 5.5], color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax.set_xlim(0.5, 5.5)
        ax.set_title(f"{r['label']} (MAE {r['test_mae']:.3f})", fontsize=10)
        ax.set_xlabel("Actual stars (jittered for display)")
        ax.set_ylabel("Predicted (raw)")
    fig.suptitle("Actual vs predicted on test (dashed: y = x)", color=TEXT_PRIMARY)
    save(fig, out / "actual_vs_predicted.png")

    fig, axes = _grid(len(tested))
    for ax, (_, r) in zip(axes, tested.iterrows()):
        res = preds[r["run_id"]]["residual"]
        ax.hist(res, bins=np.linspace(-4, 4, 41), color=model_color(r["model"]), edgecolor="white", linewidth=0.5)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
        ax.set_title(f"{r['label']} (mean {res.mean():+.3f})", fontsize=10)
        ax.set_xlabel("Residual = predicted - actual")
        ax.set_ylabel("Reviews")
    fig.suptitle("Residual distribution on test", color=TEXT_PRIMARY)
    save(fig, out / "residual_hist.png")

    rows = []
    for _, r in tested.iterrows():
        tm = read_json(run_paths(cfg, r["run_id"]).results / "test_metrics.json")
        for b in tm["by_rating"]:
            rows.append({"run_id": r["run_id"], "label": r["label"], "model": r["model"], **b})
    by = pd.DataFrame(rows)
    by.to_csv(out.parent / "mae_by_rating.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / max(1, len(tested))
    for i, (_, r) in enumerate(tested.iterrows()):
        sub = by[by["run_id"] == r["run_id"]].sort_values("rating")
        ax.bar(sub["rating"] + (i - (len(tested) - 1) / 2) * width, sub["mae"], width * 0.92,
                      color=model_color(r["model"]), label=r["label"], hatch=LOSS_HATCH.get(r["loss"]),
                      edgecolor="white", linewidth=1)
    ax.set_xticks([1, 2, 3, 4, 5], [f"{k} star" for k in range(1, 6)])
    ax.set_ylabel("MAE (stars)")
    ax.set_title("Test MAE by true rating")
    ax.legend(ncol=min(4, len(tested)), fontsize=8)
    save(fig, out / "mae_by_rating.png")


def fig_efficiency(tested: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    any_point = False
    for ax, col, xlabel, logx in [(axes[0], "latency_b1_e2e_median_ms", "Latency, batch 1, end-to-end (ms, median)", True),
                                  (axes[1], "total_params", "Parameters", True)]:
        sub = tested[tested[col].notna()]
        for _, r in sub.iterrows():
            any_point = True
            ax.scatter(r[col], r["test_mae"], s=70, color=model_color(r["model"]), edgecolors="white", linewidths=2,
                       zorder=3)
            ax.annotate(r["label"], (r[col], r["test_mae"]), textcoords="offset points", xytext=(6, 4), fontsize=8,
                        color=TEXT_PRIMARY)
        if logx and not sub.empty:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test MAE (stars)")
    axes[0].set_title("Accuracy vs latency (devices may differ)")
    axes[1].set_title("Accuracy vs model size")
    if any_point:
        save(fig, out / "efficiency_tradeoff.png")
    else:
        plt.close(fig)


# --------------------------------------------------------------------------- error analysis
def _load_run_tokenizer(cfg, chosen, rp):
    """Tokenizer of the analysed run: the saved best_model if present, else the same Hub/cached tokenizer."""
    from transformers import AutoTokenizer

    if (rp.best_model / "config.json").is_file():
        return AutoTokenizer.from_pretrained(rp.best_model), "best_model"
    if chosen["kind"] != "transformer":
        return None, None
    from .config import resolve_model_id
    from .runs import read_status

    st = read_status(rp) or {}
    model_id = st.get("model_id") or resolve_model_id(cfg, chosen["model"])
    try:
        return AutoTokenizer.from_pretrained(model_id, revision=st.get("model_revision")), f"hub:{model_id}"
    except Exception as exc:  # noqa: BLE001 - offline and not cached
        log.warning("Tokenizer for %s unavailable (%s); truncation flag NOT_RUN", chosen["run_id"], exc)
        return None, None


def error_analysis(cfg, df: pd.DataFrame, tested: pd.DataFrame, out_dir: Path, include_text: bool) -> str:
    cands = tested[tested["kind"] == "transformer"]
    if cands.empty:
        cands = tested
    if cands.empty:
        return "## Error analysis\n\nNOT_RUN (no tested runs).\n"
    chosen = cands.sort_values("val_mae").iloc[0]  # chosen by VALIDATION MAE, not by test
    rp = run_paths(cfg, chosen["run_id"])
    preds = pd.read_csv(rp.results / "test_predictions.csv")
    test = load_split(cfg, "test")[["sample_id", "text"]]
    m = preds.merge(test, on="sample_id", how="left", validate="one_to_one")
    m["abs_error"] = m["residual"].abs()
    m["n_words"] = m["text"].str.split().str.len()
    max_len = cfg["training"]["max_length"]
    tok, tok_source = _load_run_tokenizer(cfg, chosen, rp)
    if tok is not None:
        from transformers import logging as hf_logging

        hf_logging.set_verbosity_error()
        m["n_tokens"] = [len(x) for x in tok(m["text"].tolist(), truncation=False)["input_ids"]]
        m["truncated"] = m["n_tokens"] > max_len
    else:  # unknown, never silently "not truncated"
        m["n_tokens"] = np.nan
        m["truncated"] = pd.NA
    m["has_negation"] = m["text"].str.contains(NEGATION_RE)
    m["has_contrast"] = m["text"].str.contains(CONTRAST_RE)
    m["middle_rating"] = m["y_true"].between(2, 4)
    flags = []
    for flag in ("truncated", "has_negation", "has_contrast", "middle_rating"):
        if m[flag].isna().all():
            flags.append({"flag": flag, "n_with": None, "mae_with": None, "n_without": None, "mae_without": None,
                          "note": "NOT_RUN: tokenizer unavailable"})
            continue
        w, wo = m[m[flag].astype(bool)], m[~m[flag].astype(bool)]
        flags.append({"flag": flag, "n_with": len(w), "mae_with": w["abs_error"].mean() if len(w) else None,
                      "n_without": len(wo), "mae_without": wo["abs_error"].mean() if len(wo) else None})
    flags_df = pd.DataFrame(flags)
    flags_df.to_csv(out_dir / "error_flags_summary.csv", index=False)
    cols = ["sample_id", "y_true", "y_pred_raw", "residual", "abs_error", "n_words", "n_tokens", "truncated",
            "has_negation", "has_contrast"]
    if include_text:
        m["text_snippet"] = m["text"].str.slice(0, 300)
        cols.append("text_snippet")
    m.sort_values("abs_error", ascending=False).head(50)[cols].to_csv(out_dir / "error_top50.csv", index=False)
    rng = np.random.default_rng(cfg["seed"])
    reps = []
    for rating, g in m.groupby("y_true"):
        reps.append(g.loc[rng.choice(g.index, size=min(3, len(g)), replace=False), cols])
    pd.concat(reps).to_csv(out_dir / "error_examples_by_rating.csv", index=False)
    lines = ["## Error analysis", "",
             f"Run analysed: `{chosen['run_id']}` ({chosen['label']}), chosen by **lowest validation MAE** among "
             "tested Transformer runs. Heuristic flags are regex/length based; differences below are descriptive "
             "and only suggest *possible explanations*, not causes.", "",
             "| Flag | n with | MAE with | n without | MAE without |", "|---|---:|---:|---:|---:|"]
    for f in flags:
        if f["n_with"] is None:
            lines.append(f"| {f['flag']} | NOT_RUN | NOT_RUN | NOT_RUN | NOT_RUN |")
            continue
        lines.append(f"| {f['flag']} | {f['n_with']:,} | {_fmt(f['mae_with'])} | {f['n_without']:,} | "
                     f"{_fmt(f['mae_without'])} |")
    tok_note = f" Token counts from tokenizer `{tok_source}`." if tok_source else " Tokenizer unavailable."
    lines += ["", f"- `truncated`: review longer than max_length = {max_len} tokens (text beyond it is unseen).{tok_note}",
              "- `has_negation` / `has_contrast`: negation words or contrastive connectors (possible mixed sentiment).",
              "- `middle_rating`: true rating 2-4 (labels are subjective; regression tends toward the mean).",
              "- Largest errors: `error_top50.csv`; seeded examples per rating: `error_examples_by_rating.csv`"
              + ("" if include_text else " (no review text exported; rerun with --include-text-snippets locally)."), ""]
    return "\n".join(lines)


def followup_head_section(cfg, all_runs: pd.DataFrame, out: Path, figs: Path) -> str:
    """Native head (E03-E05) vs uniform linear head (E09-E11), MSE, same seed, same split."""
    fol = all_runs[all_runs["suite"] == "linear_head"]
    if fol.empty:
        return ""
    lines = ["", "## Follow-up (exploratory): uniform linear regression head", "",
             f"> {FOLLOWUP_SUITES['linear_head']} It is locked in its own `PROTOCOL_LOCK_linear_head.json`; the "
             "main tables above are unchanged.", "",
             "Head per encoder: **native** = Hugging Face default (BERT: pooler + dropout + Linear; RoBERTa: "
             "dense + tanh + dropout + Linear; DistilBERT: dense + ReLU + dropout + Linear). **linear** = first-token "
             "hidden state -> Dropout(0.1) -> Linear(hidden, 1), identical for all encoders. MSE loss, seed "
             "and all other settings identical.", ""]
    rows = []
    for model in ("bert", "roberta", "distilbert"):
        for head in ("native", "linear"):
            m = all_runs[(all_runs["model"] == model) & (all_runs["loss"] == "mse") & (all_runs["head"] == head)]
            for _, r in m.iterrows():
                rows.append({"model": model, "head": head, "experiment_id": r["experiment_id"], "seed": r["seed"],
                             "run_id": r["run_id"], "val_mae": r["val_mae"],
                             "test_mae": r["test_mae"] if r["test_status"] == "COMPLETE" else None,
                             "test_rmse": r["test_rmse"] if r["test_status"] == "COMPLETE" else None,
                             "test_r2": r["test_r2"] if r["test_status"] == "COMPLETE" else None,
                             "total_params": r["total_params"], "train_seconds": r["train_seconds"],
                             "train_resumed_from": r["train_resumed_from"], "train_device": r["train_device"],
                             "latency_ms": r["latency_b1_e2e_median_ms"], "inference_device": r["inference_device"]})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "head_comparison.csv", index=False)
    lines += ["| Encoder | Head | Exp | Val MAE | Test MAE | Test RMSE | Test R² | Params | Train time | Train GPU* |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    resumed = []
    for _, r in comp.iterrows():
        t = _fmt_time(r["train_seconds"])
        if pd.notna(r["train_resumed_from"]):
            resumed.append(f"{r['experiment_id']} (from `{r['train_resumed_from']}`)")
            t += " †"
        lines.append(f"| {MODEL_LABELS.get(r['model'], r['model'])} | {r['head']} | {r['experiment_id']} | "
                     f"{_fmt(r['val_mae'])} | {_fmt(r['test_mae'])} | {_fmt(r['test_rmse'])} | {_fmt(r['test_r2'])} | "
                     f"{_fmt_params(r['total_params'])} | {t} | {r['train_device'] or 'NOT_RUN'} |")
    lines += ["", "\\* GPU of the last training segment. Training time and latency are only comparable between runs on "
              "the same GPU; `head_comparison.csv` lists the training and inference GPU of each run."]
    if resumed:
        lines += ["", "† Resumed after a Colab interruption: " + ", ".join(resumed) + ". The time covers only the "
                  "segment after resuming (earlier epochs ran in a previous session), so it is not comparable."]
    lines += ["", "Difference linear - native (negative = linear head better):", "",
              "| Encoder | Δ Val MAE | Δ Test MAE |", "|---|---:|---:|"]
    for model in ("bert", "roberta", "distilbert"):
        sub = comp[comp["model"] == model].groupby("head")[["val_mae", "test_mae"]].mean()
        if {"native", "linear"} <= set(sub.index):
            dv = sub.loc["linear", "val_mae"] - sub.loc["native", "val_mae"]
            dt = sub.loc["linear", "test_mae"] - sub.loc["native", "test_mae"] \
                if pd.notna(sub.loc["linear", "test_mae"]) and pd.notna(sub.loc["native", "test_mae"]) else None
            lines.append(f"| {MODEL_LABELS[model]} | {dv:+.4f} | {'NOT_RUN' if dt is None else f'{dt:+.4f}'} |")
    lin = comp[comp["head"] == "linear"].groupby("model")[["val_mae", "test_mae"]].mean()
    if {"roberta", "distilbert"} <= set(lin.index):
        r_, d_ = lin.loc["roberta"], lin.loc["distilbert"]
        tdiff = (r_["test_mae"] - d_["test_mae"]) if pd.notna(r_["test_mae"]) and pd.notna(d_["test_mae"]) else None
        lines += ["", f"RoBERTa vs DistilBERT with the identical linear head: Δ val MAE (RoBERTa - DistilBERT) = "
                  f"{r_['val_mae'] - d_['val_mae']:+.4f}; Δ test MAE = "
                  f"{'NOT_RUN' if tdiff is None else f'{tdiff:+.4f}'} (single seed; descriptive only)."]
    # figure: native vs linear per encoder, validation and test MAE (same unit -> one axis per panel)
    plot = comp.groupby(["model", "head"])[["val_mae", "test_mae"]].mean().reset_index()
    models = [m for m in ("bert", "roberta", "distilbert") if m in set(plot["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric, title in [(axes[0], "val_mae", "Validation MAE"), (axes[1], "test_mae", "Test MAE")]:
        for j, head in enumerate(("native", "linear")):
            vals = [plot[(plot["model"] == m) & (plot["head"] == head)][metric].mean() for m in models]
            xs = np.arange(len(models)) + (j - 0.5) * 0.38
            bars = ax.bar(xs, [0 if pd.isna(v) else v for v in vals], 0.36,
                          color=[model_color(m) for m in models], edgecolor="white", linewidth=2,
                          hatch=None if head == "native" else "..", label=f"{head} head")
            ax.bar_label(bars, labels=["NOT_RUN" if pd.isna(v) else f"{v:.3f}" for v in vals], fontsize=8,
                         color=TEXT_PRIMARY, padding=2)
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
        ax.set_title(f"{title}: native vs linear head (MSE)")
        ax.set_ylabel("MAE (stars)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="#666666", label="native head"),
                            Patch(facecolor="#666666", hatch="..", edgecolor="white", label="linear head (dotted)")],
                   loc="lower right", handleheight=1.6, handlelength=2.4)
    ymax = np.nanmax(plot[["val_mae", "test_mae"]].to_numpy(dtype=float))
    axes[0].set_ylim(0, ymax * 1.15)
    save(fig, figs / "head_comparison.png")
    lines += ["", "Figure: `figures/head_comparison.png`; data: `head_comparison.csv`.", ""]
    return "\n".join(lines) + "\n"


def build_report(cfg: dict[str, Any], include_text_snippets: bool = False) -> Path:
    apply_style()
    manifest = load_manifest(cfg)
    out = resolve_paths(cfg).results_dir / "summary"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    df, notes = collect(cfg)
    if df.empty:
        raise RuntimeError(f"No runs found for profile '{cfg['profile']}'")
    df.to_csv(out / "metrics.csv", index=False)
    all_runs = df
    df = all_runs[~all_runs["followup"]].reset_index(drop=True)  # pre-registered runs only (E01-E08)
    eff_cols = ["run_id", "experiment_id", "label", "train_seconds", "train_resumed_from", "train_device", "precision",
                "peak_gpu_memory_mb",
                "total_params", "trainable_params", "model_size_bytes", "latency_b1_e2e_median_ms",
                "latency_b1_e2e_p95_ms", "latency_b1_model_median_ms", "throughput_samples_per_s", "inference_device"]
    all_runs[eff_cols].to_csv(out / "efficiency.csv", index=False)
    tested = df[df["test_status"] == "COMPLETE"].copy()
    if not tested.empty:
        agg = tested.groupby(["experiment_id", "model", "loss"], dropna=False).agg(
            n_seeds=("seed", "nunique"), test_mae_mean=("test_mae", "mean"), test_mae_std=("test_mae", "std"),
            test_rmse_mean=("test_rmse", "mean"), test_rmse_std=("test_rmse", "std"),
            test_r2_mean=("test_r2", "mean"), test_r2_std=("test_r2", "std"),
            val_mae_mean=("val_mae", "mean")).reset_index()
        agg.to_csv(out / "metrics_by_experiment.csv", index=False)
        # consistency: recompute from predictions
        for _, r in tested.iterrows():
            p = pd.read_csv(run_paths(cfg, r["run_id"]).results / "test_predictions.csv")
            again = regression_metrics(p["y_true"], p["y_pred_raw"])
            if abs(again["mae"] - r["test_mae"]) > 1e-5:
                raise RuntimeError(f"{r['run_id']}: test_metrics.json disagrees with test_predictions.csv")
        fig_bar_metrics(tested, figs)
        fig_predictions(cfg, tested, figs, cfg["seed"])
        fig_efficiency(tested, figs)
    fig_training_curves(cfg, df, figs)
    error_md = error_analysis(cfg, df, tested, out, include_text_snippets)
    followup_md = followup_head_section(cfg, all_runs, out, figs)
    (out / "comparison.md").write_text(comparison_markdown(cfg, df, tested, manifest, notes, error_md)
                                       + followup_md, encoding="utf-8")
    log.info("Report written to %s (%d runs, %d tested)", out, len(all_runs),
             int((all_runs["test_status"] == "COMPLETE").sum()))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate run artifacts into tables and figures.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--include-text-snippets", action="store_true",
                        help="Export up to 300 chars of review text in error CSVs (keep private)")
    args = parser.parse_args(argv)
    setup_logging()
    out = build_report(load_config(args.config), args.include_text_snippets)
    print(f"Summary directory: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
