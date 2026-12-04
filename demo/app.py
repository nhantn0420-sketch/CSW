"""Minimal local Gradio demo: English review -> predicted 1-5 star score.

* Lists only runs that have a saved artifact (best_model/ or baseline.joblib).
* Default model = lowest *validation* MAE (never chosen by test results).
* Inference only: no fine-tuning, no external LLM calls, no mock outputs.
* Runs on 127.0.0.1 without a public share link unless --share is passed.

Usage::

    python demo/app.py --profile main [--port 7860] [--device auto]
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YELP_PROJECT_ROOT", str(ROOT))
if str(ROOT / "src") not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from yelp_regression.config import EXPERIMENTS, FOLLOWUP_SUITES, load_config  # noqa: E402
from yelp_regression.inference import load_predictor, predict_one  # noqa: E402
from yelp_regression.runs import list_runs, run_paths  # noqa: E402
from yelp_regression.utils import read_json  # noqa: E402

LABELS = {"mean": "Mean baseline", "ridge": "TF-IDF + Ridge", "bert": "BERT", "roberta": "RoBERTa",
          "distilbert": "DistilBERT"}


def available_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Completed runs with an artifact on disk: pre-registered runs (E01-E08) first, then exploratory
    follow-up runs; each group sorted by validation MAE (best first)."""
    out = []
    for st in list_runs(cfg):
        if st.get("train_status") != "COMPLETE":
            continue
        rp = run_paths(cfg, st["run_id"])
        has_artifact = (rp.best_model / "config.json").is_file() or rp.baseline_model.is_file()
        val_path = rp.results / "val_metrics.json"
        if not has_artifact or not val_path.is_file():
            continue
        val_mae = read_json(val_path)["raw"]["mae"]
        name = LABELS.get(st.get("model_alias"), st.get("model_alias"))
        if st.get("loss") == "smooth_l1":
            name += " (Smooth L1)"
        if st.get("head") == "linear":
            name += " + linear head"
        followup = EXPERIMENTS.get(st.get("experiment_id"), {}).get("suite") in FOLLOWUP_SUITES
        if followup:
            name += " [follow-up]"
        out.append({"key": f"{name} | val MAE {val_mae:.3f} | {st['run_id']}", "run_id": st["run_id"],
                    "val_mae": val_mae, "artifact_dir": rp.artifacts, "followup": followup})
    return sorted(out, key=lambda m: (m["followup"], m["val_mae"]))


def build_app(cfg: dict[str, Any], device: str = "auto"):
    import gradio as gr

    models = available_models(cfg)
    by_key = {m["key"]: m for m in models}

    @lru_cache(maxsize=2)  # bounded cache: at most two models resident at once
    def get_predictor(key: str):
        return load_predictor(by_key[key]["artifact_dir"], device=device)

    def predict(text: str, key: str):
        if not models:
            raise gr.Error(f"No trained checkpoints found for profile '{cfg['profile']}'. Train a run first.")
        if key not in by_key:
            raise gr.Error("Please select a model.")
        if not text or not text.strip():
            raise gr.Error("Input text is empty. Please enter an English review.")
        try:
            res = predict_one(get_predictor(key), text)
        except FileNotFoundError as exc:
            raise gr.Error(f"Checkpoint missing: {exc}") from exc
        stars = res["clipped"]
        return f"{stars:.2f} / 5", f"{res['raw']:.4f}", "★" * int(round(stars)) + "☆" * (5 - int(round(stars)))

    with gr.Blocks(title="Yelp review score regression") as app:
        gr.Markdown(f"## Yelp review score regression\nProfile `{cfg['profile']}` · predicts a continuous "
                    "1-5 score. The displayed score is clipped to [1, 5]; the raw model output is shown separately.")
        if not models:
            gr.Markdown(f"**No trained checkpoints found** under `artifacts/{cfg['profile']}`. Train a run first.")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="English review", lines=6,
                                  placeholder="e.g. The pasta was great but the service was painfully slow.")
                choice = gr.Dropdown(choices=list(by_key), value=models[0]["key"] if models else None,
                                     label="Model (default: lowest validation MAE among the pre-registered runs E01-E08)")
                btn = gr.Button("Predict", variant="primary")
            with gr.Column(scale=2):
                score = gr.Textbox(label="Predicted score (clipped)")
                raw = gr.Textbox(label="Raw model output")
                stars = gr.Textbox(label="Rounded, for display only")
        btn.click(predict, inputs=[text, choice], outputs=[score, raw, stars])
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Gradio demo for trained regression models.")
    parser.add_argument("--profile", default="main", help="Profile name; reads configs/<profile>.yaml")
    parser.add_argument("--config", default=None, help="Explicit config path (overrides --profile)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (off by default)")
    args = parser.parse_args(argv)
    try:
        import gradio  # noqa: F401
    except ImportError:
        print("gradio is not installed. Install it with: python -m pip install 'gradio>=4'")
        return 1
    cfg = load_config(args.config or ROOT / "configs" / f"{args.profile}.yaml")
    build_app(cfg, args.device).launch(server_name="127.0.0.1", server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
