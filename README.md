# Transformer-Based Sentiment Score Regression on Yelp Reviews

Predict a **continuous 1-5 star score** from English Yelp review text with a Transformer encoder
(BERT, RoBERTa, DistilBERT) + scalar regression head, compared against a mean predictor and
TF-IDF + Ridge. Regression only: no classification, rounding or softmax.

- Data: Yelp Open Dataset (Kaggle) `yelp_academic_dataset_review.json`, `rating = float(stars)`
- Main split: 40,000 / 5,000 / 5,000 (stratified, seed 42, globally deduplicated, zero overlap)
- Model selection on **validation MAE only**; the test split is evaluated **once** after a protocol lock
- Metrics: MAE (primary), RMSE, MSE, R² on raw predictions; per-rating MAE; efficiency

**Project documentation (Vietnamese): [docs/README.md](docs/README.md)** - Define & Design
([docs/define/](docs/define/README.md), [docs/design/](docs/design/README.md)) and the results report
[docs/BAO_CAO_DU_AN.md](docs/BAO_CAO_DU_AN.md).
**English course report (LaTeX source): [docs/report_latex/](docs/report_latex/)** - Define, Design, Implementation and
Results. Build the PDF with XeLaTeX (`latexmk` in that folder, or Overleaf with the XeLaTeX compiler); the PDF is not committed.

See [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md), [docs/SOURCES.md](docs/SOURCES.md)
and the current state in [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md).

## Project layout

```text
configs/{smoke,pilot,main}.yaml   profiles (smoke = synthetic data, pilot = subset of main)
src/yelp_regression/
  config.py   data.py   eda.py   baseline.py   modeling.py   losses.py   metrics.py
  train.py    evaluate.py   benchmark.py   run_experiments.py   report.py   inference.py
  runs.py (status / locks)   plotting.py   utils.py
tests/                            offline unit + integration tests (tiny random BERT, CPU)
demo/app.py                       local Gradio demo
notebooks/colab_runner.ipynb      Colab notebook (main experiment) that only calls the CLI
notebooks/colab_followup_linear_head.ipynb   Colab notebook for the follow-up E09-E11
scripts/                          make_colab_bundle.py, build_colab_notebook.py
data/{raw,processed}/  artifacts/  results/     (git-ignored outputs)
```

## Setup (local, Windows/Linux)

```bash
python -m venv .venv                      # Windows: .venv\Scripts\activate ; Linux: source .venv/bin/activate
# Install PyTorch for your CUDA/CPU first: https://pytorch.org/get-started/locally/
#   e.g. CUDA 12.x:  pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q                       # offline tests, no downloads needed
```

Tested versions are in `requirements-lock.txt` (Python 3.12, torch 2.8.0+cu129, transformers 5.22.1).
Transformers 4.46+ is also supported.

## Data

1. Download `yelp_academic_dataset_review.json` from
   <https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset> (~5 GB uncompressed). Either place it at
   `data/raw/yelp_academic_dataset_review.json`, pass `--raw-path`, or set `YELP_RAW_REVIEW_PATH`.
   With the Kaggle API (credentials in `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`):
   `kaggle datasets download -d yelp-dataset/yelp-dataset -f yelp_academic_dataset_review.json -p data/raw`
2. Build the splits (two streaming passes; the file is never fully loaded into RAM):

```bash
python -m yelp_regression.data --config configs/main.yaml     # main 40k/5k/5k + manifest
python -m yelp_regression.data --config configs/pilot.yaml    # fixed subset of main
python -m yelp_regression.eda  --config configs/main.yaml     # results/main/eda/
```

Splits are immutable: re-running is a no-op that re-verifies fingerprints (`--force` rebuilds and
invalidates existing runs). The Yelp terms do not allow redistributing review text: never commit or
share `data/`.

## Running experiments

```bash
# Smoke (synthetic data, 5 optimizer steps; pipeline check only)
python -m yelp_regression.data     --config configs/smoke.yaml
python -m yelp_regression.baseline --config configs/smoke.yaml --model ridge
python -m yelp_regression.train    --config configs/smoke.yaml --model bert --loss mse --max-steps 5

# Pilot (train/validation only - GPU & throughput check)
python -m yelp_regression.train --config configs/pilot.yaml --model bert --loss mse

# Main: train + validate (no test access)
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage train
python -m yelp_regression.run_experiments --config configs/main.yaml --suite extension --stage train  # optional
python -m yelp_regression.run_experiments --config configs/main.yaml --stage status

# Lock the protocol, then evaluate the test split once and benchmark
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage lock
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage test
python -m yelp_regression.report --config configs/main.yaml           # results/main/summary/
```

Follow-up (E09-E11, uniform linear head for all three encoders - first token -> Dropout -> Linear(hidden, 1);
run after the main test results, reported separately; see `docs/EXPERIMENT_PROTOCOL.md`):

```bash
python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage train
python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage lock
python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage test
python -m yelp_regression.report --config configs/main.yaml   # adds a "Follow-up" section + head_comparison.png
```

On Colab use `notebooks/colab_followup_linear_head.ipynb`. A single run: `python -m yelp_regression.train
--config configs/main.yaml --model roberta --loss mse --head linear`.

Single-run tools: `python -m yelp_regression.evaluate --config ... --run-id <id> --split val|test`,
`python -m yelp_regression.benchmark --config ... --run-id <id>`,
`python -m yelp_regression.inference --model-dir artifacts/main/<id> --text "Great tacos!"`.
Every CLI has `--help`.

Run ids look like `E03_bert_mse_s42_<hash>`; the hash covers the model, loss, all training
hyper-parameters, seed and the data manifest, so a changed configuration never overwrites an old run.
Interrupted runs continue with `--resume`. Outputs per run:

```text
artifacts/<profile>/<run_id>/best_model/      model.safetensors, config, tokenizer, regression_meta.json
artifacts/<profile>/<run_id>/baseline.joblib  (baselines)
results/<profile>/<run_id>/  resolved_config.yaml environment.json data_manifest_ref.json status.json
                             train_history.csv val_metrics.json val_predictions.csv efficiency.json
                             test_metrics.json test_predictions.csv   (only after --stage test)
```

## Google Colab (recommended for main training)

1. Locally: `python scripts/make_colab_bundle.py` -> `dist/yelp_regression_code.zip`; upload it to
   `MyDrive/yelp_regression/`.
2. Add a Colab Secret `KAGGLE_API_TOKEN` = your `KGAT_...` token (kaggle.com > Settings > API Tokens) and
   enable notebook access for it; legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` secrets also work. Alternatively
   upload the raw JSON to `MyDrive/yelp_regression/raw/`. Never paste the token into code or share it.
3. Open `notebooks/colab_runner.ipynb` in Colab, select an A100 (or other) GPU, run the cells top to bottom.
   Processed data, checkpoints and results are written to Drive, so after a disconnect simply re-run
   the training cell (it uses `--resume`).

Environment variables used for paths: `YELP_PROJECT_ROOT`, `YELP_DATA_DIR`, `YELP_ARTIFACTS_DIR`,
`YELP_RESULTS_DIR`, `YELP_RAW_REVIEW_PATH` (see `src/yelp_regression/config.py`).

## Demo

```bash
python -m pip install "gradio>=4"
python demo/app.py --profile main       # http://127.0.0.1:7860 (no public link unless --share)
```

Only runs with a saved checkpoint are listed; the default is the lowest **validation** MAE run.
The shown score is clipped to [1, 5]; the raw model output is shown separately.

## Troubleshooting

- **CUDA out of memory**: training automatically halves the batch and doubles gradient accumulation
  (effective batch kept at 16) - see `status.json -> runtime_adjustments`. You can also set
  `training.train_batch_size: 4` and `gradient_accumulation_steps: 4` (changes the run id). Keep
  `max_length` identical across the compared models.
- **Slow / failing model downloads**: set `HF_TOKEN` for higher Hub rate limits. If the Xet
  downloader stalls, set `HF_HUB_DISABLE_XET=1`. On an unstable connection, pre-download the weights
  with a resumable `curl -L -C - --retry 10 -o model.safetensors <resolve-url>` into the snapshot
  folder `~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<commit>/` and verify its SHA-256
  against the Hub file page; `from_pretrained` then uses the cached file. A failed run is continued
  with `--resume`.
- **`numpy.dtype size changed` / pyarrow requires NumPy 2**: a binary mismatch between pandas/pyarrow
  and numpy; use a clean virtual environment and `pip install -r requirements.txt`.
- **Kaggle file not found**: the error message lists the expected path; use `--raw-path` or
  `YELP_RAW_REVIEW_PATH`.
- **`RunConflictError`**: a run with the same id exists with a different configuration or is
  unfinished; use `--resume` or delete that run's `results/` and `artifacts/` folders deliberately.
- **`ProtocolError` on test**: lock the suite first (`--stage lock`); a run's test set is evaluated
  only once.
- Windows: keep `dataloader_num_workers: 0`.

## Limitations

- Star ratings are subjective proxies for sentiment; middle ratings (2-4) are inherently noisy.
- Reviews longer than `max_length` = 128 tokens are truncated (rate reported by the EDA).
- The three native regression heads differ slightly in architecture.
- A random stratified split can contain reviews of the same business in train and test; a
  business-grouped split would be a separate experiment.
- Results on one split and one seed have no confidence intervals unless `--seeds 42 43 44` is used.

## License

No license has been chosen for this project's own code yet (choose one before publishing). Code
adapted from Repo A keeps its MIT notice; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for
upstream attribution, dataset terms and model licenses.
