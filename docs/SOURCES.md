# Sources and reuse audit

Audit performed 2026-11-28 (M0). Upstream repositories were inspected read-only at pinned
commits via the GitHub API / raw files in a scratch directory outside this project; nothing
upstream was modified and no upstream data/weights were copied.

## Repo A - YuhanWang03/Yelp-Project (primary pipeline reference)

| Item | Value |
|---|---|
| URL | <https://github.com/YuhanWang03/Yelp-Project> |
| Branch / commit | `main` @ `6e45080ca8b00adfbef8bccdea42f43740cced76` |
| License | MIT (`LICENSE`, "Copyright (c) 2026 YuhanWang03"); GitHub API reports `MIT` |
| Files read | `LICENSE`, `README.md`, `s1_baseline_scripts/{sample_data,preprocess_and_split,baseline_tfidf}.ipynb`, `s2_bert_scripts/{config,data_loader,train,utils,run_experiments}.py`, `run_colab.sh`, `run_local.sh` |
| Not used | `s3_LLM/`, `s4_agent/`, all upstream data/CSV/embeddings/results (out of scope) |

Observations that shaped this project (upstream behaviour vs. this project):

| Upstream behaviour | This project |
|---|---|
| `sample_data.ipynb` takes the **first** 10,000 reviews per star from the start of the JSON file (balanced, order-biased sample) | Global two-pass scan of the whole file, global dedupe, **random stratified** sample keeping the natural rating distribution (seed 42) |
| `preprocess_and_split.ipynb` drops reviews < 5 words, `GroupShuffleSplit` by `business_id` 80/10/10, no dedupe | No length filter (only empty texts dropped); text-hash dedupe with conflict removal; random stratified split; business-group split noted as a possible separate experiment |
| `data_loader.py` regression mode keeps 1-5 stars as float, pads to `max_length` | float32 labels 1-5, **dynamic padding** (`DataCollatorWithPadding`), explicit test split |
| `train.py` selects by **MSE**, `trainer.save_model` / `tokenizer.save_pretrained` are **commented out**, checkpoints deleted after training, final evaluation on validation only | Selection by **validation MAE**; best model + tokenizer saved (safetensors) and **reloaded from disk** for validation before checkpoints are deleted; test evaluated separately after a protocol lock |
| `utils.py` regression metrics: MSE/MAE on raw output + rounded pseudo-accuracy | MAE/MSE/RMSE/R² on raw output; clipped metrics in a separate section; no rounding |
| TF-IDF (1-2 grams, 50k, `min_df=5`, English stop words) + LogisticRegression | TF-IDF (1-2 grams, 50k, `min_df=2`, `sublinear_tf`, **no** stop-word removal) + **Ridge** (`alpha=1`, `lsqr`), plus DummyRegressor(mean) |

Reuse: **no file was copied verbatim**. `baseline.py` (TF-IDF baseline idea) and `train.py`
(Trainer-based loop with resume and GPU cleanup) are *adapted/inspired* by the files above and
carry an attribution line; the MIT notice is reproduced in `THIRD_PARTY_NOTICES.md`.

## Repo B - huspark/fine-grained-sentiment-analysis-with-bert (idea reference only)

| Item | Value |
|---|---|
| URL | <https://github.com/huspark/fine-grained-sentiment-analysis-with-bert> |
| Branch / commit | `master` @ `5fb567c28089f6a96cbe4794b97c4d03d11cf08b` |
| License | **None found** - no LICENSE file in the tree; GitHub API `/license` returns *Not Found* |
| Files read | `README.md`, `model.py`, `requirements.txt` (tree listing for the rest) |

Because no license grants reuse, **no code from Repo B is copied or distributed**. Only the
publicly described mathematical idea (use Smooth L1 as an alternative regression loss) informed
extension E06-E08. `losses.py` is an independent implementation with the current PyTorch API.

Notes: Repo B targets transformers 2.3.0 / torch 1.4 (`from transformers.modeling_bert import *`,
a private API removed long ago), uses the Yelp-5 label scale 0-4 (this project uses 1-5), and its
`masked_smooth_l1_loss` returns a batch **sum** while `masked_mse_loss` returns a mean. Masked
losses are not implemented here (optional in the plan; not needed for the core task).

## Dataset

| Item | Value |
|---|---|
| Source (lecturer-mandated) | Yelp Open Dataset on Kaggle: <https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset> |
| File used | `yelp_academic_dataset_review.json` (JSON Lines; fields incl. `review_id`, `business_id`, `stars`, `text`, `date`) |
| Label mapping | `rating = float(stars)` (already 1-5, no shift) |
| Terms | Yelp Dataset Terms of Use apply (academic/non-commercial use; no redistribution of the data). Raw and processed files are git-ignored and review text is not exported in reports by default. Check the current terms on Kaggle/Yelp before sharing anything derived from the text. |
| Fingerprint | SHA-256 of the raw file is recorded in `data/processed/main/manifest.json` when the data is prepared |

The Hugging Face `Yelp/yelp_review_full` (Yelp-5) variant mentioned in the plan is **not** used,
because the lecturer requires the Kaggle file; the two sources are never mixed.

## Pretrained models (Hugging Face Hub)

| Alias | Model id | License (model card) |
|---|---|---|
| bert | `google-bert/bert-base-uncased` | Apache-2.0 |
| roberta | `FacebookAI/roberta-base` | MIT |
| distilbert | `distilbert/distilbert-base-uncased` | Apache-2.0 |

The exact snapshot commit used by each run is stored as `model_revision` in the run's
`status.json` / `best_model/regression_meta.json`. Smoke run on 2026-11-28 resolved
`google-bert/bert-base-uncased` to snapshot `86b5e0934494bd15c9632b12f734a8a67f723594`.

## Software references

- Hugging Face Transformers docs: <https://huggingface.co/docs/transformers/> (code tested with 5.22.1; also supports 4.46+).
- PyTorch `SmoothL1Loss` definition used to verify `losses.smooth_l1_loss` in unit tests.
