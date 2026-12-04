# Experiment protocol (pre-registered before any test evaluation)

## Task

Predict a continuous score on the original **1-5 star** scale from English Yelp review text.
The star rating is an observed label, used as a proxy for satisfaction; it is not a direct
measure of emotion. Regression only - no classification, softmax, argmax or rounding for metrics.

## Data

- Source: Kaggle Yelp Open Dataset, `yelp_academic_dataset_review.json`; `rating = float(stars)`.
- Cleaning: drop invalid JSON, missing `review_id`, null/empty/non-string text, missing/non-numeric
  ratings, ratings outside 1-5 or non-integer. Only NUL characters / broken surrogates are fixed
  and outer whitespace stripped (no stop-word, punctuation, negation or case removal).
- Dedupe (global, before splitting): NFKC + casefold + whitespace-collapsed text hash. Groups with
  conflicting ratings are dropped completely; otherwise the first occurrence is kept.
- Split (seed 42, stratified by rating, natural distribution): **main** = 40,000 train /
  5,000 val / 5,000 test. Pilot = fixed stratified subset of each main split (8k/1k/1k).
  Smoke = synthetic data. Sample-id and text-hash overlap between splits must be 0 (checked on
  every load). Manifests store per-split fingerprints; all compared runs must share one manifest.

## Models

| ID | Model | Objective | Suite |
|---|---|---|---|
| E01 | DummyRegressor(mean of train ratings) | - | core |
| E02 | TF-IDF(1-2gram, 50k, min_df=2, sublinear) + Ridge(alpha=1, lsqr) | squared error + L2 | core |
| E03 | bert-base-uncased + regression head | MSE | core |
| E04 | roberta-base + regression head | MSE | core |
| E05 | distilbert-base-uncased + regression head | MSE | core |
| E06-E08 | same three backbones | Smooth L1 (beta = 1.0 star) | extension |

Transformers: native `AutoModelForSequenceClassification(num_labels=1, problem_type="regression")`
heads (not architecturally identical across backbones), fine-tuned end-to-end, independently, no
ensembling. Shared hyper-parameters: max_length 128, batch 8 x grad-accum 2 (effective 16),
3 epochs, AdamW lr 2e-5, weight decay 0.01, linear schedule with 10 % warm-up, grad-norm 1.0,
bf16 if supported else fp16 (fp32 on CPU), early stopping patience 2 on validation MAE, seed 42.
On CUDA OOM the batch is halved and accumulation doubled (effective batch unchanged); this is
logged in `status.json -> runtime_adjustments`.

## Selection and test policy

1. Every checkpoint decision (epoch, early stopping, Ridge alpha if tuned) uses **validation MAE only**.
2. Train all runs that will be compared (core, and extension if desired) on train/val.
3. Decide which runs are reported, then run `--stage lock`. The lock file records run ids, spec
   hashes and the manifest / test-split fingerprint. Locks are immutable.
4. `--stage test` evaluates each locked run on the test split **once** (a second evaluation is
   refused) and benchmarks inference.
5. If the extension is trained/locked *after* core test results were seen, it must be labelled
   *exploratory follow-up* in the report, not an independent confirmation.
6. The demo's default model is the lowest validation MAE run.

## Metrics

Primary: test **MAE** on raw predictions. Secondary: RMSE, MSE, R² (can be negative; undefined
if the target has no variance). Also reported: clipped-to-[1,5] metrics in a separate table, raw
out-of-range rate, MAE and mean signed residual per true rating, Spearman correlation, share of
predictions within 0.5 / 1.0 star. Metrics are recomputed from `test_predictions.csv` and must match
the JSON (tolerance 1e-5).

Efficiency: total/trainable parameters, checkpoint size, training time, peak GPU memory, batch-1
latency (model-only and end-to-end, median/p95 after warm-up, CUDA-synchronised) and end-to-end
throughput at batch 32. Device and precision are always recorded; CPU baselines and GPU
Transformers are not compared like-for-like.

## Follow-up (added 2026-11-29, after the core/extension test results were seen)

Motivation: the assignment specifies "Transformer Encoder (BERT -> Linear regression head)" and the
extension "RoBERTa vs DistilBERT". The native heads used in E03-E08 differ (RoBERTa and DistilBERT add a
hidden dense layer), so the encoder comparison is partly confounded by the head.

| ID | Encoder | Head | Loss | Suite |
|---|---|---|---|---|
| E09 | bert-base-uncased | linear | MSE | linear_head |
| E10 | roberta-base | linear | MSE | linear_head |
| E11 | distilbert-base-uncased | linear | MSE | linear_head |

Linear head = first-token hidden state ([CLS] / <s>) -> Dropout(0.1) -> `Linear(hidden_size, 1)`,
identical for all encoders (BERT/RoBERTa poolers are not created). Everything else - split, max_length,
optimiser, schedule, epochs, seed 42, validation-MAE checkpoint selection - is identical to E03-E05.

Rules: the suite is trained on train/val, then locked in `PROTOCOL_LOCK_linear_head.json` (marked
`"followup": true`, listing the earlier locks) and its test split evaluated once. It is reported in a
separate *Follow-up (exploratory)* section and compared with E03-E05 (native head, same loss and seed).
It does not replace or re-rank the pre-registered main results, and the main model selection (E04, lowest
validation MAE among E03-E08) is unchanged.

## Optional

Seeds 42/43/44 on the fixed split (`--seeds 42 43 44`) to report mean ± std across training seeds
(not cross-validation). No fixed MAE target; no assumption that any backbone wins.
