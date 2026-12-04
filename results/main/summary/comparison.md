# Results - profile `main`

_Generated 2026-12-04T21:46:41+07:00 by `yelp_regression.report` from saved artifacts only._

- Data source: `kaggle`; split seed 42; counts train/val/test = 40,000 / 5,000 / 5,000
- Manifest fingerprint: `fbe119652b8b1613`; test split fingerprint `600c52e848771e30`
- Training seeds: [42]
- Metrics are on **raw** predictions (no rounding, no clipping) on the 1-5 scale unless stated. Checkpoints were selected by validation MAE only.

## Test set (primary: MAE)

| Experiment | Model | MAE | RMSE | MSE | R² | Train time | Latency b=1 (median, e2e) | Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | Mean (Dummy) | 1.2613 | 1.4786 | 2.1862 | -0.0000 | 0.0 s | 0.0 ms | 1 |
| E02 | TF-IDF + Ridge | 0.6050 | 0.7701 | 0.5931 | 0.7287 | 11.3 s | 0.9 ms | 50,001 |
| E03 | BERT | 0.3968 | 0.6204 | 0.3849 | 0.8240 | 16.7 min | 11.4 ms | 109.5 M |
| E04 | RoBERTa | 0.3953 | 0.6018 | 0.3622 | 0.8343 | 17.4 min | 11.5 ms | 124.6 M |
| E05 | DistilBERT | 0.4077 | 0.6263 | 0.3923 | 0.8206 | 9.3 min | 6.1 ms | 67.0 M |
| E06 | BERT (Smooth L1) | **0.3939** | 0.6205 | 0.3850 | 0.8239 | 16.4 min | 11.1 ms | 109.5 M |
| E07 | RoBERTa (Smooth L1) | 0.3979 | 0.5967 | 0.3561 | 0.8371 | 17.5 min | 11.6 ms | 124.6 M |
| E08 | DistilBERT (Smooth L1) | 0.4048 | 0.6274 | 0.3937 | 0.8199 | 9.4 min | 6.1 ms | 67.0 M |

Test size n = 5,000. Bold = lowest test MAE among completed, valid runs (descriptive; no significance test).

### Clipped predictions (clip to [1, 5]) - reported separately

| Experiment | Model | MAE (clipped) | RMSE (clipped) | R² (clipped) | Raw out-of-range rate |
|---|---|---:|---:|---:|---:|
| E01 | Mean (Dummy) | 1.2613 | 1.4786 | -0.0000 | 0.000 |
| E02 | TF-IDF + Ridge | 0.5543 | 0.7471 | 0.7447 | 0.155 |
| E03 | BERT | 0.3690 | 0.6150 | 0.8270 | 0.276 |
| E04 | RoBERTa | 0.3388 | 0.5861 | 0.8429 | 0.370 |
| E05 | DistilBERT | 0.3912 | 0.6238 | 0.8220 | 0.198 |
| E06 | BERT (Smooth L1) | 0.3679 | 0.6157 | 0.8266 | 0.273 |
| E07 | RoBERTa (Smooth L1) | 0.3934 | 0.5964 | 0.8373 | 0.085 |
| E08 | DistilBERT (Smooth L1) | 0.3883 | 0.6250 | 0.8213 | 0.202 |

## Validation (used for model selection)

| Experiment | Model | Val MAE | Val RMSE | Val R² | Train status |
|---|---|---:|---:|---:|---|
| E01 | Mean (Dummy) | 1.2611 | 1.4783 | -0.0000 | COMPLETE |
| E02 | TF-IDF + Ridge | 0.6114 | 0.7784 | 0.7227 | COMPLETE |
| E03 | BERT | 0.4176 | 0.6486 | 0.8075 | COMPLETE |
| E04 | RoBERTa | 0.4102 | 0.6239 | 0.8219 | COMPLETE |
| E05 | DistilBERT | 0.4264 | 0.6571 | 0.8024 | COMPLETE |
| E06 | BERT (Smooth L1) | 0.4153 | 0.6538 | 0.8044 | COMPLETE |
| E07 | RoBERTa (Smooth L1) | 0.4130 | 0.6157 | 0.8265 | COMPLETE |
| E08 | DistilBERT (Smooth L1) | 0.4231 | 0.6587 | 0.8015 | COMPLETE |

## Efficiency notes

- Devices seen: NVIDIA L4, cpu. Baselines run on CPU and Transformers on GPU when available: latencies across different devices are **not** like-for-like.
- Latency = batch size 1, end-to-end (tokenisation/vectorisation + forward + host copy), median over validation texts after warm-up; see `efficiency.csv` for p95, model-only latency and throughput.

## Error analysis

Run analysed: `E04_roberta_mse_s42_4199ddac` (RoBERTa), chosen by **lowest validation MAE** among tested Transformer runs. Heuristic flags are regex/length based; differences below are descriptive and only suggest *possible explanations*, not causes.

| Flag | n with | MAE with | n without | MAE without |
|---|---:|---:|---:|---:|
| truncated | 1,808 | 0.4355 | 3,192 | 0.3726 |
| has_negation | 3,249 | 0.4087 | 1,751 | 0.3706 |
| has_contrast | 2,585 | 0.4476 | 2,415 | 0.3394 |
| middle_rating | 1,924 | 0.6227 | 3,076 | 0.2532 |

- `truncated`: review longer than max_length = 128 tokens (text beyond it is unseen). Token counts from tokenizer `best_model`.
- `has_negation` / `has_contrast`: negation words or contrastive connectors (possible mixed sentiment).
- `middle_rating`: true rating 2-4 (labels are subjective; regression tends toward the mean).
- Largest errors: `error_top50.csv`; seeded examples per rating: `error_examples_by_rating.csv` (no review text exported; rerun with --include-text-snippets locally).


## Follow-up (exploratory): uniform linear regression head

> Uniform linear regression head (first token -> dropout -> Linear(hidden, 1)) for all encoders; designed and run after the core/extension test results were seen - exploratory follow-up, reported separately. It is locked in its own `PROTOCOL_LOCK_linear_head.json`; the main tables above are unchanged.

Head per encoder: **native** = Hugging Face default (BERT: pooler + dropout + Linear; RoBERTa: dense + tanh + dropout + Linear; DistilBERT: dense + ReLU + dropout + Linear). **linear** = first-token hidden state -> Dropout(0.1) -> Linear(hidden, 1), identical for all encoders. MSE loss, seed and all other settings identical.

| Encoder | Head | Exp | Val MAE | Test MAE | Test RMSE | Test R² | Params | Train time | Train GPU* |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| BERT | native | E03 | 0.4176 | 0.3968 | 0.6204 | 0.8240 | 109.5 M | 16.7 min | NVIDIA L4 |
| BERT | linear | E09 | 0.4185 | 0.4001 | 0.6198 | 0.8243 | 108.9 M | 16.6 min | NVIDIA L4 |
| RoBERTa | native | E04 | 0.4102 | 0.3953 | 0.6018 | 0.8343 | 124.6 M | 17.4 min | NVIDIA L4 |
| RoBERTa | linear | E10 | 0.4006 | 0.3872 | 0.5865 | 0.8427 | 124.1 M | 17.5 min | NVIDIA L4 |
| DistilBERT | native | E05 | 0.4264 | 0.4077 | 0.6263 | 0.8206 | 67.0 M | 9.3 min | NVIDIA L4 |
| DistilBERT | linear | E11 | 0.4275 | 0.4061 | 0.6248 | 0.8214 | 66.4 M | 11.9 min † | Tesla T4 |

\* GPU of the last training segment. Training time and latency are only comparable between runs on the same GPU; `head_comparison.csv` lists the training and inference GPU of each run.

† Resumed after a Colab interruption: E11 (from `checkpoint-5000`). The time covers only the segment after resuming (earlier epochs ran in a previous session), so it is not comparable.

Difference linear - native (negative = linear head better):

| Encoder | Δ Val MAE | Δ Test MAE |
|---|---:|---:|
| BERT | +0.0009 | +0.0033 |
| RoBERTa | -0.0096 | -0.0081 |
| DistilBERT | +0.0011 | -0.0016 |

RoBERTa vs DistilBERT with the identical linear head: Δ val MAE (RoBERTa - DistilBERT) = -0.0269; Δ test MAE = -0.0189 (single seed; descriptive only).

Figure: `figures/head_comparison.png`; data: `head_comparison.csv`.

