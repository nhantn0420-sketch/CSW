# 5. Interfaces / APIs

## 5.1 Giao diện dòng lệnh (CLI)

Mọi lệnh có dạng `python -m yelp_regression.<module> --config configs/<profile>.yaml ...`. Thêm `--help`
để xem đầy đủ tham số.

| Lệnh | Tham số chính | Chức năng |
|---|---|---|
| `data` | `--raw-path`, `--force`, `--verify`, `--max-rows` | Tạo hoặc kiểm tra các tập dữ liệu và manifest |
| `eda` | `--models`, `--skip-tokenizers` | Thống kê dữ liệu |
| `baseline` | `--model mean\|ridge`, `--tune-alpha`, `--seed` | Train một baseline |
| `train` | `--model bert\|roberta\|distilbert`, `--loss mse\|smooth_l1`, `--head native\|linear`, `--seed`, `--resume`, `--max-steps` | Fine-tune một Transformer |
| `run_experiments` | `--suite core\|extension\|linear_head\|all`, `--stage train\|lock\|test\|status`, `--only`, `--seeds`, `--resume`, `--skip-benchmark` | Chạy cả bộ thí nghiệm |
| `evaluate` | `--run-id`, `--split val\|test`, `--device` | Chấm một run |
| `benchmark` | `--run-id`, `--device` | Đo latency và throughput |
| `report` | `--include-text-snippets` (chỉ dùng trên máy cá nhân) | Tạo `results/<profile>/summary/` |
| `inference` | `--model-dir`, `--text` (lặp lại được), `--device` | Dự đoán cho review mới |

Ví dụ:

```bash
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage train
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage lock
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage test
python -m yelp_regression.inference --model-dir artifacts/main/E04_roberta_mse_s42_4199ddac --text "Great tacos!"
python demo/app.py --profile main [--port 7860] [--device auto]
```

## 5.2 API Python

```python
from yelp_regression.config import load_config
from yelp_regression.inference import load_predictor, predict_one

predictor = load_predictor("artifacts/main/E04_roberta_mse_s42_4199ddac")   # Transformer hoặc baseline
predictor.predict(["Amazing food!", "Never again."])   # -> np.ndarray float32, điểm thô
predict_one(predictor, "Great pizza but slow service")  # -> {"raw": 3.05, "clipped": 3.05}
```

| Hàm | Trả về |
|---|---|
| `load_config(path, overrides=None)` | `dict` cấu hình đã gộp với mặc định và đã kiểm tra |
| `prepare_data(cfg, raw_path=None, force=False)` | Đường dẫn thư mục dữ liệu đã xử lý |
| `train_baseline(cfg, model)` / `train_transformer(cfg, model_alias, loss=None, seed=None, head=None, resume=False)` | `run_id` |
| `evaluate_run(cfg, run_id, split)` | `dict` metric (tập test bị từ chối nếu chưa khóa) |
| `build_report(cfg)` | Đường dẫn thư mục `summary/` |

## 5.3 Giao diện demo (Gradio)

| Thành phần | Loại | Ý nghĩa |
|---|---|---|
| English review | Textbox (input) | Review cần chấm điểm |
| Model | Dropdown (input) | Các run có model trên đĩa; mặc định là run chính (E01–E08) có val MAE thấp nhất; run follow-up có nhãn `[follow-up]` |
| Predicted score (clipped) | Textbox (output) | Ví dụ `3.05 / 5` |
| Raw model output | Textbox (output) | Điểm thô, ví dụ `3.0469` |
| Rounded, for display only | Textbox (output) | Ví dụ `★★★☆☆` |

Demo chỉ mở trên `127.0.0.1`; chỉ tạo link public khi chạy với `--share`.

## 5.4 Cấu hình (YAML)

| Nhóm | Khóa quan trọng (giá trị trong `main.yaml`) |
|---|---|
| `data` | `source: kaggle`, `train_size: 40000`, `val_size: 5000`, `test_size: 5000`, `split_seed: 42` |
| `models` | `bert`, `roberta`, `distilbert` trỏ tới model ID trên Hugging Face Hub |
| `training` | `max_length: 128`, `train_batch_size: 8`, `gradient_accumulation_steps: 2`, `epochs: 3`, `learning_rate: 2e-5`, `warmup_ratio: 0.1`, `precision: auto`, `loss: mse`, `head: native`, `best_metric: mae` |
| `baseline` | `tfidf.ngram_range: [1, 2]`, `max_features: 50000`, `ridge_alpha: 1.0` |
| `evaluation` | `clip_min: 1.0`, `clip_max: 5.0` |
| `benchmark` | `n_warmup: 10`, `n_latency: 100`, `throughput_batch_size: 32` |

Biến môi trường: `YELP_PROJECT_ROOT`, `YELP_DATA_DIR`, `YELP_ARTIFACTS_DIR`, `YELP_RESULTS_DIR`,
`YELP_RAW_REVIEW_PATH`; ngoài ra `HF_HUB_OFFLINE=1` khi chạy không cần mạng.

## 5.5 Định dạng các file trao đổi giữa các module

| File | Nội dung chính |
|---|---|
| `manifest.json` | `counts`, `rating_distribution`, `split_fingerprints`, `manifest_fingerprint`, `overlap_check`, `cleaning`, `raw_file` (kích thước, SHA-256) |
| `status.json` | `run_id`, `experiment_id`, `model_alias`, `loss`, `head`, `seed`, `spec_hash`, `train_status`, `test_status` (PENDING/RUNNING/COMPLETE/FAILED/NOT_RUN), `precision`, `model_revision`, `best_checkpoint`, `reload_check`, `resumed_from`, các mốc thời gian |
| `*_predictions.csv` | `sample_id, y_true, y_pred_raw, y_pred_clipped, residual` |
| `*_metrics.json` | `n_samples`, `raw{mae,mse,rmse,r2}`, `clipped{...}`, `out_of_range_rate`, `spearman`, `within_0_5`, `within_1_0`, `by_rating[]` |
| `PROTOCOL_LOCK_<suite>.json` | `runs[]` (run_id, spec_hash, val_mae), `manifest_fingerprint`, `test_split_fingerprint`, `selection_rule`, `followup`, `locked_after`, `locked_at` |
| `best_model/` | `model.safetensors`, `config.json`, tokenizer, `regression_meta.json`; thêm `regression_head.{json,safetensors}` nếu dùng linear head |
| `efficiency.json` | `training{train_seconds, gpu_name, precision, peak_gpu_memory_mb, total_params, resumed, ...}`, `inference{latency_batch1_*, throughput_end_to_end, device_name}` |

---
[← 4. Data flow](04_data_flow.md) · [Mục lục DESIGN](README.md) · [6. Milestones →](06_milestones.md)
