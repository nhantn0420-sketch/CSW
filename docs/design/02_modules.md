# 2. Modules

Package `src/yelp_regression/` gồm 16 module, chia theo tầng:

## 2.1 Nền tảng

| Module | Trách nhiệm | Thành phần chính |
|---|---|---|
| `config.py` | Đọc YAML, gộp với giá trị mặc định, kiểm tra hợp lệ; đọc đường dẫn từ biến môi trường; định nghĩa ma trận thí nghiệm E01–E11; tạo run ID | `load_config`, `resolve_paths`, `EXPERIMENTS`, `SUITES`, `make_run_id` |
| `utils.py` | Logging UTF-8, ghi JSON an toàn (atomic, bỏ NaN), hash, seed, ghi lại thông tin môi trường | `write_json`, `stable_hash`, `set_seed`, `environment_info` |
| `runs.py` | Thư mục của từng run, `status.json`, phát hiện xung đột, file khóa protocol | `run_paths`, `init_run`, `update_status`, `lock_path`, `RunConflictError`, `ProtocolError` |

## 2.2 Dữ liệu

| Module | Trách nhiệm | Thành phần chính |
|---|---|---|
| `data.py` | Đọc file Kaggle theo 2 lượt; kiểm tra từng dòng; lọc trùng (NFKC + chữ thường + gộp khoảng trắng, hash blake2b); bỏ nhóm nhãn mâu thuẫn; chia tập phân tầng; tạo manifest; dữ liệu giả cho smoke test | `scan_kaggle`, `dedupe_pool`, `stratified_split`, `prepare_data`, `load_split`, `verify_processed` |
| `eda.py` | Thống kê trên tập train: phân bố số sao, độ dài, số token và tỷ lệ bị cắt | `run_eda` |

## 2.3 Mô hình và huấn luyện

| Module | Trách nhiệm | Thành phần chính |
|---|---|---|
| `baseline.py` | E01 `DummyRegressor(mean)`, E02 `TfidfVectorizer` + `Ridge`; chỉ fit trên tập train | `build_baseline`, `train_baseline` |
| `modeling.py` | Tạo model và tokenizer; linear head đồng nhất; lưu và nạp model; chọn thiết bị và precision | `build_model`, `LinearHeadRegressor`, `load_saved_model`, `tokenize_frame`, `resolve_precision` |
| `losses.py` | MSE và Smooth L1 tính trung bình theo batch, kiểm tra kích thước tensor | `mse_loss`, `smooth_l1_loss`, `get_loss_fn` |
| `train.py` | `RegressionTrainer` (kế thừa HF Trainer, loss tự định nghĩa); chọn checkpoint theo val MAE; tự giảm batch khi hết VRAM; chạy tiếp (`--resume`); nạp lại model tốt nhất để kiểm tra; ghi lịch sử train và thông số hiệu năng | `make_regression_trainer_class`, `train_transformer`, `load_best_checkpoint` |

## 2.4 Đánh giá, điều phối và báo cáo

| Module | Trách nhiệm | Thành phần chính |
|---|---|---|
| `metrics.py` | MAE, RMSE, MSE, R², Spearman, MAE theo từng mức sao, metric khi cắt; báo lỗi khi gặp NaN, Inf hoặc sai kích thước | `regression_metrics`, `full_report` |
| `evaluate.py` | Chấm một model đã lưu trên tập val hoặc test; kiểm tra file dự đoán; tính lại metric từ CSV | `evaluate_run`, `verify_predictions`, `recompute_check` |
| `benchmark.py` | Đo latency (batch 1) và throughput có warm-up và đồng bộ CUDA | `benchmark_run` |
| `run_experiments.py` | Điều phối cả bộ thí nghiệm theo 4 giai đoạn: `train` → `lock` → `test`, cộng thêm `status` | `stage_train`, `stage_lock`, `stage_test` |
| `report.py` | Tổng hợp kết quả thật thành bảng, biểu đồ, phân tích lỗi và mục follow-up | `collect`, `build_report`, `followup_head_section` |
| `plotting.py` | Style và bảng màu thống nhất cho các biểu đồ (màu cố định theo từng model) | `MODEL_COLORS`, `apply_style`, `save` |

## 2.5 Sử dụng model

| Module | Trách nhiệm | Thành phần chính |
|---|---|---|
| `inference.py` | Nạp model Transformer hoặc baseline từ thư mục artifact; dự đoán theo batch (sắp theo độ dài); CLI | `TransformerPredictor`, `BaselinePredictor`, `load_predictor`, `predict_one` |
| `demo/app.py` (ngoài package) | Giao diện Gradio; chỉ liệt kê model có trên đĩa; mặc định chọn run chính có val MAE thấp nhất | `available_models`, `build_app` |

## 2.6 Quan hệ phụ thuộc chính

```mermaid
flowchart TD
    RE[run_experiments] --> BL[baseline]
    RE --> TR[train]
    RE --> EV[evaluate]
    RE --> BM[benchmark]
    BL --> EV
    TR --> EV
    TR --> MO[modeling]
    TR --> LO[losses]
    TR --> ME[metrics]
    BL --> ME
    EV --> ME
    EV --> IN[inference]
    BM --> IN
    IN --> MO
    EDA[eda] --> MO
    EDA --> PL[plotting]
    RP[report] --> ME
    RP --> PL
    DEMO["demo/app.py"] --> IN
    DEMO --> RU
    RE --> DA[data]
    TR --> DA
    BL --> DA
    EV --> DA
    BM --> DA
    EDA --> DA
    RP --> DA
    RE --> RU[runs]
    TR --> RU
    EV --> RU
    RP --> RU
    DA --> CF[config]
    RU --> CF
    CF --> UT[utils]
```

Mọi module (trừ `losses`, `metrics`, `modeling`, `plotting`) đều dùng thêm `utils` và `config`; để sơ đồ
dễ đọc, các cạnh này chỉ vẽ một lần qua `data` và `runs`.

## 2.7 Kiểm thử

65 test chạy offline trên CPU với một BERT nhỏ khởi tạo ngẫu nhiên (`tests/`):

| File | Số test | Kiểm tra |
|---|---:|---|
| `test_data.py` | 18 | Chuẩn hóa và hash văn bản, lý do bỏ dòng, lọc trùng và nhãn mâu thuẫn, chia tập phân tầng, phát hiện rò rỉ giữa các tập, pipeline dữ liệu giả và Kaggle mẫu, tập con pilot |
| `test_losses.py` | 12 | MSE và Smooth L1 khớp với PyTorch, gradient hữu hạn, từ chối sai kích thước |
| `test_metrics.py` | 12 | Ví dụ tham chiếu (MAE = MSE = 2/3, R² = 0,75), NaN/Inf, batch 1 |
| `test_modeling.py` | 11 | Forward/backward, nhãn float32, compute_loss, lỗi LayerNorm của transformers 5, chọn precision trên T4/A100, train end-to-end |
| `test_linear_head.py` | 7 | Cấu trúc linear head, lưu/nạp lại, run ID không đổi, luồng train → lock → test → report |
| `test_inference.py` | 5 | Dự đoán theo batch và đơn lẻ, input rỗng và thiếu checkpoint, toàn bộ protocol baseline → lock → test → report, demo liệt kê đúng model, không ghi đè run có cấu hình xung đột |

---
[← 1. System architecture](01_system_architecture.md) · [Mục lục DESIGN](README.md) · [3. Folder structure →](03_folder_structure.md)
