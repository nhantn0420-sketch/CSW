# PROJECT SPECIFICATION — Transformer-Based Sentiment Score Regression on Yelp Reviews

> Tài liệu bàn giao cho coding agent (Claude Code, Codex, Cursor hoặc tương đương).
> Ngôn ngữ code, tên biến, docstring và README: English. Báo cáo/giải thích có thể dùng tiếng Việt. Tài liệu này là kế hoạch triển khai, không phải báo cáo kết quả đã chạy.

## 0. Chỉ thị thực thi cho coding agent

Bạn là ML Engineer chịu trách nhiệm xây dựng dự án NLP end-to-end có thể tái lập. Hãy đọc toàn bộ tài liệu, kiểm tra workspace hiện tại, sau đó thực hiện các milestone theo thứ tự. Không chỉ đưa ra hướng dẫn hoặc pseudocode: tạo file code, config, test, tài liệu và chạy kiểm tra trong môi trường thực tế khi có thể.

- Không xóa hay ghi đè file người dùng đang có nếu chưa cần thiết; không sửa trực tiếp upstream. Không commit/push lên remote nếu chưa được yêu cầu.
- Kiểm tra môi trường, GPU, VRAM, dung lượng đĩa, phiên bản Python/PyTorch/CUDA trước khi chọn cấu hình. Ưu tiên Windows/Linux local (RTX 3060 laptop) và Google Colab; hỗ trợ CPU cho unit test nhỏ. Không giả định GPU luôn có sẵn.
- Thực hiện smoke test trước khi chạy thí nghiệm lớn. Không tự chạy toàn bộ grid search; chỉ chạy các thí nghiệm tối thiểu đã chỉ định, theo ngân sách GPU thực tế. Nếu chưa có GPU hoặc không thể tải dữ liệu/weights, hoàn thiện code và báo rõ phần bị chặn.
- Không bịa số liệu, log, checkpoint, biểu đồ, benchmark, test pass hoặc kết luận thực nghiệm. Kết quả chưa chạy ghi `NOT_RUN`, không gán số 0 thay thế.
- Không sử dụng test set để tuning, early stopping, chọn loss hoặc lựa chọn mô hình. Không tái sử dụng kết quả đã có của upstream như kết quả tự chạy.
- Không hardcode đường dẫn cá nhân, API token hoặc Kaggle credentials; không tải dữ liệu khổng lồ khi chưa cần. Dùng biến môi trường và config.
- Sau mỗi milestone cập nhật `docs/IMPLEMENTATION_STATUS.md`: file đã tạo/sửa, lệnh đã chạy, kết quả thật, vấn đề còn tồn tại, bước tiếp theo. Chỉ đánh dấu hoàn thành khi có bằng chứng.
- Nếu phát hiện khác biệt giữa tài liệu và code upstream, ưu tiên kiểm tra code thực tế, ghi rõ khác biệt và điều chỉnh thiết kế mà không thay đổi mục tiêu Regression.

## 1. Mục tiêu và phạm vi

**Tên:** Transformer-Based Sentiment Score Regression on Yelp Reviews.

**Bài toán:** nhận văn bản review tiếng Anh, dự đoán điểm đánh giá số thực trên thang 1–5. Rating là nhãn quan sát được (proxy của mức độ hài lòng/cảm xúc), không phải phép đo trực tiếp cảm xúc tâm lý. Nhãn gốc rời rạc nhưng output mô hình phải liên tục.

**Yêu cầu từ đề:** Yelp hoặc IMDb, Transformer Encoder (BERT) + Linear Regression Head, task Regression; mở rộng so sánh RoBERTa và DistilBERT. Chọn Yelp để bám đề. Không chuyển bài toán thành binary/multiclass classification.

**Phạm vi dự án được đề xuất:** baseline Mean và TF-IDF + Ridge; ba Transformer; MAE, RMSE, MSE, R²; EDA, phân tích sai số, hiệu quả tính toán; demo Gradio nhỏ. Các lựa chọn dataset size, loss bổ sung, UI và cấu hình bên dưới là đề xuất, không phải yêu cầu được giảng viên xác nhận.

### Research questions

- RQ1: Transformer có cải thiện sai số so với baseline truyền thống không?
- RQ2: BERT, RoBERTa và DistilBERT khác nhau thế nào về sai số và chi phí tính toán?
- RQ3 (mở rộng): Smooth L1 thay cho MSE có cải thiện kết quả trên validation và test theo protocol định trước không?

### Non-goals

Không triển khai RAG, LLM prompting, LangGraph, business intelligence agent, phân loại positive/negative, huấn luyện Transformer từ đầu hoặc đề xuất kiến trúc mới. Không cần thu thập và gán nhãn review thủ công.

## 2. Hai repository tham khảo và chiến lược kết hợp

### Repo A — nguồn chính cho pipeline

- URL: <https://github.com/YuhanWang03/Yelp-Project>
- Branch quan sát: `main`. GitHub hiển thị MIT license; xác minh file LICENSE tại commit thực tế và giữ copyright/license notice khi tái sử dụng code.
- Stage 1 có baseline và xử lý dữ liệu; Stage 2 có các thành phần fine-tuning nhiều backbone. Chỉ dùng hai stage này làm tài liệu tham khảo.
- Code quan sát được: loader có chế độ 5 mức sao hồi quy, giữ điểm 1–5 dạng float và một output. Training script lựa chọn theo MSE trong regression, nhưng phần đánh giá cuối dùng validation. Lệnh lưu best model/tokenizer bị comment và checkpoint trung gian bị xóa. Metrics có MSE/MAE trên output chưa làm tròn và thêm metrics phân loại sau làm tròn.

| Upstream | Thành phần mới | Hành động |
|---|---|---|
| `s1_baseline_scripts/preprocess_and_split.ipynb`, `sample_data.ipynb` | `data.py`, `eda.py` | Thiết kế lại split cố định, schema và kiểm tra leakage; không dùng mặc định CSV upstream. |
| `s1_baseline_scripts/baseline_tfidf.ipynb` | `baseline.py` | Tham khảo TF-IDF, thay classifier bằng Ridge Regression, thêm DummyRegressor. |
| `s2_bert_scripts/config.py` | `configs/` | Thu gọn chỉ còn regression, khai báo model/loss/profile/seed. |
| `s2_bert_scripts/data_loader.py` | `data.py`, `modeling.py` | Dùng float32, nhãn 1–5, thêm test split và dynamic padding. |
| `s2_bert_scripts/train.py` | `train.py` | Khởi tạo scalar head, validation MAE, lưu best model + tokenizer, resume có kiểm tra config; tách evaluate test. |
| `s2_bert_scripts/utils.py` | `metrics.py`, `evaluate.py` | Thêm RMSE, R², raw prediction, schema artifacts và phân tích sai số. |
| `s2_bert_scripts/run_experiments.py`, `run_colab.sh`, `run_local.sh` | `run_experiments.py`, notebook tùy chọn | Chạy tuần tự các run cần thiết, không chạy grid lớn mặc định. |
| `s3_LLM/`, `s4_agent/` | Không dùng | Ngoài phạm vi. |

### Repo B — nguồn tham khảo regression head và loss

- URL: <https://github.com/huspark/fine-grained-sentiment-analysis-with-bert>
- Branch quan sát: `master`. Repo tập trung BERT trên Yelp-5 và các loss hồi quy. `model.py` sử dụng API cũ `transformers.modeling_bert`.
- Chưa xác minh được giấy phép tái sử dụng code từ trang repo. **Không sao chép hoặc phân phối code Repo B nếu không có giấy phép phù hợp**. Chỉ tham khảo ý tưởng toán học công khai và tự triển khai MSE/Smooth L1 bằng PyTorch API hiện hành. Masked loss không bắt buộc; chỉ xem xét sau khi xác minh công thức và lý do sử dụng.
- Không trộn thang 0–4 của Yelp-5 với thang 1–5 của dự án. Không dùng API private cũ.

### Audit nguồn trước khi coding

Đọc README, LICENSE, tree và các file nguồn liên quan. Ghi commit SHA, URL, ngày truy cập, giấy phép, file nào được tái sử dụng và file nào được viết mới vào `docs/SOURCES.md` và `THIRD_PARTY_NOTICES.md`. Có thể dùng `git ls-remote` hoặc clone riêng vào thư mục ngoài project để kiểm tra; không bắt buộc clone toàn bộ nếu dữ liệu upstream lớn. Không tự tạo giấy phép thay cho upstream. Giữ giấy phép MIT khi tái sử dụng Repo A; điều khoản dataset/model kiểm tra riêng.

## 3. Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Yelp reviews + ratings] --> B[Validate / deduplicate / split / EDA]
    B --> C[Immutable train / validation / test]
    C --> D[Mean and TF-IDF Ridge]
    C --> E[Model-specific tokenizer]
    E --> F[BERT / RoBERTa / DistilBERT independently]
    F --> G[Scalar regression head]
    G --> H[MSE or Smooth L1]
    H --> I[Train and select checkpoint using validation only]
    D --> J[Independent test evaluation]
    I --> J
    J --> K[Metrics, plots, efficiency, error analysis]
    I --> L[Inference and Gradio demo]
```

Mỗi Transformer chạy độc lập; không ensemble. Encoder và head được fine-tune end-to-end. Mô hình trả logits shape `[B, 1]`, chuyển thành `[B]` bằng `squeeze(-1)` (không squeeze toàn bộ vì batch size 1). Target float32 shape `[B]`. Không dùng softmax/argmax/cross entropy.

Dùng native `AutoModelForSequenceClassification` với `num_labels=1`, `problem_type="regression"` để tận dụng serialization chuẩn. Các head chuẩn có thể chứa pooling, dense/dropout trước projection cuối; không tuyên bố ba head giống hệt nhau. Nếu cần kiểm soát kiến trúc chặt hơn, chỉ thêm thí nghiệm chung masked mean pooling + `Linear(hidden_size,1)` sau khi hoàn tất pipeline chính; không đổi giữa chừng.

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=1, problem_type="regression"
)
```

Model IDs (kiểm tra khả năng truy cập và ghi revision thực tế):

| Alias | Hugging Face ID |
|---|---|
| bert | `google-bert/bert-base-uncased` |
| roberta | `FacebookAI/roberta-base` |
| distilbert | `distilbert/distilbert-base-uncased` |

Loss chính: `MSE = mean((pred - target)^2)`. Loss mở rộng Smooth L1 (`beta=1.0` trên thang sao gốc): nếu |error| < beta thì `0.5 * error^2 / beta`; ngược lại `|error| - 0.5 * beta`. Dùng native MSE hoặc subclass Trainer cho Smooth L1; kiểm tra signature `compute_loss` theo phiên bản Transformers đã khóa, xử lý `return_outputs`, không làm mất gradient hoặc vô tình broadcast. Unit test loss và gradient với batch size 1 và >1.

## 4. Dataset và protocol chống leakage

### 4.1 Nguồn dữ liệu

- Nguồn mặc định đề xuất: <https://huggingface.co/datasets/Yelp/yelp_review_full> (`Yelp/yelp_review_full`), train 650.000, test 50.000, text tiếng Anh, label 0–4. Đây là phiên bản Yelp-5 được chuẩn bị sẵn, không đồng nhất với bản JSON đầy đủ.
- Nguồn theo link đề: <https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset>, file `yelp_academic_dataset_review.json` (JSON Lines). Nếu giảng viên yêu cầu đúng file Kaggle, chọn `source=kaggle` và giữ nguyên protocol, không trộn hai nguồn. Cần kiểm tra điều khoản dữ liệu trước sử dụng/chia sẻ.
- HF: `rating = float(label + 1)`; Kaggle: `rating = float(stars)` (không cộng 1 lần nữa). Đọc Kaggle theo chunks/streaming, tránh nạp toàn bộ JSON vào RAM.

Schema chuẩn: `sample_id` (string, unique), `text` (string), `rating` (float32), `text_hash` (string), `source_split` (string). `sample_id` dùng ID nguồn hoặc chỉ số hàng kèm split; text hash từ Unicode NFKC + casefold + collapse whitespace để tìm bản trùng, không thay thế text đầu vào bằng hash-normalized text.

### 4.2 Làm sạch và chia dữ liệu

1. Kiểm tra text null/rỗng, rating ngoài 1–5, dữ liệu sai kiểu; ghi số dòng loại theo lý do. Chỉ strip whitespace và xử lý ký tự lỗi cần thiết; không bỏ phủ định, stopwords, punctuation hay stemming.
2. Dedupe theo text hash; nếu cùng text có nhãn xung đột, loại nhóm xung đột và ghi thống kê. Với HF giữ official test: loại mẫu trùng với test khỏi official train, không chuyển dòng test vào train. Deduplicate trong từng split. Kiểm tra ID/hash giao nhau bằng 0.
3. Với HF, lấy train/val từ official train, test chỉ từ official test. Với Kaggle, stratified split theo rating sau dedupe. Nếu muốn đánh giá generalization sang doanh nghiệp chưa thấy, dùng business-group split như thí nghiệm riêng, không trộn kết quả với random split.
4. Cố định seed split = 42, lưu ID, hash, source revision/fingerprint và số lượng của từng split. Sampling stratified, không thay đổi phân bố nhãn tùy tiện. Nếu số lượng không đủ, dừng với thông báo thay vì âm thầm giảm sample.
5. EDA trên train là chính; val/test chỉ kiểm tra tính hợp lệ và phân bố cho protocol, không dùng để quyết định mô hình sau khi nhìn kết quả test.

### 4.3 Profiles

| Profile | Train | Val | Test | Mục đích |
|---|---:|---:|---:|---|
| smoke | 100 | 25 | 25 | Kiểm tra pipeline, 1–5 bước optimizer, không dùng báo cáo hiệu suất. |
| pilot | 8,000 | 1,000 | 1,000 | Kiểm tra GPU và xu hướng validation; test không chạy trước khi khóa cấu hình. |
| main | 40,000 | 5,000 | 5,000 | Thực nghiệm chính trên tập chung 50k. |

Tạo main manifest trước; pilot/smoke có thể là subset cố định của main. Test của pilot/smoke chỉ dùng kiểm tra schema (smoke tốt nhất dùng dữ liệu synthetic hoặc test giả lập riêng); tuyệt đối không dùng kết quả test pilot để tuning main. Nên cho phép `--test-size` tùy chỉnh (ví dụ official test đầy đủ) nhưng không so sánh run khác test manifest. Nếu đổi profile, ghi rõ trong bảng.

### 4.4 EDA outputs

`data/processed/<profile>/{train,val,test}.parquet`, `manifest.json`, `split_statistics.csv`; `results/<profile>/eda/` chứa phân bố sao, độ dài ký tự/từ, token lengths theo tokenizer và tỷ lệ truncation ở 128/256, boxplot theo rating, dữ liệu thiếu/trùng. Lưu PNG và CSV thống kê tương ứng. Chọn max length từ train; báo cáo truncation.

## 5. Cấu trúc dự án đích

```text
yelp-sentiment-regression/
├── PROJECT_PLAN_YELP_REGRESSION.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt           # tạo từ môi trường đã test
├── .gitignore
├── THIRD_PARTY_NOTICES.md
├── configs/
│   ├── smoke.yaml
│   ├── pilot.yaml
│   └── main.yaml
├── src/yelp_regression/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── baseline.py
│   ├── modeling.py
│   ├── losses.py
│   ├── metrics.py
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark.py
│   ├── run_experiments.py
│   ├── report.py
│   └── inference.py
├── tests/
│   ├── test_data.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   ├── test_modeling.py
│   └── test_inference.py
├── demo/app.py
├── notebooks/colab_runner.ipynb    # optional, calls CLI only
├── data/{raw,processed}/
├── artifacts/                     # best checkpoints, baseline joblib
├── results/                       # metrics, predictions, plots
└── docs/
    ├── SOURCES.md
    ├── IMPLEMENTATION_STATUS.md
    └── EXPERIMENT_PROTOCOL.md
```

Use package layout `src/` with `pip install -e .`. Tất cả CLI có `--help`, path configurable, error messages hữu ích, `pathlib`, logging. Không yêu cầu notebook để chạy core pipeline. `.gitignore` loại dữ liệu, model weights, cache, secrets, venv; không commit review text trái điều khoản. Chỉ load joblib/checkpoint từ nguồn đáng tin cậy; ưu tiên safetensors cho Transformer.

## 6. Cấu hình huấn luyện

Các dependency: Python 3.10/3.11, PyTorch, Transformers, Datasets, Accelerate, pandas, numpy, pyarrow, scikit-learn, scipy, matplotlib, pyyaml, joblib, pytest, gradio (optional demo). Agent chọn phiên bản tương thích tại runtime, ghi lại phiên bản chính xác và lệnh cài PyTorch theo CUDA/CPU chính thức. Không tự hạ cấp toàn bộ thư viện để chạy Repo B.

```yaml
# configs/main.yaml — proposed defaults; adjust only on train/val and log deviations
seed: 42
data:
  source: hf
  dataset_id: Yelp/yelp_review_full
  train_size: 40000
  val_size: 5000
  test_size: 5000
  split_seed: 42
training:
  max_length: 128
  train_batch_size: 8
  eval_batch_size: 16
  gradient_accumulation_steps: 2
  epochs: 3
  learning_rate: 0.00002
  weight_decay: 0.01
  warmup_ratio: 0.1
  scheduler: linear
  max_grad_norm: 1.0
  optimizer: adamw_torch
  precision: auto
  early_stopping_patience: 2
  best_metric: mae
  greater_is_better: false
  loss: mse
  smooth_l1_beta: 1.0
  save_total_limit: 2
  dataloader_num_workers: 0
```

Dynamic padding (`DataCollatorWithPadding`); đảm bảo labels float32. Dùng tokenizer đúng model, attention mask, truncation. CUDA: chọn FP16/BF16 theo hỗ trợ thực tế (không đồng thời); CPU dùng FP32. Nếu OOM: giảm batch 8→4→2 và tăng accumulation để effective batch gần 16; ghi thông số cuối cùng; chỉ giảm max length khi cần, giữ chung cho các model trong so sánh chính. Chọn epoch checkpoint có validation MAE thấp nhất; loss huấn luyện MSE không mâu thuẫn metric chọn model MAE. Save/eval mỗi epoch; giữ best model và tokenizer, config, seed, training history, checkpoint resume nếu cần. Không xóa checkpoint trước khi test reload thành công. Windows dùng worker 0 mặc định; Colab ưu tiên train trên local runtime rồi copy artifact tới Drive do người dùng cấu hình.

## 7. Ma trận thí nghiệm và phương pháp đánh giá

| ID | Mô hình | Loss/objective | Priority |
|---|---|---|---|
| E01 | DummyRegressor(strategy='mean') | Mean training rating | Core |
| E02 | TF-IDF + Ridge | Squared error + L2 | Core |
| E03 | BERT | MSE | Core |
| E04 | RoBERTa | MSE | Core |
| E05 | DistilBERT | MSE | Core |
| E06 | BERT | Smooth L1 | Extension |
| E07 | RoBERTa | Smooth L1 | Extension |
| E08 | DistilBERT | Smooth L1 | Extension |

Baseline Ridge: `Pipeline(TfidfVectorizer(ngram_range=(1,2), max_features=50000, min_df=2, sublinear_tf=True), Ridge(alpha=1.0, solver='lsqr'))`; fit train only; nếu tuning alpha thử 0.1/1/10 trên validation và ghi lịch sử. Mean cũng chỉ fit train. Không fit TF-IDF trên toàn bộ dữ liệu. Dùng cùng train/val/test IDs với Transformer.

Thứ tự: smoke → pilot → khóa protocol main → E01–E05 → E06–E08 nếu đủ tài nguyên. Nếu muốn chạy extension trên test, quyết định extension và cấu hình dựa trên validation trước khi mở test; hoặc ghi rõ đây là exploratory follow-up, không tuyên bố kết quả xác nhận độc lập. Tốt hơn chạy tất cả train/val trước, sau đó test một lần cho mỗi model đã định trước. Tùy chọn seed 42/43/44 (giữ nguyên split) để báo cáo mean ± std, không đánh đồng seed với cross-validation. Không yêu cầu đạt một ngưỡng MAE cố định; không giả định RoBERTa luôn thắng.

### 7.1 Metrics

Primary = MAE trên raw prediction. Secondary = RMSE, MSE, R². Tất cả trên thang 1–5, cùng test set. Với `n` mẫu, `e_i = y_pred_i - y_true_i`:

- MAE = mean(abs(e)); MSE = mean(e²); RMSE = sqrt(MSE).
- R² = 1 − sum(e²)/sum((y_true − mean(y_true))²); R² có thể âm, không phải accuracy; nếu target không biến thiên thì ghi undefined và giải thích.
- Báo cáo optional clipped metrics (`clip(pred,1,5)`) và tỷ lệ raw nằm ngoài khoảng. Không round trước metrics; không trộn raw và clipped trong bảng. Demo có thể hiển thị clipped score (2 chữ số thập phân) và raw score nếu cần.
- MAE theo từng mức sao, mean signed residual, số lượng mẫu mỗi nhóm. Optional Spearman correlation và tỷ lệ sai số <= 0.5 hoặc <= 1 sao, không thay thế MAE.

Metrics unit test: `y=[1,3,5]`, `pred=[2,3,4]`: MAE=2/3; MSE=2/3; RMSE=sqrt(2/3); R²=0.75. Test raw out-of-range, batch size 1, shape mismatch, NaN/Inf (fail rõ ràng).

### 7.2 Hiệu quả tính toán

Ghi tổng/trainable params, size checkpoint, thời gian train, peak GPU memory nếu có, latency batch=1 và throughput batch cố định. So sánh trên cùng thiết bị, precision, max_length, số mẫu; `model.eval()`, `torch.inference_mode()`, warmup, CUDA synchronize trước/sau timing, median/p95, ghi rõ model-only hay end-to-end (tokenizer included). CPU baseline và GPU Transformer phải ghi thiết bị, không diễn giải latency như so sánh ngang bằng nếu khác thiết bị. GPU không có thì ghi N/A, không bịa.

### 7.3 Artifacts cho mỗi run

```text
artifacts/<profile>/<run_id>/best_model/  # model, tokenizer, config (Transformer)
artifacts/<profile>/<run_id>/baseline.joblib # baseline only
results/<profile>/<run_id>/
  resolved_config.yaml
  environment.json
  data_manifest_ref.json
  train_history.csv
  val_metrics.json
  test_metrics.json
  test_predictions.csv
  efficiency.json
  status.json
```

Run ID chứa experiment/model/loss/seed hoặc hash config; không ghi đè run cũ. Status: `PENDING`, `RUNNING`, `COMPLETE`, `FAILED`, `NOT_RUN`; `COMPLETE` cho train và test cần trạng thái phân biệt. Predictions schema: `sample_id, y_true, y_pred_raw, y_pred_clipped, residual`; text snippets chỉ xuất nếu điều khoản cho phép. `test_metrics.json` có n_samples, split fingerprint, metric version, raw/clipped, by_rating. `environment.json` có Python, library versions, OS, device, GPU model/VRAM, revision. Không xuất test_metrics giả cho run chưa test.

## 8. Báo cáo, biểu đồ và demo

`report.py` đọc artifact thực, xác minh cùng manifest và policy trước aggregate. Xuất `results/<profile>/summary/{metrics.csv,efficiency.csv,comparison.md,figures/}`. Bảng core: Model | MAE | RMSE | MSE | R² | Train time | Latency | Params. Mỗi bảng nêu test size, split, seed, raw/clipped policy. Chỉ đánh dấu tốt nhất trên các run hợp lệ đã hoàn thành.

Figures: training/validation loss và val MAE theo epoch; bar MAE/RMSE; actual vs predicted scatter với đường y=x; residual histogram; MAE theo rating; latency/params so với MAE. Với điểm thực rời rạc có thể jitter trục actual chỉ để hiển thị, không dùng trong metrics. Error analysis: lấy nhóm sai số lớn và mẫu đại diện từng sao theo seed; phân tích phủ định, mỉa mai, mixed sentiment, review dài bị truncate, nhãn chủ quan. Không khẳng định nguyên nhân nếu chỉ có ví dụ; dùng cụm 'possible explanation'.

Demo Gradio tối thiểu: English review textbox, model selector (chỉ model đã có checkpoint), button Predict, score 1–5 và raw prediction optional. Không fine-tune khi bấm; không gọi dịch vụ LLM; không dùng mock output giả làm inference. Load model từ artifact local, cache có kiểm soát, `eval()` + inference mode, tokenizer max_length từ config. Empty input -> thông báo lỗi, checkpoint thiếu -> báo rõ. Mô hình mặc định chọn theo validation MAE đã ghi (không chọn test winner). Demo chạy local, không mở public share mặc định.

## 9. CLI contract và cách chạy

Agent triển khai các module sao cho các lệnh bên dưới hoạt động (có thể đổi tên flags nếu cập nhật README và plan thực tế nhất quán). Đây là contract đề xuất, chưa phải lệnh đã được chạy thành công.

```bash
# Setup: create/activate virtual environment for your OS first
# Install PyTorch compatible with CPU/CUDA, then:
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q

# Smoke (use synthetic fixture for offline tests and isolated smoke holdout)
python -m yelp_regression.data --config configs/smoke.yaml
python -m yelp_regression.baseline --config configs/smoke.yaml --model ridge
python -m yelp_regression.train --config configs/smoke.yaml --model bert --loss mse --max-steps 5

# Pilot (train/validation only)
python -m yelp_regression.data --config configs/pilot.yaml
python -m yelp_regression.eda --config configs/pilot.yaml
python -m yelp_regression.train --config configs/pilot.yaml --model bert --loss mse

# Main: prepare data, train, validate
python -m yelp_regression.data --config configs/main.yaml
python -m yelp_regression.eda --config configs/main.yaml
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage train
# Optional extension, decide before test
# python -m yelp_regression.run_experiments --config configs/main.yaml --suite extension --stage train

# After protocol locked; independent test and aggregation
python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage test
python -m yelp_regression.report --config configs/main.yaml
python demo/app.py --profile main
```

`evaluate` hỗ trợ chỉ định `--run-id` và `--split val|test`; test command tải best artifact đã lưu, không gọi trainer.train. `run_experiments` mặc định không evaluate test, không re-run completed run nếu config/manifest khác thì báo conflict; tùy chọn `--resume` có kiểm tra. Suite core có E01–E05; extension E06–E08. `--stage test` yêu cầu artifact train hợp lệ và protocol locked. CLI output ghi đường dẫn run thực tế. Có thể dùng notebook Colab gọi CLI, không duplicate logic.

## 10. Milestones và tiêu chí nghiệm thu

| Milestone | Việc cần làm | Bằng chứng hoàn thành |
|---|---|---|
| M0 — Audit | Kiểm tra workspace, nguồn, license, môi trường | SOURCES, THIRD_PARTY_NOTICES, environment notes |
| M1 — Scaffold | Package, config, CLI, dependencies, tests | Import thành công, CLI help, tests offline |
| M2 — Data | Load, clean, dedupe, split, EDA | Manifests, đúng counts, hash overlap=0, plots |
| M3 — Baselines | Dummy + Ridge, validation, save/reload | Baseline artifacts và metrics validation thật |
| M4 — Transformer | Ba backbone, regression head, loss, training, persistence | Smoke forward/backward, checkpoint reload, finite validation metrics |
| M5 — Main train | Core E01–E05, optional extension | Config đã khóa, log từng run, best checkpoint/tokenizer |
| M6 — Independent test | Evaluate test, metrics, latency, analysis | Predictions, metrics, summary, figures cùng manifest |
| M7 — Demo + delivery | UI, README, protocol, limitations | Inference từ checkpoint, lệnh tái lập, status cuối |

### Acceptance checklist

- [ ] Source audit và license attribution rõ ràng; không sao chép code không có phép.
- [ ] Dataset đúng schema; label mapping đúng; test không giao hash với train/val.
- [ ] Dùng cùng split cho toàn bộ các run được so sánh; có manifest và seed.
- [ ] Cả ba Transformer tạo scalar output và label float; không softmax, argmax, round khi tính regression metrics.
- [ ] MSE/Smooth L1 và metrics unit tests pass; loss finite, gradient tồn tại, batch size 1 không lỗi.
- [ ] TF-IDF fit trên train, tất cả checkpoint selection dùng validation.
- [ ] Best model + tokenizer được lưu và reload; checkpoint thiếu gây error rõ ràng.
- [ ] Test predictions có đúng N dòng, ID unique và khớp manifest; MAE/RMSE/MSE/R² tính lại từ predictions khớp JSON (sai số số học cho phép).
- [ ] Smoke test có log thật; main run chưa thực hiện ghi NOT_RUN; không điền kết quả giả.
- [ ] Có bảng và biểu đồ từ kết quả thực; latency có điều kiện đo; demo không sử dụng mock.
- [ ] README hướng dẫn cài đặt, chuẩn bị data, train, eval, report, demo trên local/Colab; có troubleshooting OOM/dependency/download.

**Definition of done:** code hoàn chỉnh, test offline pass, smoke test thực chạy được khi có model/data/GPU phù hợp, main core được chạy và đánh giá thật để gọi là dự án thực nghiệm hoàn tất. Nếu môi trường không đủ tài nguyên, bàn giao code đã kiểm tra cùng status rõ ràng, không gọi kết quả chưa chạy là hoàn thành.

## 11. Nguồn và giới hạn đã xác minh

- Đề bài ảnh: Text Regression (Readability or Sentiment Score), IMDb/Yelp, BERT encoder → linear regression head, extension RoBERTa vs DistilBERT.
- Repo A README: <https://github.com/YuhanWang03/Yelp-Project>.
- Repo A training source: <https://raw.githubusercontent.com/YuhanWang03/Yelp-Project/main/s2_bert_scripts/train.py>.
- Repo A data loader: <https://raw.githubusercontent.com/YuhanWang03/Yelp-Project/main/s2_bert_scripts/data_loader.py>.
- Repo A metrics: <https://raw.githubusercontent.com/YuhanWang03/Yelp-Project/main/s2_bert_scripts/utils.py>.
- Repo B README: <https://github.com/huspark/fine-grained-sentiment-analysis-with-bert>.
- Repo B model source: <https://raw.githubusercontent.com/huspark/fine-grained-sentiment-analysis-with-bert/master/model.py>.
- Dataset card: <https://huggingface.co/datasets/Yelp/yelp_review_full>.
- Kaggle dataset trong đề: <https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset>.
- Hugging Face documentation (agent kiểm tra phiên bản đang cài): <https://huggingface.co/docs/transformers/>.

Các README và một số file nguồn đã được kiểm tra khi lập kế hoạch; chưa clone/chạy training upstream, chưa xác minh toàn bộ dependency hoặc commit SHA. Không có kết quả model thực nghiệm mới trong file này. Dataset HF, kích thước 50k, baseline Ridge, early stopping MAE, extension Smooth L1 và demo là các quyết định thiết kế đề xuất. Kiểm tra yêu cầu giảng viên nếu bắt buộc dùng Kaggle JSON hoặc có giới hạn khác.

## 12. Prompt khởi động (copy vào coding agent cùng file này)

> Read `PROJECT_PLAN_YELP_REGRESSION.md` in full and implement the project in the current workspace. Start with M0, inspect existing files and verify the two upstream repositories and licensing. Follow the milestone order, create real executable modules and tests, run the available checks, and maintain `docs/IMPLEMENTATION_STATUS.md`. Prioritize the core regression task, with Yelp, Mean/Ridge baselines, BERT, RoBERTa, and DistilBERT. Use fixed non-overlapping splits and validation-only model selection; save real checkpoints and evaluate a separate test set only after locking the protocol. Use the first repository as the licensed pipeline reference and independently implement loss ideas from the second unless its license is confirmed. Do not fabricate results, do not run a large grid search, and do not claim completed training without evidence. If compute or downloads are unavailable, deliver all feasible code and tests and document the exact blockers and commands to resume. At the end, report actual files, executed commands, test results, completed milestones, and remaining work.
