# 5. Core features

| # | Tính năng | Mô tả ngắn | Module |
|---|---|---|---|
| F1 | **Chuẩn bị dữ liệu** | Đọc file Kaggle khoảng 5 GB theo 2 lượt streaming; kiểm tra từng dòng; chuẩn hóa và băm văn bản để lọc trùng; bỏ nhóm nhãn mâu thuẫn; chia 40k/5k/5k phân tầng theo số sao; ghi manifest có fingerprint | `data.py` |
| F2 | **EDA** | Phân bố số sao, độ dài theo ký tự, từ và token; tỷ lệ bị cắt ở 128/256/512 token; báo cáo chất lượng dữ liệu | `eda.py` |
| F3 | **Baseline** | E01 Mean predictor; E02 TF-IDF (1–2 gram) + Ridge | `baseline.py` |
| F4 | **Fine-tune Transformer** | 3 encoder (BERT, RoBERTa, DistilBERT) × 2 loss (MSE, Smooth L1) × 2 loại head (head gốc của Hugging Face, linear head đồng nhất); chọn checkpoint theo val MAE; tự giảm batch khi hết VRAM; chạy tiếp từ checkpoint (`--resume`) | `train.py`, `modeling.py`, `losses.py` |
| F5 | **Quản lý run** | Run ID sinh từ hash của cấu hình nên không ghi đè run cũ; `status.json` theo dõi trạng thái; phát hiện xung đột cấu hình | `runs.py`, `config.py` |
| F6 | **Đánh giá có khóa protocol** | Khóa danh sách run trước khi test; test mỗi run **đúng 1 lần**; tính lại metric từ CSV để đối chiếu | `run_experiments.py`, `evaluate.py`, `metrics.py` |
| F7 | **Đo hiệu năng** | Latency với batch 1 (chỉ model và end-to-end), throughput, số tham số, thời gian train, VRAM đỉnh | `benchmark.py` |
| F8 | **Báo cáo tự động** | Tổng hợp bảng và biểu đồ từ kết quả thật; phân tích lỗi; mục so sánh head | `report.py`, `plotting.py` |
| F9 | **Suy luận** | API Python và CLI để chấm điểm review mới từ model đã lưu | `inference.py` |
| F10 | **Demo** | Giao diện Gradio: nhập review, chọn model, xem điểm thô và điểm đã cắt | `demo/app.py` |
| F11 | **Chạy trên Colab** | Đóng gói code thành zip; notebook chỉ gọi CLI; lưu kết quả lên Google Drive | `scripts/`, `notebooks/` |

## Ma trận thực nghiệm

| ID | Model | Loss | Head | Nhóm (suite) |
|---|---|---|---|---|
| E01 | Mean | – | – | core |
| E02 | TF-IDF + Ridge | – | – | core |
| E03 / E04 / E05 | BERT / RoBERTa / DistilBERT | MSE | gốc HF | core |
| E06 / E07 / E08 | BERT / RoBERTa / DistilBERT | Smooth L1 | gốc HF | extension |
| E09 / E10 / E11 | BERT / RoBERTa / DistilBERT | MSE | linear đồng nhất | linear_head (follow-up) |

## Ngoài phạm vi

- Phân loại 5 lớp, softmax, làm tròn trước khi tính metric.
- Huấn luyện từ đầu (from scratch); chỉ fine-tune model pretrained.
- Review không phải tiếng Anh; triển khai production hay API public.

---
[← 4. Input / Output](04_input_output.md) · [Mục lục DEFINE](README.md) · [6. Technology constraints →](06_technology_constraints.md)
