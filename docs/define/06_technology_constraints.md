# 6. Technology constraints

## 6.1 Ràng buộc về dữ liệu

| Ràng buộc | Hệ quả cho thiết kế |
|---|---|
| Giảng viên **bắt buộc** dùng Yelp Open Dataset trên Kaggle | `data.source = kaggle`; không dùng bản `yelp_review_full` trên Hugging Face |
| Bộ dữ liệu không có tập test chính thức | Tự chia validation và test bằng lấy mẫu phân tầng, sau khi đã lọc trùng trên toàn bộ dữ liệu |
| **Điều khoản Yelp cấm phát tán lại nội dung review** | `data/` không được đưa lên Git; báo cáo không xuất văn bản review; repo public chỉ chứa code và kết quả tổng hợp |
| File gốc khoảng 5 GB, khoảng 7 triệu dòng | Đọc file theo 2 lượt streaming; lượt đầu chỉ giữ `(số dòng, số sao, hash 64-bit)` |

## 6.2 Ràng buộc về phần cứng

| Môi trường | Cấu hình | Dùng cho |
|---|---|---|
| Laptop cá nhân | GPU NVIDIA RTX 3050 6 GB, RAM 15,7 GB, ổ C còn khoảng 23–38 GB trống | Phát triển, test, smoke run, kiểm tra kết quả, demo |
| Google Colab Pro | GPU NVIDIA L4 (bf16); khi L4 và A100 hết chỗ thì dùng Tesla T4 | Huấn luyện và đánh giá chính |

Hệ quả:
- Chỉ dùng **40.000 / 5.000 / 5.000** review thay vì toàn bộ 7 triệu.
- `max_length = 128`; batch 8 × gradient accumulation 2.
- Có cơ chế tự giảm batch khi hết VRAM.
- Lưu checkpoint lên Drive và cho phép chạy tiếp (`--resume`), vì phiên Colab có thể bị ngắt.
- Precision chọn tự động: bf16 chỉ trên GPU hỗ trợ phần cứng (compute capability ≥ 8), fp16 trên T4, fp32 trên CPU.

## 6.3 Ràng buộc về phần mềm

| Thành phần | Phiên bản đã kiểm thử |
|---|---|
| Python | 3.12 (máy cá nhân); 3.13 (Colab) |
| PyTorch | 2.8.0 + CUDA 12.9 (máy cá nhân) |
| transformers / datasets / accelerate | 5.22.1 / 5.2.0 / 1.16.0 (vẫn hỗ trợ transformers ≥ 4.46) |
| numpy / pandas / pyarrow / scikit-learn | 2.5.4 / 2.3.3 / 26.0.1 / 1.7.2 |
| gradio | 6.32.0 (chỉ dùng cho demo) |

- Danh sách đầy đủ có trong `requirements-lock.txt`.
- Model pretrained lấy từ Hugging Face Hub: `google-bert/bert-base-uncased`, `FacebookAI/roberta-base`,
  `distilbert/distilbert-base-uncased`. Phiên bản (commit) cụ thể được ghi vào `status.json`.
- Chạy được trên Windows (máy cá nhân) và Linux (Colab); mọi đường dẫn đều tương đối hoặc cấu hình
  qua biến môi trường, không ghi cứng đường dẫn cá nhân.

## 6.4 Ràng buộc về quy trình và bảo mật

- **Không bịa kết quả:** cái gì chưa chạy được ghi là `NOT_RUN`.
- **Không dùng tập test để tinh chỉnh;** test chỉ chạy sau khi đã khóa protocol.
- Không lưu token hay mật khẩu trong code: token Kaggle chỉ để trong Colab Secrets; `kaggle.json` và `.env` nằm trong `.gitignore`.
- Commit Git dùng email noreply của GitHub, không dùng email cá nhân.

---
[← 5. Core features](05_core_features.md) · [Mục lục DEFINE](README.md) · [7. Evaluation criteria →](07_evaluation_criteria.md)
