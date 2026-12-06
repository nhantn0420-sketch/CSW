# 6. Milestones

| Mốc | Nội dung | Sản phẩm / bằng chứng | Ngày | Trạng thái |
|---|---|---|---|---|
| **M0 — Khảo sát** | Đọc đề; khảo sát 2 repo tham khảo (giấy phép, phần tái sử dụng được); chốt các quyết định (dữ liệu Kaggle, chạy trên Colab) | `PROJECT_PLAN_YELP_REGRESSION.md`, `docs/SOURCES.md`, `THIRD_PARTY_NOTICES.md` | 28/11/2026 | ✅ Xong |
| **M1 — Khung dự án** | Package, cấu hình 3 profile, CLI, test offline | `pyproject.toml`, `configs/`, `tests/` | 28/11/2026 | ✅ Xong |
| **M2 — Dữ liệu** | Xử lý 6.990.280 review trên Colab; chia 40k/5k/5k; EDA | `manifest.json` (`fbe11965…`), `results/main/eda/` | 28/11/2026 | ✅ Xong |
| **M3 — Baseline** | E01 Mean, E02 TF-IDF + Ridge | val MAE 1,261 / 0,611 | 28/11/2026 | ✅ Xong |
| **M4 — Pipeline Transformer** | Smoke test BERT/RoBERTa/DistilBERT trên RTX 3050; sửa lỗi của transformers 5 | Smoke run ổn định; test LayerNorm | 28/11/2026 | ✅ Xong |
| **M5 — Train chính** | E03–E08 trên Colab (NVIDIA L4, bf16) | 6 run hoàn thành, sai lệch khi nạp lại ≤ 0,0002 | 28/11/2026 | ✅ Xong |
| **M6 — Đánh giá trên test** | Khóa core và extension (12:47:24 / 12:47:26 UTC), test 1 lần (bắt đầu 12:47:29 UTC); kiểm tra lại trên máy cá nhân | 2 file khóa, 8 × 5.000 dự đoán, metric tính lại khớp | 28–29/11/2026 | ✅ Xong |
| **M7 — Demo và tài liệu** | Demo Gradio với E04; README, protocol, nhật ký thực hiện | `demo/app.py`, `docs/` | 29/11/2026 | ✅ Xong |
| **M8 — Follow-up linear head** | Code linear head đồng nhất (29/11); train E09, E10 trên L4 (30/11); E11 bị ngắt, chạy tiếp trên T4; khóa và test (04/12) | File khóa `linear_head`, `head_comparison.png` | 29/11 – 04/12/2026 | ✅ Xong |
| **M9 — Chia sẻ** | Đưa lên GitHub (repo public, chỉ có code và kết quả tổng hợp) | Commit `17a04d8`, `39ad5c7`, `468beb3` | 04/12/2026 | ✅ Xong |
| **M10 — Báo cáo** | Báo cáo kết quả; tài liệu Define & Design theo mẫu của giảng viên | `docs/BAO_CAO_DU_AN.md`, `docs/define/`, `docs/design/`, báo cáo LaTeX tiếng Anh `docs/report_latex/` | 04–06/12/2026 | ✅ Xong |
| **M11 — Cải tiến (tùy chọn)** | Chạy thêm seed 43 và 44 (mean ± std); thử `max_length = 256` | – | – | ⏸ Chưa làm (chỉ làm khi cần) |

## Thứ tự phụ thuộc

```mermaid
flowchart LR
    M0 --> M1 --> M2 --> M3 --> M6
    M1 --> M4 --> M5 --> M6 --> M7 --> M9 --> M10
    M6 --> M8 --> M9
    M10 -.-> M11
```

Chi tiết từng bước và các lỗi đã sửa: [IMPLEMENTATION_STATUS.md](../IMPLEMENTATION_STATUS.md).

---
[← 5. Interfaces / APIs](05_interfaces_apis.md) · [Mục lục DESIGN](README.md) · [7. Technical risks →](07_technical_risks.md)
