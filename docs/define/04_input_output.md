# 4. Input / Output

## 4.1 Khi sử dụng model (inference)

| | Mô tả | Ví dụ |
|---|---|---|
| **Input** | Một hoặc nhiều review tiếng Anh (chuỗi văn bản, không được rỗng) | `"Great pizza but the service was painfully slow."` |
| **Output 1: điểm thô** | Số thực do model trả về, **không làm tròn, không cắt** (có thể < 1 hoặc > 5) | `3.046875` |
| **Output 2: điểm hiển thị** | Điểm thô cắt về khoảng [1, 5] | `3.05 / 5` |
| **Output 3 (demo)** | Số sao làm tròn, **chỉ để hiển thị** | `★★★☆☆` |

Quy ước:
- Metric chính được tính trên **điểm thô**; điểm đã cắt chỉ báo cáo riêng.
- Input rỗng bị từ chối với thông báo `Input text is empty`.
- Văn bản dài hơn 128 token bị cắt phần sau.

## 4.2 Khi huấn luyện (training)

| | Mô tả |
|---|---|
| **Input** | File `yelp_academic_dataset_review.json` của Kaggle (JSON Lines, khoảng 5 GB). Dùng 2 trường: `text` và `stars` |
| **Nhãn** | `rating = float(stars)` trên thang gốc 1–5, không dịch chuyển hay chuẩn hóa |
| **Dữ liệu sau xử lý** | `data/processed/main/{train,val,test}.parquet` với các cột `sample_id, text, rating, text_hash, source_split, business_id, date`, kèm `manifest.json` (số lượng, fingerprint từng tập, thống kê làm sạch) |
| **Output** | Model tốt nhất `artifacts/main/<run_id>/best_model/` (trọng số safetensors, tokenizer, config, `regression_meta.json`) |

## 4.3 Khi đánh giá (evaluation)

| Output | Nội dung |
|---|---|
| `{val,test}_predictions.csv` | Mỗi review một dòng: `sample_id, y_true, y_pred_raw, y_pred_clipped, residual` |
| `{val,test}_metrics.json` | MAE, RMSE, MSE, R² (thô và đã cắt), tỷ lệ dự đoán ngoài [1, 5], Spearman, tỷ lệ lệch ≤ 0,5 và ≤ 1 sao, MAE theo từng mức sao |
| `results/main/summary/` | Bảng so sánh (`comparison.md`, `metrics.csv`, `efficiency.csv`, `head_comparison.csv`), 7 biểu đồ PNG, phân tích lỗi |

Chi tiết định dạng từng file: [Design › 5. Interfaces / APIs](../design/05_interfaces_apis.md).

---
[← 3. Target users](03_target_users.md) · [Mục lục DEFINE](README.md) · [5. Core features →](05_core_features.md)
