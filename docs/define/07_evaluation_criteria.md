# 7. Evaluation criteria

## 7.1 Metric về độ chính xác

Mọi metric tính trên thang gốc 1–5 với **dự đoán thô** (không làm tròn, không cắt).

| Metric | Công thức / ý nghĩa | Vai trò |
|---|---|---|
| **MAE** | Trung bình \|ŷ − y\|: lệch trung bình bao nhiêu sao | **Metric chính**, dùng để chọn model |
| RMSE | √(trung bình (ŷ − y)²): phạt nặng các lỗi lớn | Phụ |
| MSE | Trung bình (ŷ − y)²; cũng là loss khi huấn luyện | Phụ |
| R² | 1 − SSE/SST: tỷ lệ phương sai được giải thích (Mean predictor có R² ≈ 0) | Phụ |
| MAE theo từng mức sao | MAE riêng cho 1★…5★ và trung bình theo lớp | Đánh giá trên dữ liệu lệch |
| Spearman; tỷ lệ lệch ≤ 0,5 và ≤ 1 sao | Độ đúng thứ tự; độ chính xác dễ hiểu với người đọc | Bổ sung |
| Metric khi cắt về [1, 5]; tỷ lệ dự đoán ngoài khoảng | Báo cáo **riêng**, không trộn với số liệu thô | Bổ sung |

## 7.2 Metric về hiệu năng

Thời gian train, latency với batch 1 (median và p95, chỉ model và end-to-end), throughput, số tham
số, kích thước model, VRAM đỉnh.

Chỉ so sánh các con số đo **trên cùng một thiết bị**.

## 7.3 Quy tắc đánh giá (protocol)

1. Chọn checkpoint và chọn model **chỉ dựa trên validation MAE**.
2. Khóa protocol (`PROTOCOL_LOCK_<suite>.json`) trước khi chạm vào tập test.
3. Mỗi run được test **đúng một lần**; code từ chối test lần hai và từ chối test khi chưa khóa.
4. Tính lại metric từ file CSV dự đoán và đối chiếu với file JSON; số dòng và ID phải khớp với manifest.
5. Chỉ có một seed (42), nên chênh lệch nhỏ chỉ được mô tả, không kết luận có ý nghĩa thống kê.

## 7.4 Tiêu chí hoàn thành

| Tiêu chí | Ngưỡng | Kết quả |
|---|---|---|
| Đúng đề: BERT → regression head, có so sánh RoBERTa vs DistilBERT | Có đủ | Đạt: E03–E05, E09–E11 |
| Transformer tốt hơn baseline | Test MAE thấp hơn TF-IDF + Ridge (0,605) | Đạt: 0,387–0,408 |
| Model có ích hơn đoán bừa | R² > 0 và MAE thấp hơn Mean (1,261) | Đạt: R² 0,82–0,84 |
| Tuân thủ protocol | Có file khóa trước lần test đầu; mỗi run test 1 lần | Đạt: 3 file khóa, 11/11 run |
| Model nạp lại từ đĩa khớp khi train | \|Δ val MAE\| ≤ 0,01 | Đạt: ≤ 0,0003 |
| Chất lượng phần mềm | Test tự động pass, không cần mạng | Đạt: 65/65 test |
| Tái lập được | README, cấu hình, phiên bản thư viện, fingerprint dữ liệu, run ID | Đạt |
| Có demo | Nhập review, nhận điểm | Đạt: demo Gradio |

Số liệu chi tiết: [BAO_CAO_DU_AN.md](../BAO_CAO_DU_AN.md) và [results/main/summary/comparison.md](../../results/main/summary/comparison.md).

---
[← 6. Technology constraints](06_technology_constraints.md) · [Mục lục DEFINE](README.md) · [Phần 2 — DESIGN →](../design/README.md)
