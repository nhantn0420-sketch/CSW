# 7. Technical risks

Mức độ: **Cao** = có thể làm sai kết quả hoặc dừng dự án · **TB** = gây chậm trễ · **Thấp** = bất tiện.
Cột "Đã xảy ra?" ghi những gì thực tế đã gặp trong quá trình làm.

## 7.1 Rủi ro về tính đúng đắn của kết quả

| # | Rủi ro | Mức | Cách giảm thiểu | Đã xảy ra? |
|---|---|---|---|---|
| R1 | **Rò rỉ dữ liệu:** review trùng nằm ở cả train và test | Cao | Lọc trùng trên toàn bộ dữ liệu trước khi chia; kiểm tra trùng theo ID và hash giữa các tập (= 0); có test tự động | Không (số trùng đo được = 0) |
| R2 | **Nhãn mâu thuẫn:** cùng văn bản nhưng khác số sao | TB | Bỏ toàn bộ các nhóm như vậy (1.319 nhóm, 2.713 dòng) | Đã xử lý |
| R3 | **"Nhìn trộm" tập test:** chọn model dựa trên kết quả test | Cao | Chỉ chọn theo validation; khóa protocol; code từ chối test khi chưa khóa và từ chối test lần hai | Không. Phần follow-up thiết kế sau khi đã thấy kết quả test nên được ghi nhãn "thăm dò" |
| R4 | **Lỗi kích thước tensor:** `[B,1]` và `[B]` broadcast thành `[B,B]`, loss sai mà không báo lỗi | Cao | `squeeze(-1)`; loss kiểm tra kích thước; test riêng cho batch 1 | Không |
| R5 | **transformers 5 không nạp đúng LayerNorm** khi khôi phục checkpoint tốt nhất (tên `gamma/beta`) | Cao | Nạp lại checkpoint bằng `from_pretrained`; luôn nạp lại model từ đĩa rồi chấm lại val (sai lệch ≤ 0,01) | **Có**, phát hiện ở smoke test và đã sửa; có test hồi quy |
| R6 | transformers 5 thay đổi API: bỏ `warmup_ratio`, đổi cách chia loss khi dùng gradient accumulation, `model_revision` trả về None | TB | Xử lý tương thích theo phiên bản; đặt rõ cờ `loss_is_scaled_for_ga`; đọc commit từ cache | **Có**, đã sửa |
| R7 | **Bịa hoặc trộn lẫn kết quả** (ví dụ chép số từ nguồn khác, trộn số thô với số đã cắt) | Cao | Report chỉ đọc từ file đã lưu; run sai manifest bị loại; tính lại metric từ CSV; ghi `NOT_RUN` cho cái chưa chạy | Không |
| R8 | **Chỉ chạy một seed:** chênh lệch nhỏ có thể do ngẫu nhiên | TB | Báo cáo mang tính mô tả; đề xuất chạy thêm seed 43 và 44 (M11) | Còn mở |

## 7.2 Rủi ro về hạ tầng và tài nguyên

| # | Rủi ro | Mức | Cách giảm thiểu | Đã xảy ra? |
|---|---|---|---|---|
| R9 | **Hết VRAM** (RTX 3050 6 GB) | TB | Batch 8 × grad accumulation 2, `max_length = 128`; tự giảm batch và tăng accumulation khi gặp lỗi OOM; train chính trên Colab | Không (không lần nào phải giảm batch) |
| R10 | **Hết RAM hoặc ổ đĩa** với file 5 GB | TB | Đọc 2 lượt streaming; chỉ giữ hash 64-bit; trọng số model để trên Drive | Không |
| R11 | **Phiên Colab bị ngắt** giữa lúc train | TB | Checkpoint lưu trên Drive; `--resume`; `status.json` = RUNNING bắt buộc người dùng chạy tiếp có chủ đích | **Có**: E11 bị ngắt, đã chạy tiếp từ `checkpoint-5000` |
| R12 | **GPU Colab thay đổi** (A100/L4 hết chỗ, chỉ còn T4); bf16 trên T4 chỉ là giả lập | TB | Chỉ dùng bf16 khi GPU hỗ trợ phần cứng (compute capability ≥ 8), fp16 trên T4; ghi GPU vào `status.json`; chỉ so sánh hiệu năng trên cùng GPU | **Có**: lần chạy E11 trên T4 dùng bundle cũ nên vẫn chạy bf16 giả lập; kết quả vẫn hợp lệ; đã sửa trong code |
| R13 | **Tải model từ Hugging Face lỗi** (Xet bị treo, mất DNS) | TB | Tải bằng `curl -C -` (tải tiếp được), kiểm tra SHA-256, chạy với `HF_HUB_OFFLINE=1`; run lỗi phải chạy lại bằng `--resume` | **Có**, đã xử lý |
| R14 | **Xung đột thư viện** (pandas biên dịch với numpy 1.x; pip hạ cấp numpy) | Thấp | Dùng venv riêng; ghi phiên bản trong `requirements-lock.txt` | **Có**, đã sửa |
| R15 | Console Windows dùng mã cp1252 nên lỗi in tiếng Việt và ký tự đặc biệt | Thấp | Ép stdout UTF-8 trong `setup_logging` | **Có**, đã sửa |

## 7.3 Rủi ro về pháp lý và bảo mật

| # | Rủi ro | Mức | Cách giảm thiểu | Đã xảy ra? |
|---|---|---|---|---|
| R16 | **Vi phạm điều khoản Yelp** khi đưa review lên repo public | Cao | `.gitignore` chặn `data/`, file dự đoán và file ví dụ lỗi; report mặc định không xuất văn bản review; kiểm tra danh sách file trước mỗi lần push | Không |
| R17 | **Lộ token Kaggle hoặc email cá nhân** | Cao | Token chỉ lưu trong Colab Secrets; `kaggle.json`, `.env`, `*.token` bị chặn trong `.gitignore`; commit bằng email noreply của GitHub | Không có trong repo |
| R18 | **Vi phạm giấy phép** của mã nguồn tham khảo | TB | Repo có giấy phép MIT: chỉ tham khảo, có ghi công; repo không có giấy phép: không sao chép code | Không |

## 7.4 Hạn chế còn lại của model

| Hạn chế | Ảnh hưởng | Hướng xử lý |
|---|---|---|
| 36 % review bị cắt ở 128 token | MAE của nhóm này 0,436 so với 0,373 | Thử `max_length = 256` (khoảng 11 % bị cắt) |
| Nhãn 2–4★ chủ quan | MAE 0,62 so với 0,25 ở 1★/5★ | Phân tích thêm; có thể kết hợp thêm loss có thứ tự |
| Dự đoán vượt khoảng [1, 5] | 20,9–36,5 % dự đoán trên val của các run MSE E03–E05 (19,8–36,5 % nếu tính cả E09–E11) | Báo cáo riêng số liệu khi cắt; có thể thêm sigmoid co giãn (cần thực nghiệm mới) |
| Chỉ dùng 50k / 6,97 triệu review | Có thể chưa tận dụng hết dữ liệu | Tăng dữ liệu khi có GPU mạnh hơn |

---
[← 6. Milestones](06_milestones.md) · [Mục lục DESIGN](README.md) · [Báo cáo kết quả →](../BAO_CAO_DU_AN.md)
