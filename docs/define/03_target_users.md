# 3. Target users

| Nhóm người dùng | Nhu cầu | Dự án đáp ứng bằng |
|---|---|---|
| **Giảng viên và người chấm bài** | Kiểm tra bài làm đúng đề, kết quả trung thực và tái lập được | Báo cáo, protocol đánh giá có khóa, kết quả kèm fingerprint dữ liệu, 65 test tự động |
| **Thành viên nhóm và sinh viên khác** | Hiểu, chạy lại và mở rộng thực nghiệm | README, CLI có `--help`, notebook Colab, cấu hình YAML |
| **Nhà phân tích dữ liệu, doanh nghiệp F&B, nền tảng review** (người dùng tiềm năng) | Chấm điểm cảm xúc cho phản hồi **không có số sao** (bình luận, email, khảo sát); phát hiện review có số sao không khớp nội dung | Model dự đoán một điểm liên tục 1–5; API Python `load_predictor` / `predict_one`; CLI `yelp_regression.inference` |
| **Người dùng thử demo** | Nhập một review và xem điểm dự đoán ngay | Demo Gradio chạy trên máy cá nhân (`demo/app.py`) |

## Phạm vi sử dụng

- Đây là **sản phẩm học thuật** và bản demo, chưa phải dịch vụ production: không có đăng nhập, không
  có API public, demo chỉ mở trên `127.0.0.1`.
- Model chỉ áp dụng cho **review tiếng Anh**, có phong cách giống review Yelp (nhà hàng, dịch vụ).
- Điểm dự đoán dùng để **tham khảo và phân tích tổng hợp**, không nên dùng làm căn cứ duy nhất để
  đánh giá một doanh nghiệp.

---
[← 2. Problem](02_problem.md) · [Mục lục DEFINE](README.md) · [4. Input / Output →](04_input_output.md)
