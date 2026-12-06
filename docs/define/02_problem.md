# 2. Problem

## 2.1 Đề bài gốc

> **Text Regression (Readability or Sentiment Score).** Goal: predict a numerical score.
> Dataset: IMDb or Yelp Reviews with scores. Model: Transformer Encoder (BERT → Linear regression head).
> Task type: Regression. Extension: try RoBERTa vs. DistilBERT.
> Dataset: https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset

## 2.2 Phát biểu bài toán

Cho một review tiếng Anh trên Yelp, hãy **dự đoán số sao (1–5) mà người viết đã chấm**, dưới dạng
**một số thực liên tục** (ví dụ 4,37), chỉ dựa vào nội dung văn bản.

Về mặt hình thức, cần học hàm `f: văn bản → ℝ` sao cho sai số tuyệt đối trung bình |f(x) − y| trên dữ
liệu chưa thấy là nhỏ nhất. Ở đây `y ∈ {1, 2, 3, 4, 5}` là số sao thật.

## 2.3 Vì sao làm hồi quy mà không làm phân loại 5 lớp?

- Số sao có **thứ tự** và **khoảng cách**: đoán nhầm 5★ thành 4★ ít sai hơn đoán thành 1★. Hồi quy với
  MSE hoặc MAE phạt đúng theo khoảng cách đó, còn cross-entropy của phân loại coi mọi lỗi là như nhau.
- Đầu ra liên tục mang thêm thông tin: 3,5 cho biết review nằm giữa 3★ và 4★.
- Đề bài yêu cầu rõ *Task type: Regression* với *Linear regression head*.

## 2.4 Những điểm làm bài toán khó

| Thách thức | Ví dụ / số liệu |
|---|---|
| Nhãn lệch mạnh | 46 % review là 5★, chỉ 7,8 % là 2★ |
| Nhãn chủ quan | Cùng một trải nghiệm "tạm được", người này chấm 3★, người khác chấm 4★ |
| Cảm xúc lẫn lộn | "Great pizza but the service was painfully slow." |
| Review dài | 36 % review dài hơn 128 token, nên phải cắt bớt |
| Dữ liệu lớn | File gốc khoảng 5 GB với khoảng 7 triệu review, lớn hơn mức RAM máy cá nhân xử lý thoải mái |
| Trùng lặp và nhãn mâu thuẫn | 15.313 review trùng hoàn toàn; 1.319 nhóm có cùng nội dung nhưng số sao khác nhau |

## 2.5 Câu hỏi nghiên cứu

- **RQ1.** Transformer có giảm sai số so với baseline truyền thống (TF-IDF + Ridge) không?
- **RQ2.** BERT, RoBERTa và DistilBERT khác nhau thế nào về sai số và chi phí tính toán? (Phần mở rộng của đề.)
- **RQ3.** Thay loss MSE bằng Smooth L1 có cải thiện kết quả không?

---
[← 1. Project name](01_project_name.md) · [Mục lục DEFINE](README.md) · [3. Target users →](03_target_users.md)
