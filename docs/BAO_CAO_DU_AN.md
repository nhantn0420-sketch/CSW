# Báo cáo dự án: Hồi quy điểm cảm xúc (1–5 sao) trên Yelp Reviews bằng Transformer

**Môn học:** Deep Learning · **Giảng viên:** TS. Nguyễn Thị Khánh Tiên · **Mã nguồn:** https://github.com/nhantn0420-sketch/CSW

**Nhóm thực hiện:**

| STT | Họ và tên |
|---:|---|
| 1 | Trần Nghĩa Nhân |
| 2 | Trần Trung Châu |
| 3 | Dương Ngọc Khánh Giang |
| 4 | Hà Thị Trâm Anh |
| 5 | Nguyễn Thị Kim Phương |
| 6 | Phạm Ngọc Tâm |

> Tất cả số liệu dưới đây được đọc từ kết quả thực nghiệm đã lưu trong
> [`results/main/`](../results/main/). Không có số nào được ước lượng hay chép từ nguồn khác.
> Bảng tổng hợp gốc: [`results/main/summary/comparison.md`](../results/main/summary/comparison.md).

---

## 1. Đề bài và mục tiêu

| Yêu cầu của đề | Cách nhóm thực hiện |
|---|---|
| Text Regression: dự đoán một điểm số | Dự đoán số sao **liên tục** trong khoảng 1–5 của một review Yelp |
| Dataset: Yelp Reviews (Kaggle `yelp-dataset/yelp-dataset`) | Dùng file `yelp_academic_dataset_review.json`, khoảng 7 triệu review |
| Model: Transformer Encoder (BERT → Linear regression head) | BERT-base-uncased, đầu ra là một số thực |
| Task type: Regression | Loss MSE (và Smooth L1). Metric chính là MAE; kèm RMSE, MSE, R² |
| Extension: RoBERTa vs DistilBERT | So sánh RoBERTa-base và DistilBERT-base với cùng dữ liệu và cùng siêu tham số; thêm một thí nghiệm dùng **cùng một linear head** cho cả ba encoder |

Ba câu hỏi nghiên cứu:

- **RQ1.** Transformer có giảm sai số so với baseline truyền thống (TF-IDF + Ridge) không?
- **RQ2.** BERT, RoBERTa và DistilBERT khác nhau thế nào về sai số và chi phí tính toán?
- **RQ3.** Thay MSE bằng Smooth L1 có cải thiện kết quả không?

## 2. Dữ liệu

### 2.1 Làm sạch

Pipeline đọc toàn bộ file review của Kaggle (6.990.280 dòng, không có dòng lỗi) và xử lý trùng lặp:

- Chuẩn hóa văn bản trước khi so sánh: Unicode NFKC, chữ thường, gộp khoảng trắng. Mỗi văn bản được băm bằng blake2b.
- Bỏ **15.313** review trùng hoàn toàn (cùng nội dung, cùng số sao).
- Bỏ toàn bộ **1.319 nhóm** (2.713 review) có cùng nội dung nhưng **số sao khác nhau**, vì nhãn mâu thuẫn.
- Còn lại **6.972.254** review duy nhất.

### 2.2 Chia tập

Từ tập đã làm sạch, nhóm lấy mẫu phân tầng theo số sao (seed 42):

| Tập | Số review | Vai trò |
|---|---:|---|
| Train | 40.000 | Huấn luyện |
| Validation | 5.000 | Chọn checkpoint và chọn model |
| Test | 5.000 | Đánh giá **một lần duy nhất**, sau khi đã khóa protocol |

Đã kiểm tra: không có review nào (theo ID hoặc theo nội dung đã băm) xuất hiện ở hai tập cùng lúc.

### 2.3 Phân tích khám phá (EDA)

Phân bố số sao lệch mạnh về phía 5 sao và giống nhau ở cả ba tập:

| Số sao | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Tỷ lệ (train) | 15,3 % | 7,8 % | 9,9 % | 20,8 % | 46,2 % |
| Số review (test) | 765 | 389 | 495 | 1.040 | 2.311 |

![Phân bố số sao](../results/main/eda/rating_distribution.png)

Độ dài review:
- Trung vị 74 từ, trung bình 104 từ.
- Review tiêu cực dài hơn: trung vị 95 từ ở 1 sao so với 60 từ ở 5 sao.
- Theo tokenizer của BERT, **35,9 %** review dài hơn 128 token, 11,2 % dài hơn 256 token và 1,7 % dài hơn 512 token.

Nhóm chọn `max_length = 128` để giữ chi phí huấn luyện thấp, và phân tích ảnh hưởng của việc cắt văn bản ở mục 6.

![Phân bố số token](../results/main/eda/token_length_hist.png)

## 3. Phương pháp

### 3.1 Baseline

| ID | Model | Mô tả |
|---|---|---|
| E01 | Mean | Luôn dự đoán điểm trung bình của tập train. Dùng làm mốc dưới |
| E02 | TF-IDF + Ridge | TF-IDF unigram + bigram (50.000 đặc trưng, `min_df=2`, sublinear TF), Ridge với α = 1,0 |

### 3.2 Transformer + regression head

Văn bản được tokenize, cắt ở 128 token rồi đưa qua encoder. Vector của token đầu tiên ([CLS] hoặc `<s>`) đi qua regression head để cho ra **một số thực**. Dự đoán không bị làm tròn hay cắt về [1, 5] khi tính metric chính.

Có hai loại head:

- **Head gốc của Hugging Face** (E03–E08), dùng `AutoModelForSequenceClassification` với `num_labels=1` và `problem_type="regression"`. Cấu trúc head khác nhau giữa các encoder:
  - BERT: pooler (dense + tanh) → dropout → Linear;
  - RoBERTa: dense → tanh → dropout → Linear;
  - DistilBERT: dense → ReLU → dropout → Linear.
- **Linear head đồng nhất** (E09–E11): token đầu tiên → Dropout(0,1) → `Linear(768, 1)`. Không có pooler và không có lớp ẩn, giống hệt nhau cho cả ba encoder. Thiết kế này bám sát cụm "BERT → Linear regression head" trong đề, và giúp phép so sánh RoBERTa vs DistilBERT không bị ảnh hưởng bởi khác biệt về head.

### 3.3 Siêu tham số (giống nhau cho mọi Transformer)

| Tham số | Giá trị |
|---|---|
| Pretrained | `google-bert/bert-base-uncased`, `FacebookAI/roberta-base`, `distilbert/distilbert-base-uncased` |
| max_length | 128 |
| Batch size | 8 × gradient accumulation 2 = 16 |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0,01, grad-norm clip 1,0 |
| Lịch learning rate | Warmup 10 %, sau đó giảm tuyến tính |
| Số epoch | 3 (early stopping patience 2) |
| Chọn checkpoint | Epoch có **MAE trên validation thấp nhất** |
| Loss | MSE (E03–E05, E09–E11); Smooth L1 với β = 1 (E06–E08) |
| Precision | bf16 trên GPU NVIDIA L4 (Google Colab Pro); riêng epoch 3 của E11 chạy trên Tesla T4 với bf16 giả lập |
| Seed | 42 |

### 3.4 Quy trình đánh giá (chống rò rỉ tập test)

1. Huấn luyện và chọn checkpoint **chỉ dựa trên validation**.
2. Nạp lại model tốt nhất từ đĩa và tính lại MAE trên validation. Kết quả phải khớp với giá trị lúc huấn luyện (sai lệch ≤ 0,01; thực tế ≤ 0,0003).
3. **Khóa protocol** (file `PROTOCOL_LOCK_*.json`): ghi lại danh sách run, fingerprint của tập test và tiêu chí đánh giá.
4. Chỉ sau khi khóa mới chạy test, và mỗi run được test **đúng một lần**. Code từ chối test khi chưa khóa và từ chối test lần thứ hai.
5. Một script độc lập kiểm tra lại toàn bộ:
   - mỗi run có 5.000 dự đoán, ID khớp với tập test;
   - MAE, MSE và R² tính lại từ file CSV khớp với số đã lưu.

Metric chính là **MAE trên dự đoán thô**. Dự đoán đã cắt về [1, 5] được báo cáo riêng như metric phụ.

## 4. Kết quả chính (E01–E08)

Tập test có 5.000 review; dự đoán thô; seed 42.

| ID | Model | Val MAE | **Test MAE** | Test RMSE | Test R² | Thời gian train | Latency (batch 1) | Số tham số |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | Mean | 1,2611 | 1,2613 | 1,4786 | 0,000 | – | – | 1 |
| E02 | TF-IDF + Ridge | 0,6114 | 0,6050 | 0,7701 | 0,729 | 11 s (CPU) | 0,9 ms (CPU) | 50.001 |
| E03 | BERT (MSE) | 0,4176 | 0,3968 | 0,6204 | 0,824 | 16,7 phút | 11,4 ms | 109,5 M |
| E04 | **RoBERTa (MSE)** | **0,4102** | 0,3953 | 0,6018 | 0,834 | 17,4 phút | 11,5 ms | 124,6 M |
| E05 | DistilBERT (MSE) | 0,4264 | 0,4077 | 0,6263 | 0,821 | 9,3 phút | 6,1 ms | 67,0 M |
| E06 | BERT (Smooth L1) | 0,4153 | 0,3939 | 0,6205 | 0,824 | 16,4 phút | 11,1 ms | 109,5 M |
| E07 | RoBERTa (Smooth L1) | 0,4130 | 0,3979 | 0,5967 | 0,837 | 17,5 phút | 11,6 ms | 124,6 M |
| E08 | DistilBERT (Smooth L1) | 0,4231 | 0,4048 | 0,6274 | 0,820 | 9,4 phút | 6,1 ms | 67,0 M |

- **Model được chọn: E04 (RoBERTa, MSE)**, vì có val MAE thấp nhất. Model được chọn theo validation, không theo test.
- Thời gian train và latency của Transformer đo trên GPU NVIDIA L4. Baseline chạy trên CPU, nên latency của hai nhóm không so sánh trực tiếp được.

![MAE và RMSE trên tập test](../results/main/summary/figures/test_mae_rmse.png)

Các chỉ số bổ sung trên tập test:

| Model | Tỷ lệ lệch ≤ 0,5 sao | Tỷ lệ lệch ≤ 1 sao | Spearman |
|---|---:|---:|---:|
| TF-IDF + Ridge (E02) | 49,7 % | 81,8 % | 0,788 |
| RoBERTa (E04) | 73,3 % | 90,4 % | 0,858 |

### 4.1 Trả lời các câu hỏi nghiên cứu

**RQ1. Transformer tốt hơn baseline rõ rệt.**
- Test MAE giảm từ 0,605 (Ridge) xuống 0,394–0,408, tức thấp hơn khoảng 33–35 %.
- R² tăng từ 0,73 lên 0,82–0,84.
- Model Mean có MAE 1,261, cho thấy bài toán không tầm thường.

**RQ2. BERT ≈ RoBERTa > DistilBERT; DistilBERT rẻ hơn nhiều.**
- BERT và RoBERTa gần như ngang nhau trên test (0,397 so với 0,395). RoBERTa có val MAE và RMSE thấp nhất trong các run MSE.
- DistilBERT kém hơn khoảng 0,01 MAE nhưng tiết kiệm hơn nhiều so với BERT: số tham số bằng **61 %**, thời gian train bằng khoảng **55 %**, latency bằng khoảng **54 %**.

![Đánh đổi sai số và chi phí](../results/main/summary/figures/efficiency_tradeoff.png)

**RQ3. Smooth L1 không có tác dụng nhất quán.**

| Encoder | Thay đổi val MAE | Thay đổi test MAE |
|---|---:|---:|
| BERT | −0,0023 | −0,0029 |
| RoBERTa | +0,0028 | +0,0026 |
| DistilBERT | −0,0033 | −0,0029 |

- Các thay đổi đều nhỏ và không cùng chiều giữa ba encoder.
- Smooth L1 làm giảm mạnh tỷ lệ dự đoán của RoBERTa rơi ra ngoài [1, 5]: trên validation từ 36,5 % xuống 8,2 %.

## 5. Phần mở rộng: RoBERTa vs DistilBERT với cùng linear head (E09–E11)

Ở thí nghiệm chính (E03–E05), mỗi encoder dùng head gốc của Hugging Face với cấu trúc khác nhau. Để bám sát đề ("BERT → Linear regression head") và so sánh RoBERTa với DistilBERT một cách công bằng, nhóm chạy thêm E09–E11:
- Cả ba encoder dùng **cùng một linear head**.
- Mọi thiết lập khác giữ nguyên: dữ liệu, siêu tham số, seed và loss MSE.
- Các run này có file khóa protocol riêng.
- Vì E09–E11 được thiết kế **sau khi** đã xem kết quả test của E01–E08, chúng được báo cáo như **phân tích bổ sung mang tính thăm dò**.

| Encoder | Head | ID | Val MAE | **Test MAE** | Test RMSE | Test R² | Số tham số |
|---|---|---|---:|---:|---:|---:|---:|
| BERT | gốc HF | E03 | 0,4176 | 0,3968 | 0,6204 | 0,824 | 109,5 M |
| BERT | linear | E09 | 0,4185 | 0,4001 | 0,6198 | 0,824 | 108,9 M |
| RoBERTa | gốc HF | E04 | 0,4102 | 0,3953 | 0,6018 | 0,834 | 124,6 M |
| RoBERTa | linear | E10 | **0,4006** | **0,3872** | **0,5865** | **0,843** | 124,1 M |
| DistilBERT | gốc HF | E05 | 0,4264 | 0,4077 | 0,6263 | 0,821 | 67,0 M |
| DistilBERT | linear | E11 | 0,4275 | 0,4061 | 0,6248 | 0,821 | 66,4 M |

![So sánh head gốc và linear head](../results/main/summary/figures/head_comparison.png)

Kết luận:

- **Với cùng một linear head, RoBERTa tốt hơn DistilBERT.** Val MAE thấp hơn 0,027 và test MAE thấp hơn 0,019.
  Với head gốc, khoảng cách cùng chiều (0,016 và 0,012), nên kết luận của phần mở rộng **không phụ thuộc vào loại head**.
- **Đổi head ảnh hưởng ít.** So với head gốc, linear head làm val MAE thay đổi +0,001 (BERT), −0,010 (RoBERTa) và +0,001 (DistilBERT). Với BERT và DistilBERT, mức chênh này nằm trong dao động thường gặp khi chỉ chạy một seed. Với RoBERTa, linear head đơn giản lại tốt hơn một chút.
- Linear head bỏ đi 590.592 tham số mỗi model so với head gốc (một lớp dense 768 × 768).
- E10 có val MAE thấp nhất trong cả 11 run. Tuy vậy, model chính thức theo protocol vẫn là **E04**, vì E10 thuộc phần thăm dò được thiết kế sau.

## 6. Phân tích lỗi

### 6.1 Sai số theo số sao

Test MAE theo từng mức sao:

| Model | 1★ | 2★ | 3★ | 4★ | 5★ | MAE trung bình theo lớp |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Ridge (E02) | 0,899 | 0,687 | 0,571 | 0,492 | 0,552 | 0,640 |
| BERT (E03) | 0,392 | 0,564 | 0,658 | 0,588 | 0,228 | 0,486 |
| RoBERTa (E04) | 0,308 | 0,582 | 0,677 | 0,612 | 0,235 | 0,483 |
| DistilBERT (E05) | 0,448 | 0,599 | 0,696 | 0,568 | 0,228 | 0,508 |
| RoBERTa + linear (E10) | 0,347 | 0,568 | 0,658 | 0,599 | 0,217 | 0,478 |
| DistilBERT + linear (E11) | 0,444 | 0,579 | 0,671 | 0,564 | 0,236 | 0,499 |

- Transformer dự đoán rất tốt các review cực trị (1★ và 5★) nhưng khó hơn với 2–4★.
- Với nhóm 2–4★, nhãn vốn chủ quan và mô hình hồi quy có xu hướng kéo dự đoán về gần giá trị trung bình.
- Ridge sai nhiều nhất ở 1★ (0,899): dự đoán của nó bị kéo mạnh về gần điểm trung bình của tập train (≈ 3,75 sao).
- MAE trung bình theo lớp (0,48–0,51) cao hơn MAE thường (0,39–0,41), do tập test có 46 % review 5★, nhóm dễ dự đoán nhất.

![MAE theo số sao](../results/main/summary/figures/mae_by_rating.png)

### 6.2 Các đặc điểm văn bản liên quan tới sai số (model E04)

Các cờ dưới đây được gán bằng regex hoặc theo độ dài. Chênh lệch chỉ cho thấy **mối liên hệ**, không chứng minh nguyên nhân.

| Đặc điểm | Có (n) | MAE khi có | Không có (n) | MAE khi không có |
|---|---:|---:|---:|---:|
| Số sao thật 2–4 | 1.924 | 0,623 | 3.076 | 0,253 |
| Có từ nối tương phản ("but", "however", …) | 2.585 | 0,448 | 2.415 | 0,339 |
| Bị cắt ở 128 token | 1.808 | 0,436 | 3.192 | 0,373 |
| Có từ phủ định | 3.249 | 0,409 | 1.751 | 0,371 |

Review có cảm xúc lẫn lộn (khen một ý, chê một ý) và review dài bị cắt mất phần sau là hai nhóm khó nhất.

![Thực tế và dự đoán](../results/main/summary/figures/actual_vs_predicted.png)

### 6.3 Dự đoán vượt khoảng [1, 5]

Mô hình hồi quy không bị giới hạn đầu ra:
- 20,9–36,5 % dự đoán trên validation của các run MSE E03–E05 (19,8–36,5 % nếu tính cả E09–E11) nằm ngoài [1, 5], chủ yếu là các review 5★ được dự đoán hơi lớn hơn 5.
- Cắt dự đoán về [1, 5] làm giảm MAE; ví dụ trên tập test, RoBERTa E04 giảm từ 0,395 xuống 0,339.
- Thao tác cắt không nằm trong metric chính đã định trước, nên số liệu sau khi cắt chỉ được báo cáo riêng.

## 7. Thảo luận và hạn chế

- **Chỉ chạy một seed (42).** Các chênh lệch nhỏ hơn khoảng 0,005 MAE (BERT vs RoBERTa, MSE vs Smooth L1) chưa đủ cơ sở để kết luận. Chạy thêm seed 43 và 44 sẽ cho mean ± std.
- **Cắt ở 128 token:** 36 % review bị cắt, và nhóm này có MAE cao hơn. Thử `max_length = 256` là hướng cải tiến tự nhiên, khi đó chỉ còn khoảng 11 % review bị cắt.
- **Overfitting nhẹ:** sau epoch 1, train loss giảm nhanh hơn nhiều so với validation loss. Việc chọn checkpoint theo val MAE giúp hạn chế ảnh hưởng. Epoch tốt nhất là epoch 3 cho 8/9 run Transformer; riêng E07 là epoch 1.
- **Test MAE thấp hơn val MAE khoảng 0,013–0,021** ở mọi Transformer. Đã kiểm tra không có rò rỉ dữ liệu, nên nhiều khả năng đây là dao động do lấy mẫu giữa hai tập 5.000 review.
- **Chia tập ngẫu nhiên phân tầng:** cùng một nhà hàng có thể có review ở cả train và test.
- **Chỉ dùng 50.000 / 6,97 triệu review** vì giới hạn tài nguyên GPU.
- **Phần E09–E11 là thăm dò:** được thiết kế sau khi đã thấy kết quả test của E01–E08 nên không xem là kiểm chứng độc lập. E11 bị ngắt giữa chừng trên Colab và được train tiếp từ checkpoint, nên thời gian train của E11 không so sánh được.

## 8. Kết luận

- Fine-tune Transformer encoder với regression head giải tốt bài toán dự đoán số sao Yelp: **test MAE ≈ 0,39–0,41 sao** và R² ≈ 0,82–0,84, tốt hơn khoảng 1/3 so với TF-IDF + Ridge.
- Model chính thức là **RoBERTa (E04)**: test MAE 0,395, R² 0,834.
- **RoBERTa tốt hơn DistilBERT** cả với head gốc lẫn với cùng một linear head (test MAE 0,387 so với 0,406).
- DistilBERT phù hợp khi cần mô hình nhẹ: chỉ kém khoảng 0,01–0,02 MAE nhưng nhỏ hơn và nhanh hơn gần gấp đôi.
- Thay MSE bằng Smooth L1 không mang lại cải thiện nhất quán.

## 9. Tái lập và demo

- Hướng dẫn cài đặt, chuẩn bị dữ liệu, train, đánh giá và tạo báo cáo nằm trong [README.md](../README.md). Huấn luyện chạy trên Colab qua [`notebooks/colab_runner.ipynb`](../notebooks/colab_runner.ipynb) và [`notebooks/colab_followup_linear_head.ipynb`](../notebooks/colab_followup_linear_head.ipynb).
- Demo Gradio chạy trên máy: `python demo/app.py --profile main`. Người dùng nhập một review tiếng Anh và nhận về điểm 1–5. Demo cần có thư mục `artifacts/main/<run_id>/best_model`.
- Định nghĩa và thiết kế hệ thống (theo mẫu Define & Design): [define/](define/README.md), [design/](design/README.md).
- Quy trình chi tiết: [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md). Nhật ký thực hiện và các lỗi đã sửa: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md). Nguồn tham khảo: [SOURCES.md](SOURCES.md).
- Theo điều khoản của Yelp Dataset, repo không chứa dữ liệu review, dự đoán cho từng review hay trọng số model; chỉ chứa code, tài liệu và kết quả tổng hợp.
