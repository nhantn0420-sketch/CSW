# 1. System architecture

## 1.1 Tổng quan

Hệ thống là một **pipeline học máy chạy theo lô (batch, offline)**, chia thành 4 tầng. Toàn bộ logic
nằm trong package Python `yelp_regression`; notebook Colab và demo chỉ gọi lại package này, không
chứa logic riêng.

```mermaid
flowchart LR
    subgraph EXT["Nguồn bên ngoài"]
        K[("Kaggle<br/>Yelp review JSONL ~5 GB")]
        HF[("Hugging Face Hub<br/>BERT / RoBERTa / DistilBERT")]
    end

    subgraph L1["Tầng 1 - Dữ liệu"]
        D["data.py<br/>làm sạch, lọc trùng, chia tập"]
        E["eda.py<br/>thống kê dữ liệu"]
    end

    subgraph L2["Tầng 2 - Huấn luyện (Colab GPU)"]
        B["baseline.py<br/>Mean, TF-IDF + Ridge"]
        T["train.py + modeling.py + losses.py<br/>fine-tune Transformer"]
    end

    subgraph L3["Tầng 3 - Đánh giá và báo cáo"]
        R["run_experiments.py<br/>train, lock, test"]
        V["evaluate.py + metrics.py"]
        BM["benchmark.py"]
        RP["report.py + plotting.py"]
    end

    subgraph L4["Tầng 4 - Sử dụng"]
        I["inference.py<br/>CLI + API Python"]
        G["demo/app.py<br/>Gradio 127.0.0.1"]
    end

    K --> D --> E
    D --> B
    D --> T
    HF --> T
    R --> B
    R --> T
    R --> V
    R --> BM
    V --> RP
    BM --> RP
    T --> I --> G
    B --> I

    CFG[["configs/*.yaml + config.py<br/>runs.py: status, run id, lock"]] -.-> L1
    CFG -.-> L2
    CFG -.-> L3
```

## 1.2 Kiến trúc model

```mermaid
flowchart LR
    X["Review text"] --> TOK["Tokenizer<br/>truncation 128 token"]
    TOK --> ENC["Transformer encoder (pretrained)<br/>BERT-base 12 layer / RoBERTa-base 12 layer / DistilBERT 6 layer<br/>hidden size 768"]
    ENC --> CLS["Vector của token đầu<br/>CLS (BERT, DistilBERT) hoặc s (RoBERTa)"]
    CLS --> H{"Regression head"}
    H -->|"native: head gốc HF (E03-E08)"| HN["BERT: pooler + dropout + Linear<br/>RoBERTa: dense + tanh + dropout + Linear<br/>DistilBERT: dense + ReLU + dropout + Linear"]
    H -->|"linear: đồng nhất (E09-E11)"| HL["Dropout(0.1) -> Linear(768, 1)"]
    HN --> Y["Điểm thô y_hat (số thực)"]
    HL --> Y
    Y --> L["Loss: MSE hoặc Smooth L1<br/>(so với rating 1-5)"]
```

- Đầu ra của model có dạng `[B, 1]` và được đổi thành `[B]` bằng `squeeze(-1)`. Loss kiểm tra kích
  thước tensor nên không thể bị broadcast nhầm thành `[B, B]`.
- Linear head đồng nhất ít hơn head gốc đúng 590.592 tham số, tương ứng một lớp dense 768 × 768.

## 1.3 Triển khai trên hai môi trường

| Thành phần | Máy cá nhân (Windows, RTX 3050) | Google Colab Pro (L4/T4) |
|---|---|---|
| Code | Thư mục repo, cài bằng `pip install -e .` | `dist/yelp_regression_code.zip` giải nén từ Drive |
| Dữ liệu | `data/processed/main` (copy về từ Drive) | Tải từ Kaggle API, xử lý ngay trên Colab |
| Huấn luyện | Chỉ smoke test | E01–E11 |
| Lưu trữ | `results/`, `artifacts/` | `MyDrive/CSW/...`, cấu hình qua biến môi trường `YELP_*_DIR` |
| Kiểm tra, báo cáo, demo | Có | Có (report) |

## 1.4 Các nguyên tắc thiết kế

1. **Cấu hình là nguồn sự thật duy nhất:** mọi siêu tham số nằm trong YAML; run ID là hash của cấu
   hình, nên đổi cấu hình thì tạo run mới thay vì ghi đè run cũ.
2. **Dữ liệu bất biến:** mỗi tập có fingerprint. Run nào được tạo trên một manifest khác thì bị loại
   khỏi bảng so sánh.
3. **Tách train/validation khỏi test:** chỉ `evaluate.py` được đọc tập test, và chỉ sau khi đã khóa.
4. **Mọi bước tạo file và có thể kiểm chứng:** status, metric, dự đoán, môi trường chạy đều được lưu
   lại; report chỉ đọc các file này.

---
[← Mục lục DESIGN](README.md) · [2. Modules →](02_modules.md)
