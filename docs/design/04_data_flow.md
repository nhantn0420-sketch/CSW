# 4. Data flow

## 4.1 Luồng tổng thể

```mermaid
flowchart TD
    A[("Kaggle JSONL<br/>6.990.280 dòng")] -->|"Lượt 1: kiểm tra dòng, hash 64-bit"| B["Danh sách ứng viên<br/>(số dòng, số sao, hash)"]
    B -->|"Lọc trùng: bỏ 15.313 bản sao<br/>và 2.713 dòng nhãn mâu thuẫn"| C["6.972.254 review duy nhất"]
    C -->|"Lấy mẫu phân tầng theo số sao, seed 42"| D["40k / 5k / 5k số dòng"]
    D -->|"Lượt 2: chỉ đọc lại các dòng đã chọn"| E[("train / val / test .parquet<br/>+ manifest.json (fingerprint)")]

    E --> F["eda.py"] --> F1[("results/main/eda/")]
    E --> G["Train baseline hoặc Transformer<br/>(chỉ dùng train + val)"]
    G --> H[("artifacts/.../best_model<br/>results/.../val_metrics.json")]
    H --> I{"Nạp lại best_model<br/>val MAE khớp?"}
    I -->|"không"| X["FAILED"]
    I -->|"có"| J["stage lock<br/>PROTOCOL_LOCK_suite.json"]
    J --> K["stage test: chạy đúng 1 lần<br/>test_predictions.csv, test_metrics.json"]
    K --> L["Tính lại metric từ CSV và đối chiếu"]
    L --> M["benchmark: efficiency.json"]
    M --> N["report.py"] --> O[("results/main/summary/<br/>bảng + 7 biểu đồ + phân tích lỗi")]
    H --> P["inference.py / demo"]
```

## 4.2 Luồng trong một lần huấn luyện Transformer

```mermaid
sequenceDiagram
    participant CLI as run_experiments / train
    participant RU as runs.py
    participant DA as data.py
    participant TR as RegressionTrainer
    participant FS as Disk / Drive

    CLI->>RU: init_run(run_id, spec)<br/>COMPLETE thì bỏ qua, RUNNING hoặc FAILED cần --resume
    CLI->>DA: load_split(train), load_split(val)
    CLI->>TR: tokenize (max 128) và fit 3 epoch
    loop mỗi epoch
        TR->>TR: train (loss MSE / Smooth L1)
        TR->>TR: evaluate val, tính MAE
        TR->>FS: lưu checkpoint-N
    end
    TR->>CLI: checkpoint có val MAE thấp nhất
    CLI->>FS: best_model/ (safetensors + tokenizer + meta)
    CLI->>FS: nạp lại best_model rồi chấm lại val
    CLI->>RU: reload_check sai lệch tối đa 0,01, train_status = COMPLETE
    CLI->>FS: xóa checkpoint trung gian, ghi efficiency.json
```

## 4.3 Luồng khi dự đoán (demo hoặc CLI)

```mermaid
flowchart LR
    U["Người dùng nhập review"] --> V{"Rỗng?"}
    V -->|có| ERR["Báo lỗi: Input text is empty"]
    V -->|không| T["Tokenizer (cắt 128 token)"]
    T --> M["Model trong best_model/"]
    M --> R["Điểm thô"]
    R --> C["Cắt về [1, 5]"]
    C --> S["Hiển thị: điểm thô, điểm đã cắt, số sao"]
```

## 4.4 Ranh giới truy cập tập test

| Bước | Được đọc tập train | Được đọc tập val | Được đọc tập test |
|---|:---:|:---:|:---:|
| data / eda | ✔ | Chỉ để kiểm tra phân bố | Chỉ để kiểm tra phân bố |
| baseline / train | ✔ | ✔ (chọn checkpoint) | ✘ |
| run_experiments `lock` | – | ✔ (ghi val MAE) | Chỉ ghi fingerprint |
| evaluate `--split test` | – | – | ✔ một lần, sau khi khóa |
| report | – | ✔ | Chỉ đọc kết quả đã lưu |

---
[← 3. Folder structure](03_folder_structure.md) · [Mục lục DESIGN](README.md) · [5. Interfaces / APIs →](05_interfaces_apis.md)
