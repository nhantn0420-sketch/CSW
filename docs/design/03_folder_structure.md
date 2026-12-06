# 3. Folder structure

```text
CSW/
├── README.md                      Hướng dẫn cài đặt, chạy, Colab, xử lý sự cố
├── PROJECT_PLAN_YELP_REGRESSION.md  Kế hoạch ban đầu của dự án
├── THIRD_PARTY_NOTICES.md         Giấy phép của mã nguồn tham khảo
├── pyproject.toml                 Khai báo package yelp-regression
├── requirements.txt               Thư viện cần cài
├── requirements-lock.txt          Phiên bản thư viện đã kiểm thử
├── .gitignore                     Chặn dữ liệu, trọng số, token
│
├── configs/                       Cấu hình theo profile
│   ├── smoke.yaml                 Dữ liệu giả 100/25/25, 5 bước, chỉ kiểm tra pipeline
│   ├── pilot.yaml                 Tập con 8k/1k/1k của main, kiểm tra GPU
│   └── main.yaml                  Thực nghiệm chính 40k/5k/5k
│
├── src/yelp_regression/           Package chính (16 module, xem 2. Modules)
├── tests/                         65 test offline (pytest)
├── demo/app.py                    Demo Gradio
├── notebooks/
│   ├── colab_runner.ipynb         Colab: tải dữ liệu, chạy E01–E08, khóa, test, tạo report
│   └── colab_followup_linear_head.ipynb  Colab: follow-up E09–E11
├── scripts/
│   ├── make_colab_bundle.py       Đóng gói code thành dist/yelp_regression_code.zip
│   └── build_colab_notebook.py    Sinh 2 notebook ở trên
│
├── docs/
│   ├── README.md                  Mục lục tài liệu
│   ├── define/                    Phần 1 — DEFINE (7 mục)
│   ├── design/                    Phần 2 — DESIGN (7 mục)
│   ├── BAO_CAO_DU_AN.md           Báo cáo kết quả
│   ├── EXPERIMENT_PROTOCOL.md     Protocol đánh giá
│   ├── IMPLEMENTATION_STATUS.md   Nhật ký thực hiện, lỗi đã sửa
│   └── SOURCES.md                 Nguồn tham khảo
│
├── data/                          [không đưa lên Git]
│   ├── raw/                       yelp_academic_dataset_review.json (Kaggle)
│   └── processed/<profile>/       train/val/test.parquet, manifest.json, split_statistics.csv
├── artifacts/<profile>/<run_id>/  [không đưa lên Git] best_model/ hoặc baseline.joblib
├── results/<profile>/
│   ├── <run_id>/                  [không đưa lên Git] status, metric, dự đoán, lịch sử train
│   ├── PROTOCOL_LOCK_<suite>.json [không đưa lên Git] file khóa protocol
│   ├── eda/                       [có trên Git] thống kê và hình EDA
│   └── summary/                   [có trên Git] bảng, biểu đồ, so sánh (trừ file ví dụ lỗi)
└── dist/                          [không đưa lên Git] bundle zip cho Colab
```

## Quy ước

- Mọi file sinh ra đều nằm dưới `data/`, `artifacts/`, `results/`, `dist/`, tách khỏi mã nguồn. Có thể
  chuyển các thư mục này sang Google Drive bằng biến môi trường `YELP_DATA_DIR`, `YELP_ARTIFACTS_DIR`,
  `YELP_RESULTS_DIR`.
- Thư mục của một run có tên là run ID, ví dụ `E04_roberta_mse_s42_4199ddac`:
  - `E04` là mã thí nghiệm;
  - `roberta` là model; thêm hậu tố `-linhead` nếu dùng linear head;
  - `mse` là loss;
  - `s42` là seed;
  - 8 ký tự cuối là hash của toàn bộ cấu hình.
- Chỉ đưa lên Git: code, tài liệu, và kết quả **tổng hợp** (`results/main/{eda,summary}`). Theo điều
  khoản Yelp, không đưa lên dữ liệu, dự đoán cho từng review hay trọng số model.

---
[← 2. Modules](02_modules.md) · [Mục lục DESIGN](README.md) · [4. Data flow →](04_data_flow.md)
