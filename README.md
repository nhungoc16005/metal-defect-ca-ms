# Phân loại khuyết tật bề mặt thép

Đồ án nhóm 4 thành viên xây dựng và đánh giá mô hình phân loại 6 lớp khuyết tật bề mặt thép: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches` (thứ tự nhãn 0–5).

Dự án so sánh MobileNetV2, CBAM-MobileNetV2 và kiến trúc đề xuất CA-MS-MobileNetV2, kết hợp tiền xử lý ảnh, đánh giá và giải thích dự đoán.

## Dữ liệu

Bộ dữ liệu đã xử lý dùng chung: [Metal Defect Processed v1 trên Kaggle](https://www.kaggle.com/datasets/nhngcphan/metal-defect-processed-v1).

Lưu dữ liệu tải về trong `data/` khi chạy cục bộ. Dữ liệu và trọng số mô hình không được đưa vào Git; hình minh họa và báo cáo trong `reports/` được theo dõi bằng Git.

## Phân chia công việc

| Gói | Phạm vi phụ trách | File và thư mục chính | Nhánh làm việc |
| --- | --- | --- | --- |
| 01 | Dữ liệu, ROI, tiền xử lý và sinh dữ liệu kiểm thử nhiễu; Hình 1–2 | `src/datasets/`: `transforms.py`, `steel_dataset.py`, `roi_extractor.py`; `src/engine/stress_generator.py`; `reports/` | `feat/data-pipeline` |
| 02 | MobileNetV2 baseline, CBAM và huấn luyện | `configs/default.yaml`; `src/models/mobilenet_v2_base.py`, `cbam_mobilenet_v2.py`; `src/engine/trainer.py` | `feat/baseline-cbam` |
| 03 | Kiến trúc CA-MS, ablation và Hình 3 | `src/models/coordinate_attention.py`, `ca_ms_mobilenet_v2.py`, `factory.py`; `reports/` | `feat/ca-ms-model` |
| 04 | Đánh giá, XAI, demo, Hình 4–8 và tổng hợp báo cáo | `src/evaluation/`; `notebooks/01_Train_Pipeline.ipynb`, `02_Demo_Upload_Inspect.ipynb`; `reports/` | `feat/eval-demo` |

## Khung thư mục ban đầu

```text
.
├── README.md
├── .gitignore
├── configs/
│   └── .gitkeep
├── notebooks/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── datasets/
    │   └── __init__.py
    ├── models/
    │   └── __init__.py
    ├── engine/
    │   └── __init__.py
    └── evaluation/
        └── __init__.py
```

Đây là khung tích hợp chung trên `main`. Các file triển khai trong bảng phân công sẽ được bổ sung trên nhánh của từng gói rồi tích hợp qua pull request. `reports/` lưu Hình 1–8 (PNG/PDF) và báo cáo.
