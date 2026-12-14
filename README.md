# Phân loại Bệnh lý về Răng bằng Máy học (Dental Disease Classification)

Đồ án môn học **CS114 – Máy học (Machine Learning)**, Trường Đại học Công nghệ Thông tin – ĐHQG-HCM (UIT).  
Dự án xây dựng quy trình **Supervised Classification** (phân loại đa lớp có giám sát) trên ảnh chụp cận cảnh răng và nướu cho **5 nhóm bệnh lý**, đồng thời đối chiếu công bằng giữa ba hướng tiếp cận: **Handcrafted Features + Classical ML** (KNN, SVM), **Custom CNN** (huấn luyện từ đầu) và **Transfer Learning** (ResNet18), đi kèm ứng dụng **Web Demo** kiểm thử trực quan.

---

## Thành viên thực hiện

| Họ và tên | MSSV | Đơn vị |
| :--- | :--- | :--- |
| **Bùi Thiên Long** | 24520994 | Khoa Khoa học Máy tính, UIT – ĐHQG-HCM |
| **Nguyễn Đức Bảo Long** | 24521003 | Khoa Khoa học Máy tính, UIT – ĐHQG-HCM |

---

## Bộ dữ liệu & Quy trình Tiền xử lý

* **Nguồn dữ liệu:** Kaggle (`mohamedmahmoud153/dental-diseases`), gồm **10.357 ảnh** ban đầu thuộc 5 lớp bệnh lý.
* **Lọc trùng lặp chống Data Leakage:** Áp dụng quy trình 3 tầng (**MD5**, **dHash**, **pHash**) trên cả ảnh gốc và ảnh lật ngang, loại bỏ **2.476 ảnh** trùng/gần trùng ($23{,}9\%$), giữ lại **7.881 ảnh sạch** độc lập hoàn toàn giữa các tập.
* **Chia dữ liệu (Stratified Split, `seed=42`):** **70% Train** (5.516 ảnh) / **15% Val** (1.182 ảnh) / **15% Test** (1.183 ảnh).

| Lớp bệnh lý (Class) | Mô tả lâm sàng | Tổng mẫu sạch | Train (70%) | Val (15%) | Test (15%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mouth Ulcer** | Vết loét tròn/bầu dục, đáy trắng vàng, viền đỏ | 2.511 | 1.758 | 376 | 377 |
| **Caries** | Đốm hoặc lỗ sâu màu nâu/đen trên thân răng | 2.360 | 1.652 | 354 | 354 |
| **Tooth Discoloration** | Men răng ngả vàng, xám hoặc ố màu diện rộng | 1.818 | 1.272 | 273 | 273 |
| **Gingivitis** | Viền nướu sưng đỏ, phù nề quanh cổ răng | 676 | 473 | 101 | 102 |
| **Hypodontia** | Khoảng trống khuyết răng trên cung hàm | 516 | 361 | 78 | 77 |
| **Tổng cộng** | | **7.881** | **5.516** | **1.182** | **1.183** |

---

## Phương pháp & Kết quả Thực nghiệm

### 1. Các hướng tiếp cận
* **Baseline (OpenCV Color-Only):** Phân loại đối chứng bằng `NearestCentroid` chỉ sử dụng 101 đặc trưng màu sắc.
* **Handcrafted Features (273 chiều) + KNN / SVM:** Trích xuất thủ công **101** đặc trưng màu sắc (HSV, CIELAB kèm khử điểm lóa flash $L^* > 245$), **144** đặc trưng hình dạng (**HOG**), **18** đặc trưng độ nhám bề mặt (**Uniform LBP**) và **10** đặc trưng kết cấu (**GLCM Haralick**) sau bước tăng tương phản cục bộ **CLAHE**.
* **Custom CNN (Scratch):** Mạng tích chập tự xây gồm **4 Conv Blocks** (`Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d`) kết hợp **Global Average Pooling (GAP)** ($\sim 1{,}21\text{M}$ tham số), khởi tạo trọng số **Kaiming He**, tối ưu bằng **AdamW**, **Cosine Annealing**, **Dropout** hai tầng và **Label Smoothing**.
* **ResNet18 (Transfer Learning):** Tinh chỉnh hai giai đoạn (**Two-stage Fine-tuning**) từ trọng số tiền huấn luyện ImageNet với `WeightedRandomSampler`, Differential Learning Rates, Gradient Clipping và Label Smoothing.

### 2. Bảng kết quả trên tập Test độc lập (1.183 mẫu)

| Mô hình | Cấu hình tối ưu | Test Accuracy | Macro-F1 |
| :--- | :--- | :---: | :---: |
| **OpenCV Color-Only** | `NearestCentroid` (101d Color Features) | 42,27% | 0,3717 |
| **SVM (RBF, OvO)** | 273d Handcrafted Features ($C=10, \gamma=0{,}005$, `balanced`) | 87,57% | 0,8808 |
| **KNN ($k=3$)** | 273d Handcrafted Features (Manhattan $L_1$, `distance`, Train $\times 3$) | 89,26% | 0,8815 |
| **Custom CNN (Scratch)** | 4 Conv Blocks + GAP + Dropout(0.4/0.2) + AdamW | 96,87% | 0,9548 |
| **ResNet18 (Fine-tune)** | Two-stage Fine-tuning + Dropout(0.3) + Label Smoothing(0.1) | **98,90%** | **0,9832** |

---

## Cấu trúc thư mục

```text
CS114.R11_Dental-desease-classification/
├── main.ipynb                      # Toàn bộ pipeline: lọc trùng, EDA, trích đặc trưng, huấn luyện & đánh giá
├── README.md                       # Tài liệu mô tả dự án
└── Dental diseases_Model/          # Ứng dụng Web Demo & trọng số các mô hình đã huấn luyện
    ├── server-v2.py                # Backend API phục vụ suy luận (Inference) đa mô hình
    ├── model_tester-v2.html        # Giao diện Web tải ảnh lên và so sánh dự đoán trực quan
    ├── resnet18_finetune/          # Trọng số & cấu hình ResNet18 Fine-tuned
    ├── svm_handcrafted/            # Mô hình SVM & bộ chuẩn hóa StandardScaler
    ├── knn_handcrafted/            # Mô hình KNN & bộ chuẩn hóa StandardScaler
    └── opencv_color_only/          # Mô hình đối chứng OpenCV NearestCentroid
```

---

## Hướng dẫn chạy Web Demo kiểm thử mô hình

1. **Clone repository về máy:**
   ```bash
   git clone [https://github.com/FerrdeLance/CS114.R11_Dental-desease-classification.git](https://github.com/FerrdeLance/CS114.R11_Dental-desease-classification.git)
   cd CS114.R11_Dental-desease-classification
   ```

2. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install torch torchvision scikit-learn opencv-python pillow numpy flask flask-cors
   ```

3. **Khởi chạy Backend Server và mở giao diện kiểm thử:**
   ```bash
   cd "Dental diseases_Model"
   python server-v2.py
   ```
   Sau khi server khởi động, mở trực tiếp file **`model_tester-v2.html`** bằng trình duyệt web để tải ảnh răng/nướu lên và xem kết quả phân loại từ từng mô hình.
