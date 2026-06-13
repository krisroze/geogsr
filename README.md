# GeoGSR — Bot Dự Đoán Vị Trí Ảnh Google Street View

GeoGSR dự đoán tọa độ địa lý (vĩ độ, kinh độ) trực tiếp từ ảnh Google Street View, sử dụng mô hình kết hợp (ensemble) giữa CNN được tinh chỉnh và bộ hồi quy KNN dựa trên histogram màu.

---

## Cấu trúc thư mục

```
geogsr/
├── data/                   ← đặt dataset vào đây (xem phần Cài đặt)
│   ├── coords.csv
│   ├── 0.png
│   ├── 1.png
│   └── ...
├── models/                 ← tự động tạo khi chạy pipeline.py
│   ├── geogsr_cnn.keras
│   ├── geogsr_knn.pkl
│   └── geogsr_stats.npz
├── pipeline.py             ← huấn luyện toàn bộ và lưu mô hình
├── demo.py                 ← chạy suy luận trên ảnh Street View thực
├── requirements.txt
└── README.md
```

---

## Cài đặt

### 1. Clone hoặc tải thư mục về máy

```bash
git clone <your-repo-url>
cd geogsr
```

### 2. Tạo môi trường ảo

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Tải dataset

Truy cập https://www.kaggle.com/datasets/paulchambaz/google-street-view và tải dataset về.  
Giải nén và đặt nội dung trực tiếp vào thư mục `data/` theo cấu trúc sau:

```
data/
├── coords.csv
├── 0.png
├── 1.png
└── ...   (tổng cộng 10 000 ảnh)
```

Hoặc dùng Kaggle CLI:

```bash
pip install kaggle
kaggle datasets download paulchambaz/google-street-view -p data/ --unzip
```

Cần có file token `~/.kaggle/kaggle.json` (tải từ kaggle.com → Account → API).

---

## Huấn luyện

```bash
python pipeline.py
```

Script chạy tự động 4 giai đoạn:

1. **Huấn luyện đầu CNN** — đóng băng toàn bộ MobileNetV2, chỉ huấn luyện phần đầu hồi quy (Adam lr=1e-3, tối đa 30 epoch, early stopping patience=5)
2. **Tinh chỉnh có chọn lọc** — mở băng 20 lớp trên cùng của MobileNetV2, huấn luyện lại với lr=1e-6 (tối đa 10 epoch, early stopping patience=3)
3. **Huấn luyện KNN** — bộ hồi quy K láng giềng gần nhất trên histogram màu 12³ bin (k=7, có trọng số theo khoảng cách, metric Manhattan)
4. **Đánh giá ensemble** — trung bình đều giữa dự đoán CNN và KNN, in MAE theo đơn vị độ

Các file mô hình được lưu vào thư mục `models/`.

Thời gian dự kiến: ~30–60 phút với GPU, ~2–4 giờ với CPU cho toàn bộ 10 000 ảnh.

---

## Demo

Demo tải ảnh Street View thực từ Google API và hiển thị kết quả dự đoán của CNN, KNN và ensemble cạnh nhau.

### Lấy API key Street View

1. Truy cập https://console.cloud.google.com
2. Tạo project → bật **Street View Static API**
3. Tạo API key trong mục Credentials

### Chạy demo

```bash
export GSV_API_KEY="your_key_here"   # Windows: set GSV_API_KEY=your_key_here
python demo.py
```

Kết quả hiển thị trực tiếp và được lưu vào `demo_results.png`.

---

## Các phương pháp học máy

### Transfer learning — MobileNetV2 (Buổi 10–11)

Sử dụng MobileNetV2 đã được huấn luyện trước trên ImageNet. Phần đầu hồi quy tùy chỉnh ánh xạ đặc trưng đã gộp sang tọa độ `(lat, lon)` được chuẩn hóa qua hàm kích hoạt sigmoid, sau đó được khôi phục về giá trị thực bằng min/max của dataset.

```
MobileNetV2 → GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.3) → Dense(128, ReLU) → Dense(2, sigmoid)
```

- **Hàm mất mát:** MSE
- **Metric:** `denormalized_mae` — MAE tính trong không gian độ, dễ đọc như sai số địa lý thực tế

### Tinh chỉnh mô hình (Buổi 7, 11)

Giai đoạn 1 đóng băng toàn bộ base để chỉ huấn luyện phần đầu. Giai đoạn 2 mở băng 20 lớp trên cùng và dùng learning rate nhỏ hơn 1000 lần để tinh chỉnh các đặc trưng ngữ nghĩa cấp cao mà không làm hỏng các bộ phát hiện cạnh cấp thấp.

### Hồi quy KNN (Buổi 5)

Mỗi ảnh được biểu diễn bằng histogram màu BGR 3 chiều được chuẩn hóa (12 bin/kênh = 1 728 đặc trưng). Hai mô hình `KNeighborsRegressor` (một cho mỗi tọa độ) bỏ phiếu theo trọng số khoảng cách với k=7 láng giềng gần nhất và metric Manhattan.

### Ensemble (Buổi 7)

Trung bình đơn giản giữa dự đoán CNN và KNN. Hai nhánh nắm bắt các tín hiệu khác nhau — đặc trưng ngữ nghĩa sâu và bảng màu tổng thể — nên sai số của chúng phần nào độc lập, và việc lấy trung bình giúp giảm phương sai.

---

## Chỉ số đánh giá

Tất cả sai số tính theo **độ**. Tham khảo nhanh:

| Sai số | Khoảng cách tương đương |
|--------|------------------------|
| 0,01°  | ~1 km                  |
| 0,1°   | ~11 km                 |
| 1,0°   | ~111 km                |

Chỉ số chính: `Combined MAE = (MAE_lat + MAE_lon) / 2` tính trên tập validation 20%.
