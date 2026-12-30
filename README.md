# Theo dõi vị trí bàn chân và lập bản đồ nhiệt cầu lông đơn

Hệ thống thị giác máy tính tự động phát hiện vận động viên đánh đơn ở nửa sân gần máy quay, định vị điểm chạm sân của bàn chân trên mặt sân chuẩn BWF **5,18 m × 6,70 m**, làm mượt quỹ đạo và lập **bản đồ nhiệt mật độ thời gian lưu trú (dwell-time heatmap)** theo đơn vị mét trong cửa sổ mục tiêu 600 giây.

Hệ thống tự huấn luyện mô hình phát hiện hai lớp (`player` và `foot`) bằng **YOLO26m** kết hợp biến đổi phối cảnh **Homography** và lọc **Kalman**, **không** sử dụng thư viện ước lượng tư thế dựng sẵn hay ByteTrack.

- [Trọng số mô hình đã huấn luyện (`best.pt`)](models/best.pt) · [Thông tin mô hình](models/MODEL_CARD.md)
- [Biểu đồ huấn luyện Colab](training/runs/singles_yolo26m_960/results.svg) · [Thư mục minh chứng số liệu](report/evidence)

## Kết quả chính trên hai đoạn kiểm chứng 600 giây

| Chỉ tiêu | China Masters 2025 | BWF 2020 (đối chứng vận hành) |
|---|---:|---:|
| Thời gian nguồn | [360, 960) s (30 fps) | [505, 1.105) s (25 fps) |
| Sai số hiệu chuẩn (Fit / Check) | 1,06 px / 0,97 px (0,0236 m) | 0,40 px / 0,63 px (0,0087 m) |
| Thời gian quan sát hợp lệ | 192,47 s (32,08%) | 143,87 s (23,98%) |
| Thời gian thấy ít nhất một giày | 187,47 s | 133,07 s |
| Đoạn có giày liên tục dài nhất | 16,73 s | 3,87 s |
| Quãng đường di chuyển | 282,04 m | 253,25 m |
| Tốc độ di chuyển trung bình | 1,561 m/s | 1,984 m/s |
| Tỷ lệ tập trung ở giữa sân | 81,16% thời gian hợp lệ | 77,02% thời gian hợp lệ |

![Bản đồ nhiệt mật độ thời gian tại China Masters 2025](report/evidence/cm25/heatmap.png)

*Minh họa khác:* [Bản đồ khi di chuyển tích cực](report/evidence/cm25/heatmap_active.png) · [Lưới kiểm tra hiệu chuẩn sân](report/evidence/cm25/overlay.png) · [Thống kê 6 vùng sân](report/evidence/cm25/zones.csv)

## Cấu trúc thư mục tinh gọn

- `src/`: Mã nguồn xử lý cốt lõi (hiệu chuẩn sân, lọc cảnh quay, phát hiện đối tượng, quy đổi mét, lọc Kalman, bản đồ nhiệt, kết xuất video).
- `scripts/`: Công cụ dòng lệnh (`calibrate`, `analyze`, `render`, `verify`, `check_snapshot`) và giao diện đồ họa Desktop GUI (`run_gui.py`).
- `configs/`: Cấu hình chuẩn cho hệ thống (`config.yaml`, `verify_v3_cm25.yaml`, `verify_v3_bwf20.yaml`, `source_map.yaml`, `court_points.json`, `intervals.csv`).
- `models/`: Trọng số tốt nhất (`best.pt`, `42,0 MB`, epoch 49) và thẻ mô tả mô hình (`MODEL_CARD.md`).
- `notebooks/` & `training/`: Notebook huấn luyện trên Google Colab và biểu đồ kết quả huấn luyện thực tế.
- `report/`: Thư mục đối chứng số liệu thực nghiệm `report/evidence/` (báo cáo PDF/Word và video demo nộp riêng).
- `tests/`: Bộ kiểm thử đơn vị và hồi quy (`41` ca kiểm thử `pytest`).

## Kiểm chứng nhanh không cần video gốc hay GPU

```powershell
py -3.12 -m scripts.check_snapshot
```

Lệnh trên kiểm tra chéo mã băm SHA-256 của trọng số `models/best.pt` và toàn bộ kết quả đã lưu trong `report/evidence/`, đồng thời tính lại độc lập độ phủ, phân bố vùng, quãng đường và vận tốc từ dữ liệu quỹ đạo thô.

## Cài đặt môi trường & chạy thử nghiệm

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-lock.txt
& $py -m pytest -q
```

Để chạy giao diện điều khiển trực quan cho video mới (đặt video `.mp4` vào thư mục `datasets/raw/` hoặc chọn file bất kỳ qua cửa sổ duyệt file):

```powershell
.\run_gui.bat
```

### Thao tác nhanh trên giao diện (GUI)
1. **Chọn file video nguồn:** Repository trên GitHub không kèm video gốc trong `datasets/raw/`, nên tại mục `Video MP4:` hãy bấm nút **`Chọn...`** để chọn một file `.mp4` đánh đơn góc quay cố định sau sân trên máy (có thể bấm **`Quét đoạn 10p đẹp nhất (scan_video)`** để tự gợi ý đoạn ít cắt cảnh nhất).
2. **Chọn thiết bị xử lý (`GPU` hoặc `CPU`):** Giao diện mặc định chọn **`GPU CUDA (0)`**. Nếu máy không có card đồ họa NVIDIA CUDA, hãy tích chuyển sang **`CPU`** trước khi chạy (hoặc cài bản PyTorch phù hợp nếu máy không dùng CUDA 12.4).
3. **Chế độ hiệu chuẩn & thời lượng:** Giữ mặc định **`Tự động + Click tay nếu lỗi (--auto --fallback-pick)`**, có thể bấm nút nhanh **`30s`** để kiểm tra thử lưới sân trước khi chạy **`600s`**, và tích đủ 4 bước (`1. Calibrate` đến `4. Verify`).
4. **Chạy & xem kết quả:** Bấm **`▶ CHẠY TẤT CẢ`**; sau khi hoàn tất, xem trực tiếp bản đồ nhiệt ở khung bên phải hoặc bấm **`Mở Video Demo`** / **`Mở thư mục KQ`**.
