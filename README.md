# Image Prep

Công cụ desktop cục bộ giúp kiểm tra thông tin provenance/metadata trước khi chia sẻ, loại bỏ hoàn toàn lớp metadata trên file đích, giữ nguyên profile màu (ICC), DPI và hướng hiển thị ảnh, đồng thời thực hiện điều chỉnh tín hiệu pixel thích ứng theo từng ảnh kèm bộ kiểm định chất lượng tự động.

## Cam kết trung thực về phạm vi đo đạc

Công cụ chỉ báo cáo những gì đo được thực tế:
- Danh sách metadata/provenance tìm thấy trước xử lý và xác nhận file xuất ra đã sạch metadata (được kiểm tra lại trên file đích sau khi ghi).
- Các thông số điều chỉnh tín hiệu pixel thích ứng đã áp dụng cho từng ảnh.
- Các chỉ số chất lượng đo tự động trên ảnh đích: SSIM, PSNR, CIEDE2000 (toàn ảnh và riêng vùng phẳng), chỉ số banding vùng phẳng, nhiễu vùng trơn, lệch sáng/sai màu viền mép, đường nối khối và bảo toàn chi tiết vùng texture.

**Lưu ý quan trọng:** Các hệ thống phát hiện watermark của bên thứ ba không công khai, do đó công cụ **không thể và không tuyên bố xác minh rằng watermark đã bị loại bỏ hoàn toàn**.

## Tính năng chính

- **Kiểm tra trước xử lý**: liệt kê toàn bộ EXIF, GPS, MakerNote, thumbnail nhúng, XMP, IPTC (8BIM), comment, chunk text/tIME PNG, và các manifest provenance nhúng (C2PA / JUMBF `APP11` / PNG `caBX` / dữ liệu nối đuôi sau EOI/IEND).
- **Làm sạch metadata triệt để ở kết quả cuối**: bộ lọc container nhị phân chạy *sau bước encode* cho JPEG, PNG và WebP để loại bỏ cả các trường bộ encode tự sinh lại.
- **Bảo toàn thuộc tính hiển thị**: chuẩn hóa hướng ảnh (EXIF Orientation 1–8) vào pixel trước khi xóa EXIF; giữ nguyên ICC profile, DPI, kích thước pixel, color mode và kênh alpha.
- **Điều chỉnh tín hiệu pixel thích ứng theo nội dung từng ảnh**: phân tích mật độ vùng phẳng / độ phức tạp texture / độ phân giải để sinh bộ tham số riêng (vi dịch pha biên bằng 0, điều chỉnh phổ tần số trung–cao toàn khung không chia ô, lọc bảo toàn biên, dither blue-noise TPDF chống banding) và tự hiệu chỉnh theo vòng phản hồi chất lượng.
- **Tự kiểm định & cơ chế an toàn**: nếu sau khi tự điều chỉnh vẫn không đạt ngưỡng của preset, công cụ trả về nguyên vẹn ảnh gốc và báo trạng thái `Không đạt`.
- **Chạy hoàn toàn cục bộ, không ghi đè ảnh gốc**: hỗ trợ kéo-thả nhiều ảnh hoặc cả thư mục, xuất riêng giữ nguyên tên gốc kèm báo cáo JSON (từng ảnh + tổng hợp), CSV và HTML.
- **Chạy được ở hai mức engine**:
  - *Mức cơ bản*: chỉ cần `Pillow`, `numpy`, `pywebview` (hoặc giao diện dự phòng `tkinter` có sẵn trong Python).
  - *Mức tăng cường (tùy chọn)*: có thêm `opencv-python`, `scipy`, `ExifRead` (nếu thiếu sẽ tự chạy mức cơ bản và hiển thị rõ trên thanh tiêu đề, không crash).

## Các mặc định đã chọn

- **Định dạng hỗ trợ**: JPEG (`.jpg`, `.jpeg`), PNG (`.png`), WebP (`.webp`), TIFF (`.tif`, `.tiff`), BMP (`.bmp`).
- **Preset mặc định**: `balanced` (*Cân bằng*); 3 mức gồm `high_fidelity` (*Giữ giống gốc tối đa*), `balanced` (*Cân bằng*), `strong` (*Ưu tiên xử lý tín hiệu mạnh*).
- **Thư mục xuất mặc định**: thư mục con `image_prep_output` nằm cạnh ảnh/thư mục đầu vào (tự động chặn mọi trường hợp ghi đè lên file gốc).
- **Mã hóa JPEG đầu ra**: `subsampling=0` (4:4:4) với quality `98` (`high_fidelity`), `97` (`balanced`), `96` (`strong`) để tránh banding và giữ sai lệch màu tối thiểu; PNG xuất lossless.
- **Tính tái lập**: bộ sinh ngẫu nhiên được khởi tạo tất định từ mã băm nội dung ảnh + preset + tham số vòng lặp nên chạy lặp lại cho kết quả giống hệt nhau.

## Cài đặt

Yêu cầu Python 3.10 trở lên (đã kiểm chứng trên Windows 11 + Python 3.12.10).

### 1. Cài thành phần lõi (mức cơ bản)

```powershell
cd C:\Users\admin\.gemini\antigravity\scratch\image-prep
python -m pip install -r requirements.txt
```

### 2. Cài thêm thành phần tăng cường (tùy chọn)

```powershell
python -m pip install -r requirements-enhanced.txt
```

## Hướng dẫn chạy

### Chạy giao diện Desktop (kéo-thả ảnh hoặc thư mục)

```powershell
python run.py
```

### Chạy giao diện Web cục bộ (localhost)

```powershell
python run.py --web --port 8765
```

Sau đó mở trình duyệt tại `http://127.0.0.1:8765`.

Muốn chạy thử ở chế độ cơ bản ngay cả khi máy đã cài OpenCV/SciPy:

```powershell
python run.py --core-only
# hoặc bản web cục bộ:
python run.py --web --port 8765 --core-only
```

### Chạy qua dòng lệnh (CLI)

Xem trước toàn bộ thông tin provenance/metadata mà không ghi file:

```powershell
python run.py --cli --inspect-only path\to\image.jpg
```

Xử lý một ảnh hoặc cả thư mục ảnh:

```powershell
python run.py --cli path\to\folder -o path\to\output_dir -p high_fidelity
```

Chạy CLI ở chế độ cơ bản:

```powershell
python run.py --cli path\to\image.jpg -o path\to\output_dir --core-only
```

## Tự chạy bộ kiểm thử nghiệm thu A1–A7

```powershell
python tests\verify_acceptance.py
```

## Cấu trúc thư mục

```text
image-prep/
├── run.py                          # Điểm khởi chạy Desktop GUI và CLI (--cli)
├── requirements.txt                # Thành phần lõi nhẹ
├── requirements-enhanced.txt       # Thành phần tăng cường tùy chọn
├── image_prep/
│   ├── capabilities.py             # Phát hiện chế độ Core / Enhanced
│   ├── presets.py                  # Preset chất lượng và ngưỡng nghiệm thu Q1–Q5
│   ├── metadata_inspector.py       # Phân tích provenance/metadata tầng container & tag
│   ├── metadata_cleaner.py         # Làm sạch container nhị phân sau encode + chuẩn hóa hướng + giữ ICC/DPI
│   ├── quality_metrics.py          # SSIM, PSNR, CIEDE2000 toàn ảnh & vùng phẳng, banding/viền/đường nối/texture
│   ├── signal_processor.py         # Điều chỉnh tín hiệu pixel thích ứng theo từng ảnh (Core & Enhanced)
│   ├── pipeline.py                 # Quy trình hiệu chỉnh vòng kín + QA gate + fallback ảnh gốc
│   ├── batch.py                    # Xử lý hàng loạt + xuất báo cáo JSON/CSV/HTML
│   ├── cli.py                      # Giao diện dòng lệnh
│   └── ui/
│       ├── desktop_app.py          # Ứng dụng Desktop pywebview + kéo-thả file/folder + dự phòng tkinter
│       └── assets/index.html       # Giao diện tối trung tính, tối giản
└── tests/
    └── verify_acceptance.py        # Bộ kiểm thử nghiệm thu A1–A7 và kiểm chứng fallback R9
```
