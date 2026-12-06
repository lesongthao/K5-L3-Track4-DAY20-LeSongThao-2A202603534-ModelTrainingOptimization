# Tối Ưu Huấn Luyện & Triển Khai Edge ONNX/INT8 — Phân Loại Bệnh Lá Đậu Thực Địa

Quy trình huấn luyện, kiểm chứng thống kê ghép cặp đa hạt giống và tối ưu triển khai biên cho **MobileNetV3-Small** (`1.52M` tham số) trên **1.295 ảnh chụp thực địa** (`AI-Lab-Makerere/beans`, giấy phép MIT). Sau kiểm toán chống rò rỉ **SHA-256 + dHash 64-bit**, cấu hình chốt `aug` thắng `5/5` seed (`+0.0263` Val Macro-F1, CI 95% `[+0.0206, +0.0320]`), đạt **Test Macro-F1 `0.9579`** và **Disease Recall `99.43%` (`173/174`)** ở ngưỡng hiệu chuẩn `0.25`; xuất **ONNX FP32** đạt **`2.30 ms` forward** (nhanh **`3.5×`** PyTorch FP32) và **`12.75 ms` end-to-end (~78 FPS CPU)** với `0%` suy giảm độ chính xác, đồng thời chẩn đoán thực nghiệm nguyên nhân PTQ INT8 làm sụp hoàn toàn lớp khó nhất `bean_rust`.

---

## 1. Kiến Trúc Quy Trình Thí Nghiệm & Triển Khai

```mermaid
flowchart LR
    Raw["Beans Thực Địa (1.295 ảnh RGB)"] --> Audit["Kiểm toán SHA-256 & dHash 64-bit (6 cặp trùng)"]
    Audit --> Split["Chia tầng Union-Find 60/20/20 (774 / 261 / 260)"]
    Split --> Screen["Sàng lọc 6 giả thuyết 1 biến (seed=0)"]
    Screen --> Seeds["Đối chứng 5 Seed ghép cặp & CI 95% Bootstrap"]
    Seeds --> Calib["Hiệu chuẩn ngưỡng trên Val (P_disease >= 0.25)"]
    Calib --> Test["Đo Test 1 lần niêm phong (runs/TEST_LOG.txt)"]
    Calib --> Edge["Xuất Edge: ONNX FP32 (2.30ms) vs PTQ INT8"]

    classDef data fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.5px;
    classDef exp fill:#f5f3ff,stroke:#7c3aed,color:#4c1d95,stroke-width:1.5px;
    classDef dep fill:#ecfdf5,stroke:#059669,color:#064e3b,stroke-width:1.5px;
    class Raw,Audit,Split data;
    class Screen,Seeds,Calib exp;
    class Test,Edge dep;
```

---

## 2. Kết Quả Thực Nghiệm & Kiểm Chứng Thống Kê

### 2.1. Kiểm toán rò rỉ & Sàng lọc 6 giả thuyết 1 biến (`val = 261` ảnh, `seed=0`)

Quét **SHA-256** ghi nhận `0` bản trùng tuyệt đối; quét **dHash 64-bit** ($\text{Hamming} \le 6$) phát hiện **6 cặp gần trùng** gồm **3 cặp rò rỉ chéo giữa các split gốc** của bộ dữ liệu. Gom thành `1.289` nhóm độc lập bằng *Union-Find* rồi chia lại đảm bảo `0` rò rỉ. Khóa cố định `AdamW(lr=1e-3, wd=1e-4)`, `epochs=20`, `batch=32`:

| Run (`seed=0`) | Thay đổi đơn biến so với Baseline | `val macro_f1` | `val disease_recall` (`@0.50`) | Thời gian CPU | Nhận định thực nghiệm |
|---|---|---:|---:|---:|---|
| `base_s0` | Baseline (`imgsz=160`, `linear`, `aug=none`) | 0.9348 | 0.9714 | 4.61 phút | Overfit (`val_loss` đáy `0.320` → `0.379`), yếu nhất `bean_rust` (`0.9186`) |
| **`aug_s0`** | **`--aug field` (Crop/Flip/Rotate ±15° + ColorJitter)** | **0.9539** | **0.9829** | **5.83 phút** | **Tốt nhất (`+0.0191` F1, `+0.0115` Recall); hạ nửa `val_loss` (`0.151`)** |
| `ema_s0` | `--ema-decay 0.98` (Weight EMA, kỹ thuật ngoài menu) | 0.9385 | 0.9657 | 9.19 phút | Tăng nhẹ F1 (`+0.0037`), triệt tiêu spike đầu kỳ, giảm nhẹ Recall |
| `img224_s0` | `--imgsz 224` (diện tích pixel gấp ~2×) | 0.9345 | 0.9657 | 12.72 phút | Không cải thiện (`-0.0003` F1) dù chậm `2.76×`; vẫn overfit mạnh |
| `ls_s0` | `--label-smoothing 0.1` | 0.9271 | 0.9829 | 7.16 phút | Hạ `val_loss` (`0.262`) nhưng làm mờ biên phân tách 2 lớp bệnh |
| `wsd_s0` | `--schedule wsd --wsd-decay 0.20` | 0.9240 | 0.9886 | 5.68 phút | Giữ LR cao quá lâu khi thiếu augmentation gây dao động mạnh |
| `lpft_s0` | `--lpft-epochs 5 --backbone-lr-mult 0.2` | 0.9002 | 0.9657 | 6.73 phút | Xóa sạch spike ep 1–5 nhưng thiếu ngân sách cập nhật backbone |

### 2.2. Đối chứng ghép cặp 5 Seed (`[0..4]`) & Đánh giá Test niêm phong 1 lần

Chạy đối chứng ghép cặp trên 5 seed bằng `tools/compare.py` khẳng định `aug` cải thiện đồng thời cả 2 metric với khoảng tin cậy 95% bootstrap hoàn toàn dương:
- **`val macro_f1`:** thắng **`5/5` seed**, trung bình `B − A = +0.0263`, **95% CI `[+0.0206, +0.0320]`** (biên độ dao động thu hẹp một nửa từ `0.0239` xuống `0.0117`).
- **`val disease_recall`:** thắng `4/5` seed, hòa `1/5`, trung bình `B − A = +0.0160`, **95% CI `[+0.0069, +0.0229]`**.

![So sánh val macro_f1 qua 5 seed giữa baseline và aug](runs/val_bars.png)

Chọn checkpoint trung vị **`aug_s0`** (`val macro_f1 = 0.9539`) để tránh thiên lệch chọn lọc (*selection bias*), hiệu chuẩn ngưỡng **`0.25`** trên `val` theo quy tắc `disease_recall >= 0.985`, sau đó mở niêm phong tập **`test` (`260` ảnh)** duy nhất 1 lần ([runs/TEST_LOG.txt](runs/TEST_LOG.txt)):

| Chỉ số trên tập Test (`260` ảnh) | Giá trị đo thực tế | Chi tiết mẫu số / Đối chiếu |
|---|---:|---|
| **`test macro_f1` (`@0.25`)** | **0.9579** | Tăng so với `argmax` (`0.9540`), khớp sát `val` (`0.9539`) |
| **`test accuracy` (`argmax`)** | **95.38%** | Đúng **`248 / 260`** ảnh (`bean_rust F1` tăng `0.9186 → 0.9371`) |
| **`test disease_recall` (`@0.25`)** | **99.43%** | Phát hiện **`173 / 174`** lá bệnh (vượt mục tiêu `98.5%`) |
| **`test disease_precision` (`@0.25`)** | **98.30%** | Chỉ `3` ca báo nhầm lá khỏe; `disease_f1 = 0.9886` |

### 2.3. Benchmark Edge CPU: ONNX FP32 vs PTQ INT8 (`Intel Core i7-1270P`, `onnxruntime 1.32.0`, `batch=1`)

| Định dạng triển khai | Dung lượng | Forward (ms) | End-to-End (ms) | `val macro_f1` | `bean_rust F1` | `val disease_recall` | Quyết định |
|---|---:|---:|---:|---:|---:|---:|---|
| `PyTorch FP32` | 6.20 MB | 7.98 | 14.07 | 0.9539 | 0.9302 | 0.9886 | Mốc gốc |
| **`ONNX FP32`** | **6.09 MB** | **2.30 (3.5×)** | **12.75 (~78 FPS)** | **0.9539** | **0.9302** | **0.9886** | **Chốt triển khai** |
| `ONNX INT8 Dynamic` | 1.69 MB | 11.88 | 29.36 | 0.2501 | 0.0000 | 0.6629 | Loại (sập lớp) |
| `ONNX INT8 Static QDQ` | 1.72 MB | 3.01 | 14.92 | 0.3100 | 0.0000 | 0.7257 | Loại (sập lớp) |

![Đối chiếu độ trễ CPU và chất lượng giữa PyTorch FP32, ONNX FP32 và PTQ INT8](figures/onnx_int8_benchmark.png)

**Chẩn đoán nguyên nhân sập PTQ INT8:** MobileNetV3-Small kết hợp *Depthwise Separable Conv* với hàm kích hoạt *HardSwish* và khối *Squeeze-and-Excitation* tạo ra biên độ kích hoạt lệch mạnh giữa các kênh. Lượng tử hóa hậu huấn luyện (*PTQ*) per-tensor không qua *QAT* làm mất sạch đặc trưng phân tách của lớp khó nhất `bean_rust` (`F1: 0.9302 → 0.0000`) và kéo tụt Recall xuống `0.66–0.73`. Do `ONNX FP32` đã đạt `12.75 ms/ảnh` end-to-end (trong đó giải mã/resize JPEG chiếm `~10.4 ms`) với `0%` suy giảm chất lượng, bản triển khai khóa ở `ONNX FP32`. Ngoài ra, thí nghiệm bổ sung xác nhận `lr0 = 1e-3` tối ưu trong dải `1e-4..1e-2` ([figures/lr_sweep.png](figures/lr_sweep.png)) và *Learning Curve* tăng tuyến tính từ `25% → 100%` dữ liệu (`0.8931 → 0.9539`, chưa bão hòa, [figures/learning_curve.png](figures/learning_curve.png)).

---

## 3. Cấu Trúc Thư Mục

```text
.
├── src/
│   ├── prepare_beans.py      # Tải Beans (MIT), kiểm toán SHA-256 + dHash và chia nhóm 60/20/20
│   ├── data_utils.py         # Nạp dữ liệu, augmentation thực địa và khởi tạo MobileNetV3-Small
│   ├── schedules.py          # Lịch tốc độ học (Linear, Cosine, WSD), LP-FT và Weight EMA
│   ├── train_cls.py          # Huấn luyện từng run chuẩn runs/<config>_s<seed>/
│   ├── eval_test_cls.py      # Đánh giá tập test niêm phong 1 lần, ghi runs/TEST_LOG.txt
│   └── bonus_experiments.py  # Chạy LR Sweep, Learning Curve và Benchmark ONNX FP32 / INT8
├── tools/                    # Công cụ đối chiếu thống kê compare.py và hiệu chuẩn calibrate.py
├── runs/                     # Log huấn luyện 15 runs, JSON bootstrap CI và TEST_LOG.txt
├── figures/                  # Biểu đồ đường cong, ảnh lỗi val/test và benchmark ONNX/INT8
├── REPORT.md                 # Báo cáo thực nghiệm đầy đủ 9 mục
└── verify.py                 # Bộ kiểm chứng hồ sơ nộp bài tự động
```

---

## 4. Khởi Chạy Nhanh (3 Bước)

Môi trường đã kiểm chứng: **Python `3.12.10`**, **PyTorch `2.15.0+cpu`**, **ONNX Runtime `1.32.0`**, CPU `Intel Core i7-1270P`.

```powershell
# Bước 1: Tạo môi trường ảo và cài thư viện CPU + ONNX Runtime
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow matplotlib scikit-learn pyarrow onnx onnxruntime onnxscript

# Bước 2: Tải dữ liệu Beans (MIT), kiểm toán chống rò rỉ dHash và chia sạch 774/261/260
.\.venv\Scripts\python.exe -u -X utf8 -m src.prepare_beans --seed 42 --dhash-thresh 6

# Bước 3: Huấn luyện cấu hình chốt aug_s0, chạy benchmark ONNX/INT8 và kiểm định hồ sơ
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name aug_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug field
.\.venv\Scripts\python.exe -u -X utf8 -m src.bonus_experiments onnx_int8 --run runs/aug_s0 --data data/beans
.\.venv\Scripts\python.exe -X utf8 verify.py
```

---

## 5. Kiểm Chứng & Tài Liệu Chi Tiết

- Toàn bộ câu lệnh tái lập đủ 15 runs (6 kỹ thuật đơn biến + 5 cặp seed đối chứng), hiệu chuẩn ngưỡng và kiểm tra 1 lượt trên test được ghi nguyên bản tại mục 9 của [REPORT.md](REPORT.md).
- Kiểm định đối chiếu kết quả đã lưu:
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric macro_f1
  .\.venv\Scripts\python.exe -X utf8 tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric disease_recall
  ```
- Tài liệu gốc: [REPORT.md](REPORT.md) · [SUBMISSION.md](SUBMISSION.md) · [docs/LAB_GUIDE.md](docs/LAB_GUIDE.md) · [RUBRIC.md](RUBRIC.md)

---

## 6. Giới Hạn & An Toàn Triển Khai

> [!IMPORTANT]
> Toàn bộ `1.295` ảnh xuất phát từ một nguồn địa lý duy nhất (NaCRRI Uganda), chưa được kiểm chứng ngoại phân phối (*Out-of-Distribution*) trên giống đậu, nền đất hoặc cảm biến điện thoại khác. Không bật lượng tử hóa hậu huấn luyện (*PTQ*) INT8 trên MobileNetV3-Small khi chưa thực hiện *Quantization-Aware Training (QAT)* loại trừ các khối HardSwish/SE vì sẽ làm sụp hoàn toàn khả năng phát hiện `bean_rust`.
