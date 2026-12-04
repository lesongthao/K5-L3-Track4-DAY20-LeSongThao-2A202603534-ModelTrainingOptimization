# Lê Sông Thao (2A202603534) · Lab N20

## 1. Bài toán và dữ liệu

- **Bài toán & mô hình:** Phân loại bệnh lá đậu thực địa 3 lớp (`angular_leaf_spot` — đốm góc vi khuẩn, `bean_rust` — bệnh gỉ sắt do nấm, `healthy` — lá khỏe) kết hợp sàng lọc nhị phân phát hiện lá bệnh $P(\text{disease}) = 1 - P(\text{healthy}) \ge \tau$. Mô hình sử dụng là **MobileNetV3-Small** (pretrained ImageNet-1K từ `torchvision`, `1.52M` tham số, `6.20 MB`), chọn cỡ nhẹ để chạy ngoại tuyến trực tiếp trên điện thoại hoặc máy tính bảng không có GPU của nông hộ.
- **Nguồn dữ liệu & giấy phép:** Bộ ảnh chụp thật **Beans** (`AI-Lab-Makerere/beans`, Makerere AI Lab & National Crops Resources Research Institute — NaCRRI Uganda, tải trực tiếp từ [Hugging Face](https://huggingface.co/datasets/AI-Lab-Makerere/beans)), **1.295 ảnh màu RGB** (`500×500 px`) chụp ngoài ruộng bằng điện thoại di động. Giấy phép **MIT** cho phép chia sẻ ảnh minh họa lỗi trong fork Public.
- **Kiểm toán chống rò rỉ và chia tách tập dữ liệu (`src/prepare_beans.py`):**
  - Quét mã băm nội dung **SHA-256** ghi nhận `0` bản trùng tuyệt đối.
  - Quét mã băm cảm nhận **dHash 64-bit** ($\text{Hamming} \le 6$) phát hiện **6 cặp ảnh gần trùng** (gồm `5` cụm đa ảnh, cụm lớn nhất `3` ảnh), trong đó **3 cặp bị rò rỉ chéo giữa các split gốc** của bộ dữ liệu.
  - Toàn bộ `1.295` ảnh được gom thành `1.289` nhóm độc lập bằng thuật toán *Union-Find* rồi chia tầng theo nhóm (`seed=42`, tỷ lệ `60/20/20`) đảm bảo **0 nhóm trùng hoặc gần trùng cắt ngang giữa 3 tập**:
    - `train`: **774 ảnh** (`258` angular_leaf_spot, `261` bean_rust, `255` healthy)
    - `val`: **261 ảnh** (`87` angular_leaf_spot, `88` bean_rust, `86` healthy) — lớn gần gấp đôi tập val gốc (`133` ảnh) để giảm nhiễu thống kê
    - `test`: **260 ảnh** (`87` angular_leaf_spot, `87` bean_rust, `86` healthy) — niêm phong cho tới bước đánh giá cuối
- **Người dùng, thước đo và chi phí lỗi:** Người dùng cuối là nông hộ và kỹ sư khuyến nông quét nhanh lá đậu ngoài ruộng để khoanh vùng phun thuốc đặc trị (thuốc trừ khuẩn cho `angular_leaf_spot` khác thuốc trừ nấm cho `bean_rust`). **Bỏ sót lá bệnh (*False Negative*) đắt hơn nhiều so với báo nhầm lá khỏe (*False Positive*)** vì để sót ổ dịch làm lây lan diện rộng gây mất 30–80% năng suất, trong khi báo nhầm chỉ tốn vài giây lật mặt lá kiểm tra lại bằng mắt thường. Do đó bài toán dùng metric chính là **`macro_f1`** (3 lớp) và metric phụ là **`disease_recall`** (độ phủ phát hiện có bệnh).

![Mẫu ảnh chụp thật ngoài ruộng từ bộ dữ liệu Beans](figures/dataset_samples.png)

## 2. Baseline

- **Cấu hình `base_s0`:** `mobilenet_v3_small` (pretrained ImageNet-1K), `epochs=20`, `imgsz=160`, `batch=32`, `seed=0`, không tăng cường dữ liệu (`--aug none`, chỉ Resize `160×160` và chuẩn hóa ImageNet), lịch tốc độ học `linear` (warmup `10%` đầu, sau đó giảm tuyến tính về `0.01 × lr0`).
- **Optimizer và LR thật sự (xác minh từ `runs/base_s0/training.log` và `runs/base_s0/run.json`):** `AdamW(lr_head=0.001, lr_backbone=0.001, weight_decay=0.0001)` được khai báo tường minh cho mọi run (không dùng cơ chế `auto`). LR đỉnh thực tế ghi nhận cuối epoch 2 là **`0.000984`** (do warmup đạt đỉnh ở giữa epoch 2 rồi bắt đầu giảm tuyến tính về `0.000010` tại epoch 20).
- **Thiết bị và thời gian:** CPU Intel Core i7-1270P (12 luồng, `PyTorch 2.15.0+cpu`, Windows 11), thời gian huấn luyện **`4.61 phút`** cho 20 epoch.
- **Số đo trên tập `val` (`261` ảnh, `best_epoch=15`):**
  - `val macro_f1`: **`0.9348`** (`accuracy = 0.9349`, sai `17/261` ảnh)
  - `val disease_recall` (@0.50): **`0.9714`** (`disease_precision = 0.9770`, `disease_f1 = 0.9742`)
  - F1 từng lớp: `angular_leaf_spot = 0.9379`, **`bean_rust = 0.9186` (lớp yếu nhất: 6 ca nhầm sang `angular_leaf_spot`, 3 ca bỏ sót thành `healthy`)**, `healthy = 0.9480`.

```bash
python -u -X utf8 -m src.train_cls --name base_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none --save-errors figures/val_errors_base.png
```

## 3. Chẩn đoán

![Đường cong huấn luyện và LR thực tế của baseline base_s0](runs/base_s0/n20_curves.png)

1. **Đường cong `base_s0` cho thấy hai vấn đề chính:**
   - **Sốc đặc trưng pretrained đầu kỳ:** Ngay tại epoch 2 và epoch 4, `train_loss` giảm rất nhanh (`0.841 → 0.243 → 0.053`) trong khi `val_loss` vọt mạnh lên **`1.459` (ep 2) và `1.977` (ep 4)**, đẩy `val_macro_f1` tụt xuống `0.574`. Nguyên nhân là mở fine-tune toàn bộ backbone pretrained với `lr=0.001` khi lớp `classifier` khởi tạo ngẫu nhiên tạo gradient lớn làm xáo trộn đặc trưng tầng nông và thống kê *BatchNorm*.
   - **Overfitting rõ rệt ở nửa sau:** Từ epoch 10 đến 20, `train_loss` sụp hẳn về **`0.0006–0.0021`** (học thuộc lòng 774 ảnh train), trong khi `val_loss` chạm đáy `0.320` ở epoch 10 rồi tăng dần lên **`0.379`** ở epoch 20 (+18.5%). Hệ quả là mô hình dự đoán sai nhưng cực kỳ tự tin (*overconfident*, xác suất `0.99–1.00`).

![Sáu ảnh dự đoán sai tiêu biểu nhất của base_s0 trên tập val](figures/val_errors_base.png)

2. **Soi trực tiếp 6 ảnh sai nặng nhất trên `val` (`runs/base_s0/val_errors_summary.json`):**
   - `beans_0093_g0093.jpg` (`angular_leaf_spot` → đoán `healthy`, độ tự tin `0.99`, `P(disease)=0.01`) và `beans_0145_g0145.jpg` (`angular_leaf_spot` → `healthy`, `0.81`): đốm nâu rất nhỏ nằm rải rác trên nền lá xanh đậm, khi thu về `160×160` dễ chìm vào vân gân lá.
   - `beans_1231_g0673.jpg` (`bean_rust` → `healthy`, `0.66`) và `beans_0479_g0479.jpg` (`bean_rust` → `healthy`, `0.60`): ánh nắng gắt chiếu loang lổ làm nhạt quầng vàng quanh nốt nấm gỉ sắt giai đoạn sớm.
   - `beans_0394_g0394.jpg` (`bean_rust` → `healthy`, `0.58`): ảnh chụp mặt sau lá cầm ngược cuống hướng xuống dưới, ngược định hướng đa số ảnh train.
   - `beans_0352_g0352.jpg` (`bean_rust` → đoán nhầm `angular_leaf_spot`, tự tin **`1.00`**): nốt gỉ sắt lớn có quầng vàng và tâm nâu giống hình đa giác ở `160×160`, cộng hưởng với hiện tượng *overconfident* do thiếu điều chuẩn.

3. **Các giả thuyết kiểm được rút ra từ chẩn đoán:**
   - **H1 (Augmentation thực địa — `aug`):** Thêm `RandomResizedCrop`, lật ngang/dọc, xoay ±15° và `ColorJitter` ánh sáng/màu sắc sẽ phá vỡ học thuộc lòng (`train_loss ≈ 0.001`), giúp mô hình bất biến với lá cầm ngược (`beans_0394`) và nắng gắt (`beans_1231`).
   - **H2 (LP-FT — `lpft`):** Đóng băng backbone 5 epoch đầu để ổn định lớp phân loại rồi mở fine-tune nhẹ (`0.2×lr0`) sẽ triệt tiêu cú sốc `val_loss=1.98` ở epoch 2–4 và bảo vệ đặc trưng pretrained.
   - **H3 (Độ phân giải — `img224`):** Tăng `imgsz` từ `160` lên `224` (diện tích pixel gấp ~2×) sẽ giữ lại chi tiết nốt gỉ sắt li ti (`beans_0479`, `beans_0093`) và giảm nhầm lẫn `bean_rust` ↔ `angular_leaf_spot`.
   - **H4 (Lịch học WSD — `wsd`):** Giữ phẳng đỉnh `lr0=0.001` ở 70% pha giữa rồi giảm cosine nhanh 20% cuối sẽ giúp mô hình khám phá sâu hơn lịch `linear` vốn giảm LR sớm từ epoch 3.
   - **H5 (Label Smoothing — `ls`):** Đặt `label_smoothing=0.1` sẽ kiềm chế *overconfident* (`0.99–1.00`), giảm `val_loss` nửa sau và làm sạch biên giữa 2 loại bệnh.
   - **H6 (Model Weight EMA — `ema`, kỹ thuật ngoài menu từ paper Polyak–Ruppert / Tarvainen & Valpola):** Duy trì trung bình trượt trọng số (`decay=0.98`) sẽ làm phẳng quỹ đạo tối ưu và giảm dao động trên tập nhỏ `774` ảnh.

## 4. Thí nghiệm

Hai thước đo dùng nhất quán cho mọi run trên tập `val` (`261` ảnh): metric chính **`val macro_f1`** (3 lớp, `argmax`) và metric phụ **`val disease_recall`** (ngưỡng cơ sở `0.50` trên $P(\text{disease})$). Mọi run đều khóa `optimizer=AdamW`, `lr0=0.001`, `weight_decay=0.0001`, `epochs=20`, `batch=32`; mỗi kỹ thuật chỉ thay đổi **đúng một yếu tố** so với `base_s0`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | `val macro_f1` | `val disease_recall` | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (`imgsz=160`, `linear`, `aug=none`, `seed=0`) | Baseline | 0.9348 | 0.9714 | 4.61 | Overfit (`val_loss` đáy `0.320` → `0.379`), yếu nhất ở `bean_rust` (`0.9186`) |
| `aug_s0` | `--aug field` (Crop/Flip/Rotate ±15° + ColorJitter) | H1: giảm overfit & bất biến sáng/góc | **0.9539** | **0.9829** | 5.83 | **Tốt nhất (+0.0191 F1, +0.0115 Recall)**; `val_loss` giảm hơn một nửa (`0.151`) |
| `ema_s0` | `--ema-decay 0.98` (Weight EMA, ngoài menu) | H6: làm phẳng nghiệm tập nhỏ | 0.9385 | 0.9657 | 9.19 | Cải thiện nhẹ F1 (`+0.0037`), khử spike `val_loss` đầu kỳ nhưng giảm nhẹ Recall (`-0.0057`) |
| `img224_s0` | `--imgsz 224` (từ `160` lên `224`) | H3: giữ chi tiết đốm bệnh nhỏ | 0.9345 | 0.9657 | 12.72 | **Không hiệu quả (`-0.0003` F1)** dù tốn gấp `2.76×` thời gian CPU; vẫn overfit (`train_loss=0.0017`) |
| `ls_s0` | `--label-smoothing 0.1` | H5: chống overconfident | 0.9271 | 0.9829 | 7.16 | Hạ `val_loss` (`0.262`) và tăng Recall (`+0.0115`), nhưng giảm F1 (`-0.0077`) do làm mờ biên 2 lớp bệnh |
| `wsd_s0` | `--schedule wsd --wsd-decay 0.20` | H4: giữ LR ổn định lâu hơn | 0.9240 | 0.9886 | 5.68 | **Thất bại ở F1 (`-0.0108`)**: giữ `lr=0.001` tới ep 16 khi không có aug gây dao động `val_loss` (`0.45–0.69`), dù Recall cao nhất (`0.9886`) |
| `lpft_s0` | `--lpft-epochs 5 --backbone-lr-mult 0.2` | H2: chống sốc đặc trưng đầu kỳ | 0.9002 | 0.9657 | 6.73 | **Thất bại (`-0.0346` F1)**: triệt tiêu được spike ep 2–4 nhưng tổng bước học backbone quá nhỏ (~15%) nên chưa kịp thích nghi miền |
| `base_s1` | Baseline lặp ở `seed=1` | Ghép cặp | 0.9308 | 0.9600 | 6.79 | Cặp đối chứng seed 1 |
| `aug_s1` | `--aug field` ở `seed=1` | Ghép cặp H1 | **0.9579** | **0.9829** | 8.78 | Thắng `+0.0271` F1, `+0.0229` Recall |
| `base_s2` | Baseline lặp ở `seed=2` | Ghép cặp | 0.9109 | 0.9657 | 6.80 | Cặp đối chứng seed 2 |
| `aug_s2` | `--aug field` ở `seed=2` | Ghép cặp H1 | **0.9465** | **0.9886** | 8.37 | Thắng `+0.0356` F1, `+0.0229` Recall |
| `base_s3` | Baseline lặp ở `seed=3` | Ghép cặp | 0.9232 | 0.9714 | 6.68 | Cặp đối chứng seed 3 |
| `aug_s3` | `--aug field` ở `seed=3` | Ghép cặp H1 | **0.9542** | **0.9943** | 7.39 | Thắng `+0.0309` F1, `+0.0229` Recall |
| `base_s4` | Baseline lặp ở `seed=4` | Ghép cặp | 0.9274 | 0.9829 | 7.99 | Cặp đối chứng seed 4 |
| `aug_s4` | `--aug field` ở `seed=4` | Ghép cặp H1 | **0.9462** | 0.9829 | 10.21 | Thắng `+0.0187` F1, hòa Recall (`+0.0000`) |

| Đợt 1: `base` vs `aug`, `lpft`, `wsd` (`seed=0`) | Đợt 2: `base` vs `img224`, `ls`, `ema` (`seed=0`) |
|---|---|
| ![Đường cong đợt 1](figures/curves_batch1.png) | ![Đường cong đợt 2](figures/curves_batch2.png) |

### Phân tích nguyên nhân và các thí nghiệm đào sâu (Bonus)

- **Vì sao chỉ có `aug` tạo bước nhảy lớn (`+0.0191` đến `+0.0356` F1) trong khi `img224`, `wsd`, `lpft`, `ls` thất bại hoặc yếu hơn?** Đường cong `curves_batch1.png` và `curves_batch2.png` chỉ rõ nút thắt gốc của tập `774` ảnh chụp thực địa là **overfitting theo góc chụp và điều kiện ánh sáng**, không phải độ phân giải (`img224` vẫn cho `train_loss=0.0017` và spike `val_loss=1.83` y hệt baseline). `lpft_s0` chứng minh một phần giả thuyết H2 khi xóa sạch spike `val_loss` ở epoch 1–5 (`0.54–0.80` vs `1.98`), nhưng do `backbone_lr_mult=0.2` kết hợp lịch `linear` hạ dần từ epoch 6 khiến backbone bị thiếu ngân sách cập nhật (*under-adapted*). `wsd_s0` giữ đỉnh `lr=0.001` quá lâu trong môi trường không augmentation làm quỹ đạo dao động mạnh suốt epoch 8–17.
- **Sàng lọc tốc độ học theo ngân sách (`figures/lr_sweep.json`, 5 mức `lr0` × 8 epoch trên `aug`, `seed=0`, tổng `14.0` phút):** `1e-4` đạt `0.8392` (chưa kịp hội tụ), `3e-4` đạt `0.9123`, **`1e-3` đạt đỉnh `0.9307`**, `3e-3` tụt còn `0.8901` (`val_loss` vọt `3.85`), và `1e-2` tụt còn `0.8863` (`val_loss` bùng nổ `1229.5` tại ep 2). Kết quả sàng lọc xác nhận lựa chọn `lr0=0.001` là tối ưu trong vùng tìm kiếm.
- **Đường cong học (*Learning Curve*, `figures/learning_curve.json`, cấu hình `aug`, `20` epoch, `seed=0`):** Tăng dữ liệu train từ `25%` (`194` ảnh) → `50%` (`387`) → `75%` (`580`) → `100%` (`774`) giúp `val macro_f1` tăng đều tuyến tính: **`0.8931` → `0.9160` (+0.0229) → `0.9349` (+0.0189) → `0.9539` (+0.0190)**, trong khi `disease_recall` (@0.50) đã sớm đạt `0.9829` ngay từ `194` ảnh. Điều này cho thấy thêm dữ liệu vẫn mang lại lợi ích biên rất cao cho việc phân tách hai lớp bệnh dễ nhầm lẫn.
- **Xuất ONNX và lượng tử hóa INT8 (`figures/onnx_int8_benchmark.json`, đo trên `aug_s0`, CPU Intel Core i7-1270P, `onnxruntime 1.32.0`, batch=1, bỏ 15–20 lượt warm-up, đo cả forward lẫn *end-to-end* gồm đọc ảnh JPEG + tiền xử lý + forward + softmax/ngưỡng `0.25`):**
  - `PyTorch FP32` (`6.20 MB`): forward `7.98 ms/ảnh`, **end-to-end `14.07 ms/ảnh`**, `val macro_f1 = 0.9539`, `bean_rust F1 = 0.9302`, `val disease_recall = 0.9886`.
  - **`ONNX FP32` (`6.09 MB`): forward `2.30 ms/ảnh` (nhanh gấp `3.5×`), end-to-end `12.75 ms/ảnh` (~78 FPS, trong đó đọc/resize ảnh JPEG chiếm ~10.4 ms), giữ nguyên 100% `val macro_f1 = 0.9539`, `bean_rust F1 = 0.9302`, `val disease_recall = 0.9886`.**
  - `ONNX INT8 Dynamic` (`1.69 MB`): forward `11.88 ms/ảnh`, end-to-end `29.36 ms/ảnh`, `val macro_f1` sụp xuống **`0.2501`**, lớp khó nhất **`bean_rust F1` sụp về `0.0000`**, `recall` tụt còn **`0.6629`**.
  - `ONNX INT8 Static QDQ` (`1.72 MB`, hiệu chuẩn 64 ảnh train): forward `3.01 ms/ảnh`, end-to-end `14.92 ms/ảnh`, `val macro_f1` sụp xuống **`0.3100`**, **`bean_rust F1 = 0.0000`**, `recall` tụt còn **`0.7257`**.
  - *Nguyên nhân & quyết định triển khai:* Kiến trúc MobileNetV3-Small dùng *Depthwise Separable Conv* kết hợp *HardSwish / Squeeze-and-Excitation* có biên độ kích hoạt lệch mạnh giữa các kênh, nên lượng tử hóa hậu huấn luyện (*PTQ*) INT8 per-tensor không dùng *QAT* làm sập hoàn toàn lớp khó nhất `bean_rust` (`0.9302 → 0.0000`) và kéo tụt Recall. Vì `ONNX FP32` đã đạt `12.75 ms/ảnh` *end-to-end* với `0%` suy giảm Recall, bản triển khai giữ **`ONNX FP32`**.

| Sàng lọc LR theo ngân sách (5 mức × 8 ep) | Đường cong học (25%–100% tập train) |
|---|---|
| ![LR Sweep](figures/lr_sweep.png) | ![Learning Curve](figures/learning_curve.png) |

![Đối chiếu độ trễ CPU và chất lượng sau xuất ONNX FP32 và INT8](figures/onnx_int8_benchmark.png)

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: aug

Đối chiếu ghép cặp trên đủ **5 seed chung `[0, 1, 2, 3, 4]`** bằng `tools/compare.py` (lưu bằng chứng tại `runs/compare_base_vs_aug_val_macro_f1.json` và `runs/compare_base_vs_aug_val_disease_recall.json`):

```text
$ python tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric macro_f1
metric: macro_f1 (val)   pairs: 5 seeds [0, 1, 2, 3, 4]
  seed 0:  A 0.9348  B 0.9539  B-A +0.0191
  seed 1:  A 0.9308  B 0.9579  B-A +0.0271
  seed 2:  A 0.9109  B 0.9465  B-A +0.0356
  seed 3:  A 0.9232  B 0.9542  B-A +0.0309
  seed 4:  A 0.9274  B 0.9462  B-A +0.0187
mean B-A +0.0263   95% bootstrap CI [+0.0206, +0.0320]   sign-flip p = 0.062 (smallest possible with n=5: 0.062)
verdict: B better on every resample of these seeds (val only)

$ python tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric disease_recall
metric: disease_recall (val)   pairs: 5 seeds [0, 1, 2, 3, 4]
  seed 0:  A 0.9714  B 0.9829  B-A +0.0114
  seed 1:  A 0.9600  B 0.9829  B-A +0.0229
  seed 2:  A 0.9657  B 0.9886  B-A +0.0229
  seed 3:  A 0.9714  B 0.9943  B-A +0.0229
  seed 4:  A 0.9829  B 0.9829  B-A +0.0000
mean B-A +0.0160   95% bootstrap CI [+0.0069, +0.0229]   sign-flip p = 0.125 (smallest possible with n=5: 0.062)
verdict: B better on every resample of these seeds (val only)
```

- **Đánh giá mức độ tin cậy:** Cả hai khoảng tin cậy **95% bootstrap** đều nằm hoàn toàn phía dương và **không cắt 0** (`[+0.0206, +0.0320]` cho `macro_f1`, `[+0.0069, +0.0229]` cho `disease_recall`). `aug` cải thiện đồng thời cả chất lượng phân loại 3 lớp (thắng `5/5` seed, trung bình `+0.0263`) lẫn độ phủ phát hiện bệnh (thắng `4/5` seed, hòa `1/5`, trung bình `+0.0160`), không có sự đánh đổi giữa hai metric. Đồng thời độ lệch giữa các seed thu hẹp đáng kể: `aug` ổn định trong `[0.9462, 0.9579]` (biên độ `0.0117`) so với `base` `[0.9109, 0.9348]` (biên độ `0.0239`).
- **Giới hạn diễn giải thống kê:** Với $n = 5$ seed, giá trị $p$ nhỏ nhất có thể của kiểm định hoán vị dấu hai phía là `0.0625` và mọi cặp đều đo trên cùng tập `val` cố định (`261` ảnh); do đó đây là bằng chứng định hướng mạnh trên `val` để chốt cấu hình, cần xác nhận độc lập trên tập `test` niêm phong.

![So sánh val macro_f1 của 5 cặp seed giữa base và aug](runs/val_bars.png)

## 6. Ngưỡng

- **Chọn checkpoint đại diện:** Trong 5 seed của cấu hình chốt `aug` (`0.9462, 0.9465, 0.9539, 0.9542, 0.9579`), chọn **`aug_s0`** (`val macro_f1 = 0.9539`, đúng **trung vị** của 5 seed) thay vì lấy seed cao nhất `aug_s1` nhằm tránh thiên lệch chọn lọc (*selection bias*) trên `val`.
- **Quy tắc hiệu chuẩn trên `val` (`tools/calibrate.py runs/aug_s0 --rule recall --target 0.985`):** Vì bỏ sót ổ dịch bệnh ngoài ruộng (FN) đắt hơn nhiều so với báo nhầm lá khỏe (FP), ta áp quy tắc **giữ `disease_recall >= 0.985`** với ngưỡng $P(\text{disease}) = 1 - P(\text{healthy})$ cao nhất có thể để bảo toàn Precision.
- **Kết quả (`runs/aug_s0/threshold.json`):**
  - Ngưỡng được chọn trên `val` theo quy tắc `recall >= 0.985`: **`0.25`** → `val disease_precision = 1.0000`, `val disease_recall = 0.9886`, `val disease_f1 = 0.9943` (trùng mốc mặc định `0.25` của `calibrate.py`, và tăng Recall so với ngưỡng `argmax 0.50` vốn chỉ đạt `0.9829` mà không phát sinh thêm ca báo nhầm nào trên `val`).
  - Tham khảo ngưỡng tối ưu F1 nhị phân trên `val`: **`0.18`** → `P = 1.0000`, `R = 0.9943`, `F1 = 0.9971` (thấp hơn `0.25`; giữ `0.25` để có biên dự phòng chống báo nhầm trên dữ liệu mới mà vẫn vượt yêu cầu `recall >= 0.985`).
- **Quy tắc khuyến nghị cho người dùng ở mục 1:** Áp ngưỡng **`0.25`** trên $P(\text{disease}) = 1 - P(\text{healthy})$: nếu $P(\text{disease}) \ge 0.25$, cảnh báo có bệnh và gán nhãn theo bệnh có xác suất cao hơn giữa `angular_leaf_spot` và `bean_rust`; ngược lại kết luận `healthy`.

![Đường cong Precision, Recall và F1 theo ngưỡng trên val của aug_s0](runs/aug_s0/threshold.png)

## 7. Test (một lần)

- **Số lượt đánh giá tập test theo `runs/TEST_LOG.txt`:** **`1 lần`** duy nhất (`2026-12-04 17:43:47`, run `aug_s0`, `threshold=0.25`, lưu đầy đủ tại `runs/aug_s0/eval_test.json`).
- **Kết quả trên tập `test` niêm phong (`260` ảnh: `87` đốm góc, `87` gỉ sắt, `86` khỏe):**
  - `test macro_f1` (`argmax`): **`0.9540`** (chênh `+0.0001` so với `val = 0.9539`)
  - `test macro_f1_at_threshold` (@0.25): **`0.9579`**
  - `test accuracy` (`argmax`): **`0.9538`** (`248/260` ảnh đúng)
  - **`test disease_recall` (@0.25): `0.9943`** (phát hiện đúng `173/174` lá bệnh, vượt mục tiêu `0.985`), **`test disease_precision`: `0.9830`** (`3` ca báo nhầm), `test disease_f1`: **`0.9886`**
  - F1 từng lớp (`argmax`): `angular_leaf_spot = 0.9540`, `bean_rust = 0.9371` (tăng mạnh so với `0.9186` của `base_s0`), `healthy = 0.9708`.
- **Đối chiếu test với val và phân tích lỗi còn sót:** Điểm `test macro_f1` (`0.9540`) khớp gần như tuyệt đối với `val` (`0.9539`), khẳng định cách chia nhóm dHash không bị rò rỉ và việc chọn seed trung vị `aug_s0` không bị overfit vào `val`. Đặc biệt, ngưỡng `0.25` chọn trên `val` phát huy hiệu quả thực tế ngay trên tập `test`: mẫu `beans_0435_g0435.jpg` (`bean_rust` chỉ có 3 chấm gỉ sắt nhỏ ở giữa phiến lá, `P(disease) = 0.30`) bị `argmax` bỏ sót thành `healthy (0.70)` nhưng đã được ngưỡng `0.25` bắt đúng, kéo `macro_f1_at_threshold` lên `0.9579` và chỉ còn duy nhất 1 ca bỏ sót `beans_0554_g0554.jpg` (chấm gỉ sắt mờ chìm trong ánh sáng gắt). Các lỗi nhầm lớp còn lại tập trung ở bóng râm cắt đôi mặt lá (`beans_0055_g0055.jpg`).

![Ảnh lỗi còn lại trên tập test đo duy nhất một lần của aug_s0](figures/test_errors_aug.png)

## 8. Hạn chế và bước tiếp

- **Hạn chế hiện tại:**
  1. **Một nguồn địa lý duy nhất:** Toàn bộ `1.295` ảnh thuộc khảo sát của NaCRRI tại Uganda; chưa có dữ liệu kiểm chứng chéo vùng miền (*Out-of-Distribution*) với giống đậu, loại đất nền và camera điện thoại khác.
  2. **Cỡ tập val/test trung bình (`261 / 260` ảnh):** Mỗi ảnh dự đoán sai làm dịch chuyển ~`0.38` điểm %; ngoài ra 6 kỹ thuật ban đầu mới sàng lọc trên `seed=0` trước khi chạy 5 seed ghép cặp cho người thắng `aug`.
  3. **Chưa tối ưu nén INT8 có huấn luyện nhận biết lượng tử hóa (*QAT*):** Benchmark cho thấy PTQ INT8 mặc định làm sụp `macro_f1` xuống `0.310` trên MobileNetV3-Small; hiện tại chỉ dùng được `ONNX FP32` (`6.09 MB`).
- **Nếu có thêm 500 ảnh có nhãn hoặc 20 giờ GPU, làm gì trước?**
  1. **Ưu tiên số 1 — Thu thập 500 ảnh có nhãn mới:** *Learning Curve* chứng minh tăng dữ liệu từ `580 → 774` ảnh vẫn mang lại `+0.0190` Macro-F1 và chưa hề chạm trần bão hòa. Nguồn ảnh mới nên ưu tiên thu thập theo chủ đích (*targeted collection*): lá bị `bean_rust` giai đoạn sớm (chấm nhỏ < 3 mm), lá chụp dưới bóng râm cắt nửa mặt lá (`beans_0055`), và mặt sau lá ngược cuống, chia split chặt theo ruộng/buổi chụp.
  2. **Ưu tiên số 2 — Dùng giờ GPU chạy QAT INT8 và kiểm thử tổ hợp trên 5 seed:** Khi có thêm dữ liệu và ngân sách GPU, thử tổ hợp `aug + ema` (hoặc `aug + cosine`) trên 5 seed, đồng thời chạy *Quantization-Aware Training (QAT)* bỏ qua các lớp *HardSwish/SE* để vừa giữ `disease_recall >= 0.99` vừa nén xuống `~1.7 MB` cho điện thoại cấu hình thấp.

## 9. Cách chạy lại

- **Môi trường thực tế đã kiểm chứng:** `Python 3.12.10`, `PyTorch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `scikit-learn 1.9.1`, `pyarrow`, `Windows 11`, CPU `Intel Core i7-1270P` (12 luồng).
- **Mã tự viết trong fork:**
  - `src/prepare_beans.py`: tải dữ liệu `Beans` (MIT), kiểm toán SHA-256 + dHash và chia nhóm `60/20/20`.
  - `src/data_utils.py`, `src/schedules.py`, `src/metrics.py`: nạp dữ liệu, mô hình, lịch LR (Linear/Cosine/WSD/Constant), LP-FT, Weight EMA, metric và xuất ảnh lỗi.
  - `src/train_cls.py`: huấn luyện từng run chuẩn `runs/<config>_s<seed>/`.
  - `src/plot_lab.py`: vẽ `n20_curves.png` và `runs/val_bars.png`.
  - `src/eval_test_cls.py`: đánh giá tập test niêm phong 1 lần, ghi `runs/TEST_LOG.txt`.
  - `src/bonus_experiments.py`: chạy LR Sweep, Learning Curve và Export ONNX FP32 / INT8.

```powershell
# 1. Cài đặt môi trường từ repo sạch (Windows PowerShell; trên Linux/macOS thay .\.venv\Scripts\python.exe bằng .venv/bin/python)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow matplotlib scikit-learn pyarrow onnx onnxruntime onnxscript

# 2. Tải bộ dữ liệu thật Beans, kiểm toán chống rò rỉ và chia sạch train/val/test (774/261/260)
.\.venv\Scripts\python.exe -u -X utf8 -m src.prepare_beans --seed 42 --dhash-thresh 6

# 3. Chạy Baseline (seed 0) và vẽ đường cong chẩn đoán + ảnh lỗi val
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name base_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none --save-errors figures/val_errors_base.png
.\.venv\Scripts\python.exe -u -X utf8 -m src.plot_lab runs/base_s0

# 4. Chạy 6 kỹ thuật tối ưu trên seed=0 (mỗi run đổi đúng 1 yếu tố)
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name aug_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug field
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name lpft_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --backbone-lr-mult 0.2 --weight-decay 0.0001 --schedule linear --aug none --lpft-epochs 5
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name wsd_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule wsd --wsd-decay 0.20 --aug none
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name img224_s0 --epochs 20 --imgsz 224 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name ls_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none --label-smoothing 0.1
.\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name ema_s0 --epochs 20 --imgsz 160 --batch 32 --seed 0 --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none --ema-decay 0.98
.\.venv\Scripts\python.exe -u -X utf8 -m src.plot_lab runs/base_s0 runs/aug_s0 runs/lpft_s0 runs/wsd_s0 --out figures/curves_batch1.png
.\.venv\Scripts\python.exe -u -X utf8 -m src.plot_lab runs/base_s0 runs/img224_s0 runs/ls_s0 runs/ema_s0 --out figures/curves_batch2.png

# 5. Chạy thêm 4 seed ghép cặp (seed 1..4) cho base và aug, rồi so sánh CI 95% bootstrap
foreach ($s in 1, 2, 3, 4) {
  .\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name "base_s$s" --epochs 20 --imgsz 160 --batch 32 --seed $s --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug none
  .\.venv\Scripts\python.exe -u -X utf8 -m src.train_cls --name "aug_s$s" --epochs 20 --imgsz 160 --batch 32 --seed $s --lr0 0.001 --weight-decay 0.0001 --schedule linear --aug field
}
.\.venv\Scripts\python.exe -X utf8 tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric macro_f1
.\.venv\Scripts\python.exe -X utf8 tools/compare.py --a "runs/base_s*" --b "runs/aug_s*" --metric disease_recall
.\.venv\Scripts\python.exe -X utf8 -m src.plot_lab runs/base_s0 runs/base_s1 runs/base_s2 runs/base_s3 runs/base_s4 runs/aug_s0 runs/aug_s1 runs/aug_s2 runs/aug_s3 runs/aug_s4 --bars --metric macro_f1 --out runs/val_bars.png

# 6. Hiệu chuẩn ngưỡng trên val, đo test duy nhất 1 lần và chạy các thí nghiệm Bonus
.\.venv\Scripts\python.exe -X utf8 tools/calibrate.py runs/aug_s0 --rule recall --target 0.985
.\.venv\Scripts\python.exe -u -X utf8 -m src.eval_test_cls runs/aug_s0 --final --save-errors figures/test_errors_aug.png
.\.venv\Scripts\python.exe -u -X utf8 -m src.bonus_experiments onnx_int8 --run runs/aug_s0 --data data/beans
.\.venv\Scripts\python.exe -u -X utf8 -m src.bonus_experiments lr_sweep --data data/beans --arch mobilenet_v3_small --imgsz 160 --aug field
.\.venv\Scripts\python.exe -u -X utf8 -m src.bonus_experiments learning_curve --data data/beans --arch mobilenet_v3_small --imgsz 160 --epochs 20 --lr0 0.001 --schedule linear --aug field

# 7. Kiểm tra hồ sơ nộp bài trước khi push
.\.venv\Scripts\python.exe -X utf8 verify.py
```
