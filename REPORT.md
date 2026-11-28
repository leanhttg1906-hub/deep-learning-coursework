# BÁO CÁO CHI TIẾT — TOPIC 8: DỰ BÁO TIÊU THỤ NĂNG LƯỢNG ĐA BIẾN BẰNG TRANSFORMER ENCODER

> **Chủ đề:** Topic 8 — Multivariate Time-Series Regression  
> **Bộ dữ liệu:** UCI Appliances Energy Prediction (`data/energydata_complete.csv`)  
> **Mô hình chính:** Transformer Encoder thuần cho hồi quy chuỗi thời gian đa biến (`src/models/transformer.py`)  
> **Phần mở rộng theo đề:** So sánh với LSTM Baseline (`src/models/lstm.py`) & Phân tích Attention Maps (`src/attention.py`)

---

## Tóm tắt điều hành (Executive Summary)

Báo cáo trình bày quy trình xây dựng, huấn luyện, đánh giá và diễn giải hệ thống dự báo mức tiêu thụ điện năng thiết bị gia dụng (`Appliances`, đơn vị Wh) ở bước kế tiếp (10 phút sau) từ chuỗi lịch sử đa biến 4 giờ gần nhất trên bộ dữ liệu **UCI Appliances Energy Prediction** (`19,735` quan sát, `29` cột).

Bài làm bám sát chặt chẽ yêu cầu đề bài (**Phần 1: Transformer Encoder for Regression → Phần 2: So sánh với LSTM Baseline & Phân tích Attention Maps**) với 4 nguyên tắc cốt lõi:
1. **Không rò rỉ dữ liệu (Zero Data Leakage):** Chia tập nghiêm ngặt theo thứ tự thời gian (`70% Train / 15% Validation / 15% Test`), `StandardScaler` và ngưỡng vùng đỉnh tải (`P90 = 220 Wh`, `P95 = 340 Wh`) chỉ khớp duy nhất trên tập Train; tập Test được đánh giá **đúng một lần duy nhất** bằng Best Checkpoint chọn trên Validation.
2. **Tiền xử lý nhân quả chuyên biệt cho dữ liệu năng lượng:** Loại 2 cột nhiễu nhân tạo trùng nhau `rv1 == rv2`; khử dịch chuyển phân phối theo mùa (Đông → Xuân/Hè) bằng **Causal 24h Rolling Detrending**; nén phân phối lệch phải nặng bằng **không gian mục tiêu `log1p`** kết hợp **Phân rã Nền–Xung nhân quả** (`43` đặc trưng).
3. **Transformer Encoder thuần vượt trội LSTM Baseline cân bằng tham số trên Tập Test:**
   - **Transformer Encoder (`80,706` tham số):** đạt **`MAE = 23.41 Wh`**, **`RMSE = 59.19 Wh`**, **`R² = 0.577`**, **`MAPE = 18.29%`**, **`sMAPE = 18.19%`**, **`WAPE = 24.13%`**, **`MedAE = 8.70 Wh`** (nhỏ hơn 1 nấc đồng hồ `10 Wh`), **`Peak MAE = 141.92 Wh`**, **`Peak RMSE = 189.95 Wh`**.
   - **So với LSTM Baseline (`78,209` tham số, cùng dữ liệu & giao thức huấn luyện):** Transformer vượt trội ở cả Validation lẫn Test (`-1.94 Wh` RMSE, `+0.028` $R^2$), đặc biệt thắng rất mạnh ở vùng đỉnh tải (**`-6.77 Wh` Peak MAE**, **`-9.32 Wh` Peak RMSE**).
4. **Diễn giải minh bạch qua Attention Maps:** Trọng số **Temporal Pooling Attention** tương quan chặt và có ý nghĩa thống kê rất cao với tự tương quan thực nghiệm (Empirical ACF) của chuỗi `Appliances` (**Spearman $\rho = +0.7435, p = 3.14 \times 10^{-5}$**; **Pearson $r = +0.5515, p = 0.0052$**), đồng thời tự động phóng đại sự chú ý tại `-10 phút` trong pha giảm tải đột ngột `Spike Drop` (`0.091` vs `0.047` ở trạng thái bình thường).

---

## Mục lục

1. [Chương 1: Tổng quan đề bài & Tổ chức dự án](#chương-1-tổng-quan-đề-bài--tổ-chức-dự-án)
2. [Chương 2: Khám phá dữ liệu (EDA)](#chương-2-khám-phá-dữ-liệu-eda)
3. [Chương 3: Tiền xử lý nhân quả, Chia tập chống rò rỉ & Sliding Window](#chương-3-tiền-xử-lý-nhân-quả-chia-tập-chống-rò-rỉ--sliding-window)
4. [Chương 4: Mô hình Transformer Encoder thuần & Huấn luyện](#chương-4-mô-hình-transformer-encoder-thuần--huấn-luyện)
5. [Chương 5: Đánh giá trên Tập Test & Phân tích sai số chuyên sâu](#chương-5-đánh-giá-trên-tập-test--phân-tích-sai-số-chuyên-sâu)
6. [Chương 6: Phần mở rộng — So sánh LSTM Baseline & Phân tích Attention Maps](#chương-6-phần-mở-rộng--so-sánh-lstm-baseline--phân-tích-attention-maps)
7. [Chương 7: Hạn chế khách quan & Hướng phát triển](#chương-7-hạn-chế-khách-quan--hướng-phát-triển)

---

## Chương 1: Tổng quan đề bài & Tổ chức dự án

### 1.1. Yêu cầu đề bài (Topic 8)
- **Loại bài toán:** Multivariate Time-Series Regression (Hồi quy chuỗi thời gian đa biến).
- **Mục tiêu:** Dự báo tiêu thụ điện năng thiết bị (`Appliances`, Wh) tại thời điểm $t$ từ chuỗi đa biến quá khứ $[t-L, \dots, t-1]$.
- **Bộ dữ liệu:** UCI Appliances Energy Prediction (`data/energydata_complete.csv`).
- **Mô hình chính:** **Transformer Encoder for Regression**.
- **Phần mở rộng:** So sánh với **LSTM Baseline** và phân tích **Attention Maps**.

### 1.2. Tổ chức mã nguồn

```text
├── data/
│   └── energydata_complete.csv
├── notebook/
│   ├── 01_transformer_energy_prediction.ipynb
│   └── 02_extension_lstm_comparison_and_attention_analysis.ipynb
├── src/
│   ├── config.py              # Siêu tham số trung tâm & cố định seed=42
│   ├── data.py                # Load CSV, EDA, Feature Engineering nhân quả, Sliding Window
│   ├── metrics.py             # MAE/RMSE/MedAE/R2/MAPE/sMAPE/WAPE toàn tập & đỉnh tải, DM test
│   ├── trainer.py             # Vòng lặp huấn luyện, Early Stopping, Checkpoint, kiểm tra sức khỏe
│   ├── evaluation.py          # Phân rã sai số theo vùng tải, giờ trong ngày, sự kiện, phần dư
│   ├── plotting.py            # Các hàm vẽ biểu đồ đơn lẻ độ phân giải cao
│   ├── attention.py           # Trích xuất & phân tích Multi-Head Attention Maps, ACF Alignment
│   └── models/
│       ├── transformer.py     # Pre-LN Transformer Encoder thuần
│       └── lstm.py            # LSTM Baseline cân bằng số tham số
├── outputs/
│   ├── checkpoints/           # transformer_best.pt, lstm_best.pt
│   ├── figures/               # Hệ thống biểu đồ PNG đơn lẻ rõ nét
│   └── results/               # Lịch sử huấn luyện, dự báo Test & bảng đối chiếu (CSV/JSON)
├── de bai.jpg
├── README.md
└── REPORT.md
```

---

## Chương 2: Khám phá dữ liệu (EDA)

### 2.1. Tổng quan dữ liệu thô
- **Kích thước:** `19,735` dòng × `29` cột, liên tục từ **`2016-01-11 17:00:00`** đến **`2016-05-27 18:00:00`** (~`137` ngày).
- **Tính toàn vẹn:** `0` giá trị thiếu (`NaN`), `0` mốc thời gian trùng lặp, tăng đơn điệu tuyệt đối với bước lấy mẫu đều chính xác **`10 phút`**.
- **Nhóm biến:** Mục tiêu `Appliances` (Wh), chiếu sáng `lights` (Wh), nhiệt độ & độ ẩm 9 vùng trong nhà (`T1..T9`, `RH_1..RH_9`), khí tượng ngoài trời (`T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`), và 2 biến ngẫu nhiên `rv1`, `rv2`.

### 2.2. Năm vấn đề thực tế phát hiện khi EDA & Giải pháp xử lý

| # | Vấn đề phát hiện từ dữ liệu | Bằng chứng định lượng | Giải pháp nhân quả (Zero Leakage) |
|---|---|---|---|
| **1** | **Cột `date` dính chuỗi** | Dạng `2016-01-1117:00:00` (thiếu khoảng trắng giữa ngày và giờ). | Parse tường minh `format="%Y-%m-%d%H:%M:%S"` trong `load_raw_data()`. |
| **2** | **Hai cột nhiễu `rv1`, `rv2` trùng hệt nhau** | `max \|rv1 - rv2\| = 0.000000`, tương quan với `Appliances` chỉ `-0.011`. | **Loại bỏ hoàn toàn** `rv1`, `rv2`. |
| **3** | **Lượng tử hóa 10 Wh + Lệch phải cực mạnh & Xung đột biến** | `100%` giá trị chia hết cho `10 Wh`; `Median = 60 Wh`, `Mean = 97.7 Wh`, `P90 (Train) = 220 Wh`, `P95 = 340 Wh`, `Max = 1,080 Wh`. | Biến đổi mục tiêu **`log1p(y)`**, bổ sung **Phân rã Nền–Xung nhân quả**, tối ưu **Hybrid Loss (`0.5*L1 + 0.5*Huber`)** và đánh giá song song Toàn tập + Vùng đỉnh tải (`>=P90`, `>=P95`). |
| **4** | **Dịch chuyển mùa (Seasonal Covariate Shift)** | Train ở mùa đông (tháng 1–4), Val/Test sang xuân–hè (cuối tháng 4–5): cảm biến môi trường lệch tới **`+1.05σ`**. | Áp dụng **Causal 24h Rolling Detrending** (`x(t) - rolling_mean_24h(x, t)`) cho cả 24 cảm biến môi trường. |
| **5** | **Tính chu kỳ ngày–đêm & Tự tương quan** | ACF mạnh trong 4 giờ đầu (`Lag 1 = 0.753` → `Lag 24 = 0.114`), gần `0` ở 6 giờ (`0.021`), rồi **bật tăng trở lại `0.217` tại Lag 144 (24h)**. | Chọn cửa sổ `seq_len = 24` (4 giờ) + mã hóa chu kỳ (`hour_sin/cos`, `dow_sin/cos`, `is_weekend`) + độ trễ 24h `Appliances_lag144`, `Appliances_log_lag144`. |

### 2.3. Các biểu đồ khám phá dữ liệu (EDA)

![Appliances Distribution](outputs/figures/01_eda_distribution.png)
![Diurnal Load Profile](outputs/figures/01_eda_diurnal_profile.png)
![Autocorrelation Function](outputs/figures/01_eda_acf.png)
![7-Day Sample Trajectory](outputs/figures/01_eda_7day_sample.png)
![Pearson Correlations](outputs/figures/01_eda_correlations.png)
![Chronological Splits](outputs/figures/01_eda_chronological_splits.png)

---

## Chương 3: Tiền xử lý nhân quả, Chia tập chống rò rỉ & Sliding Window

### 3.1. Bộ 43 đặc trưng nhân quả (Zero Future Lookahead)

Sau khi cắt bỏ đúng `144` dòng đầu (không dùng `bfill`), ta thu được **`19,591` dòng × `43` đặc trưng** với `0 NaN`:

| Nhóm đặc trưng | Số cột | Danh sách cột | Vai trò kỹ thuật |
|---|---:|---|---|
| **1. Kênh tự hồi quy mục tiêu** | 1 | `Appliances_log1p` *(index `0`)* | Kênh đầu vào cho Residual Skip $\hat{z}_t = z_{t-1} + \Delta \hat{z}_t$, đồng nhất thang đo với `target_scaler`. |
| **2. Chiếu sáng** | 1 | `lights` | Chỉ báo trực tiếp hoạt động sinh hoạt trong nhà. |
| **3. Cảm biến môi trường đã khử trôi mùa 24h** | 24 | `T1..T9`, `RH_1..RH_9`, `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint` | Triệt tiêu dịch chuyển mùa đông→hè, giữ nguyên biến động nhiệt/ẩm cục bộ. |
| **4. Phân rã Nền–Xung nhân quả** | 10 | `Appliances`, `app_baseline_med6`, `app_spike_resid6`, `app_roll_mean3`, `app_roll_std6`, `app_roll_max6`, `app_delta1`, `app_delta3`, `app_log_delta1`, `lights_delta1` | Tách nền mượt (trung vị trượt 1h) khỏi xung cao tần và tốc độ thay đổi tức thời. |
| **5. Chu kỳ thời gian & Độ trễ 24h** | 7 | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `Appliances_lag144`, `Appliances_log_lag144` | Mã hóa khung giờ ngày–đêm, cuối tuần và thói quen cùng giờ hôm trước. |

### 3.2. Chia tập Chronological (`70 / 15 / 15`) & Sliding Window (`L = 24`)

| Tập dữ liệu | Số dòng | Số cửa sổ (Windows) | Khoảng thời gian mục tiêu | Mục đích |
|---|---:|---:|---|---|
| **Train (70%)** | `13,713` | **`13,689`** | `2016-01-12 21:00` → `2016-04-16 22:20` | Học trọng số; **duy nhất** nơi fit `StandardScaler` & tính ngưỡng `P90/P95`. |
| **Validation (15%)** | `2,939` | **`2,939`** | `2016-04-16 22:30` → `2016-05-07 08:10` | Giám sát hội tụ, giảm LR, Early Stopping, chọn Best Checkpoint. |
| **Test (15%)** | `2,939` | **`2,939`** | `2016-05-07 08:20` → `2016-05-27 18:00` | Đóng băng hoàn toàn; đánh giá **đúng 1 lần duy nhất**. |

- Mỗi mẫu mục tiêu tại thời điểm $t$ nhận cửa sổ đầu vào nhân quả `X` kích thước **`[24, 43]`** (từ $t-4\text{h}$ đến $t-10\text{m}$) để dự báo $z_t = \ln(1 + \text{Appliances}[t])$, sau đó quy đổi ngược $\hat{y}_t = \max(\exp(\hat{z}_t) - 1, 0)$.

---

## Chương 4: Mô hình Transformer Encoder thuần & Huấn luyện

### 4.1. Kiến trúc `TransformerEnergyRegressor` (`src/models/transformer.py`)

Kiến trúc **100% Transformer Encoder thuần** (`80,706` tham số huấn luyện được):

```text
Input X [B, 24, 43]
   ├──► Input Projection: Linear(43 → 64) + LayerNorm(64)
   ├──► Sinusoidal Positional Encoding + Dropout(0.15)
   ├──► 2 × Pre-LN Transformer Encoder Block
   │      • LayerNorm(64) → MultiheadAttention(d_model=64, nhead=4, dropout=0.15) → Residual (+)
   │      • LayerNorm(64) → FFN(64 → 128 → GELU → 64, dropout=0.15) → Residual (+)
   ├──► Final LayerNorm(64)
   ├──► Dual Temporal Readout Fusion [B, 128]: concat([h_last, TemporalAttentionPooling(h)])
   ├──► Regression Head: LayerNorm(128) → Linear(128 → 64) → GELU → Dropout(0.15) → Linear(64 → 1) → Δẑ_t
   └──► Log-Space Residual Skip: ẑ_t = X[:, -1, 0] + Δẑ_t  →  ŷ_t = max(expm1(inverse_scale(ẑ_t)), 0)
```

### 4.2. Cấu hình & Giám sát quá trình huấn luyện

- **Hàm mất mát:** `Hybrid = 0.5 × L1 + 0.5 × Huber(delta=1.0)` trong không gian `log1p`.
- **Tối ưu hóa:** `AdamW(lr=5e-4, weight_decay=5e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)`, `Gradient Clipping (max_norm=1.0)`, `batch_size=256`, `EarlyStopping(patience=8)`.
- **Kết quả hội tụ:** Best Checkpoint tại **Epoch 10 / 18**; `Train Loss` giảm `0.2448 → 0.2255`, `Val Loss` giảm `0.2052 → 0.1904` và ổn định phẳng sau best epoch (drift chỉ **`+0.95%`**, không overfit).

![Transformer Loss Curve](outputs/figures/01_trf_loss_curve.png)
![Transformer Val MAE RMSE](outputs/figures/01_trf_val_mae_rmse.png)
![Transformer Val Peak Error](outputs/figures/01_trf_val_peak_error.png)
![Transformer LR and Grad Norm](outputs/figures/01_trf_lr_gradnorm.png)

---

## Chương 5: Đánh giá trên Tập Test & Phân tích sai số chuyên sâu

### 5.1. Kết quả Transformer Encoder trên Tập Test (`n = 2,939`, Single-Pass)

| Mô hình | Params | MAE (Wh) | RMSE (Wh) | MedAE (Wh) | $R^2$ | MAPE (%) | sMAPE (%) | WAPE (%) | Normal MAE (`<220`) | Peak MAE (`>=220`) | Peak RMSE (`>=220`) | Extreme Peak MAE (`>=340`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Transformer Encoder** | 80,706 | **23.41** | **59.19** | **8.70** | **0.577** | **18.29%** | **18.19%** | **24.13%** | **12.97** | **141.92** | **189.95** | **221.07** |

### 5.2. Phân tích sai số theo Vùng tải, Sự kiện & 4 biểu đồ chi tiết

| Phân nhóm trên tập Test | Số mẫu | Mean Actual (Wh) | Mean Pred (Wh) | MAE (Wh) | RMSE (Wh) | Bias (Wh) |
|---|---:|---:|---:|---:|---:|---:|
| **Normal (`< 220 Wh`)** | 2,701 | 73.84 | 75.77 | **12.97** | **25.16** | +1.93 |
| **Peak (`220–339 Wh`)** | 132 | 269.39 | 216.65 | **78.36** | **102.59** | -52.74 |
| **Extreme Peak (`>= 340 Wh`)** | 106 | 473.58 | 267.97 | 221.07 | 260.59 | -205.61 |
| **Steady / Gradual** | 2,736 | 85.46 | 85.81 | **11.88** | **19.80** | +0.35 |
| **Spike Drop (`Δy <= -100 Wh`)** | 100 | 115.60 | 191.50 | **102.26** | **116.21** | +75.90 |
| **Spike Onset (`Δy >= +100 Wh`)** | 103 | 386.60 | 137.47 | 253.04 | 276.48 | -249.14 |

![Transformer 4-Day Forecast](outputs/figures/01_trf_test_4day_forecast.png)
![Transformer Predicted vs Actual](outputs/figures/01_trf_pred_vs_actual.png)
![Transformer Hourly MAE](outputs/figures/01_trf_hourly_mae.png)
![Transformer Residual Distribution](outputs/figures/01_trf_residual_dist.png)

- **Phân phối phần dư:** Đỉnh nhọn tập trung sát `0` (`p50 = -0.17 Wh`, `MedAE = 8.70 Wh`), tự tương quan bậc 1 của phần dư `lag1 = -0.031` gần như bằng 0.
- **Nguyên nhân sai số lớn ở `Spike Onset`:** Khi người dùng bất ngờ bật thiết bị công suất lớn (`+300` đến `+530 Wh` trong 10 phút), cảm biến nhiệt/ẩm trong nhà chỉ tăng **sau** khi thiết bị đã bật 10 phút nên đây là giới hạn bất định tự nhiên (*aleatoric uncertainty*) của bài toán hồi quy điểm nhân quả.

---

## Chương 6: Phần mở rộng — So sánh LSTM Baseline & Phân tích Attention Maps

### 6.1. So sánh công bằng: Transformer Encoder vs LSTM Baseline

**`LSTMEnergyRegressor`** (`src/models/lstm.py`: 2 tầng LSTM, `hidden_size = 64`, `dropout = 0.15`, LayerNorm, Last+Mean Pooling, Log-Space Residual Skip) có **`78,209` tham số** (chênh `< 3.1%` so với `80,706` tham số của Transformer) và được huấn luyện trên **chính xác cùng 43 đặc trưng, cùng chia tập, cùng hàm loss và lịch học**.

![LSTM Loss Curve](outputs/figures/02_lstm_loss_curve.png)
![Overall MAE RMSE Comparison](outputs/figures/02_cmp_overall_bars.png)
![Peak MAE RMSE Comparison](outputs/figures/02_cmp_peak_bars.png)
![Validation Loss Transformer vs LSTM](outputs/figures/02_cmp_val_loss_curve.png)
![Validation Peak RMSE Transformer vs LSTM](outputs/figures/02_cmp_val_peak_rmse_curve.png)
![4-Day Forecast Transformer vs LSTM](outputs/figures/02_cmp_4day_forecast.png)
![Hourly MAE Transformer vs LSTM](outputs/figures/02_cmp_hourly_mae.png)

| Tiêu chí so sánh | LSTM Baseline | **Transformer Encoder** | Nhận xét |
|---|---:|---:|---|
| Số tham số | 78,209 | 80,706 | Cân bằng (~3% chênh lệch) |
| Best Epoch / Tổng Epochs | `16 / 24` | **`10 / 18`** | Transformer hội tụ nhanh hơn theo số epoch |
| Sức khỏe huấn luyện | Đạt chuẩn (drift `+2.16%`) | Đạt chuẩn (**drift `+0.95%`**) | Transformer ổn định hơn sau best epoch |
| **Val MAE / RMSE / Peak MAE** | `23.30 / 60.53 / 162.07` | **`22.66 / 58.25 / 149.49`** | Transformer vượt trội toàn diện trên Val |
| **Test MAE / RMSE / $R^2$** | `23.70 / 61.13 / 0.549` | **`23.41 / 59.19 / 0.577`** | Transformer tốt hơn **`-1.94 Wh` RMSE**, **`+0.028` $R^2$** |
| **Test sMAPE / WAPE** | `18.37% / 24.43%` | **`18.19% / 24.13%`** | Transformer tốt hơn trên cả hai chỉ số % |
| **Test Peak MAE / Peak RMSE** | `148.69 / 199.27` | **`141.92 / 189.95`** | **Transformer thắng mạnh: `-6.77 Wh` Peak MAE & `-9.32 Wh` Peak RMSE** |
| **Test Extreme Peak MAE / RMSE** | `232.48 / 274.85` | **`221.07 / 260.59`** | Transformer giảm **`-11.41 Wh` MAE** & **`-14.26 Wh` RMSE** ở đỉnh cực đại |
| Khả năng diễn giải | Hộp đen (trạng thái ẩn) | **Minh bạch (Attention Maps)** | Ưu thế rõ rệt của Transformer |

### 6.2. Phân tích Attention Maps của Transformer Encoder (`src/attention.py`)

Từ `transformer_best.pt`, ta trích xuất toàn bộ ma trận tự chú ý **`[2,939 × 4 × 24 × 24]`** cho cả 2 tầng Encoder và vector **Temporal Pooling Attention `[2,939 × 24]`** trên toàn Tập Test.

#### Bản đồ nhiệt Multi-Head Self-Attention (2 Layers × 4 Heads)
![Layer 1 Head 1-2](outputs/figures/02_attention_l1_h1_h2.png)
![Layer 1 Head 3-4](outputs/figures/02_attention_l1_h3_h4.png)
![Layer 2 Head 1-2](outputs/figures/02_attention_l2_h1_h2.png)
![Layer 2 Head 3-4](outputs/figures/02_attention_l2_h3_h4.png)

| Layer — Head | Entropy (nats) | Recent `<=30m` (%) | Mid `40m–2h` (%) | Long `>2h` (%) | Mean Lag (phút) | Top Lag (phút) | Vai trò chuyên môn hóa |
|---|---:|---:|---:|---:|---:|---:|---|
| Layer 1 — Head 1 | 3.044 | 9.8% | 30.8% | **59.5%** | 139.0 | -200m | Bối cảnh dài hạn đầu cửa sổ 4h |
| Layer 1 — Head 2 | 3.076 | 8.8% | 37.5% | **53.7%** | 134.4 | -230m | Bối cảnh trung–dài hạn |
| Layer 1 — Head 3 | 3.057 | 8.5% | 32.4% | **59.0%** | 138.3 | -200m | Bối cảnh dài hạn |
| Layer 1 — Head 4 | 3.045 | 8.7% | 37.3% | **54.0%** | 132.8 | -130m | Chuyển tiếp trung–dài hạn |
| Layer 2 — Head 1 | 3.016 | 10.3% | 38.2% | 51.5% | 126.6 | -150m | Tích hợp bối cảnh tổng thể |
| Layer 2 — Head 2 | 3.035 | 9.5% | 30.0% | **60.6%** | 142.7 | -240m | Neo mức nền đầu cửa sổ (`-240m`) |
| Layer 2 — Head 3 | 3.037 | **14.5%** | 38.2% | 47.4% | **119.5** | -120m | Tập trung mạnh nhất vào lịch sử gần |
| **Layer 2 — Head 4** | **2.818** | 7.2% | **47.7%** | 45.1% | 124.8 | **-90m** | **Head sắc nét nhất**, bám chu kỳ ~1.5–2h của thiết bị |

#### Attention theo trạng thái tải, Đối chiếu Empirical ACF & Case Study đỉnh `850 Wh`
![Attention by Load Regime](outputs/figures/02_attention_by_regime.png)
![Attention vs Empirical ACF](outputs/figures/02_attention_vs_acf.png)
![Peak Case Study](outputs/figures/02_attention_peak_casestudy.png)

1. **Attention theo trạng thái tải:** Trong trạng thái `Spike Drop` (`Δy <= -100 Wh`), trọng số chú ý tại **`-10 phút` tăng vọt lên `0.091`** (gần gấp đôi trạng thái bình thường `0.047`), cho phép mô hình đón đầu nhịp hạ tải nhanh nhạy.
2. **Đối chiếu tự tương quan thực nghiệm (Empirical ACF):** Trọng số Temporal Pooling Attention tương quan mạnh và có ý nghĩa thống kê rất cao với Empirical ACF trên toàn bộ 24 độ trễ (**Spearman $\rho = +0.7435, p = 3.14 \times 10^{-5}$**; **Pearson $r = +0.5515, p = 0.0052$**).
3. **Case Study ca đỉnh tải `850 Wh`:** Khi tải tăng tốc đột ngột `130 → 390 → 420 → 710 Wh`, trọng số chú ý bùng nổ chính xác tại điểm khởi phát `-20 phút` (`~0.11`).

---

## Chương 7: Hạn chế khách quan & Hướng phát triển

1. **Hạn chế khách quan:**
   - Ở các pha **Spike Onset** hoàn toàn đột ngột (`+300` đến `+530 Wh` trong 10 phút) do hành vi con người không có tín hiệu cảm biến báo trước, mọi mô hình hồi quy điểm nhân quả đều tồn tại bất định tự nhiên.
   - Trên CPU với cửa sổ ngắn $L=24$, thời gian huấn luyện Transformer dài hơn LSTM, nhưng đổi lại cho độ chính xác tổng quát hóa vùng đỉnh tải và khả năng diễn giải vượt trội.
2. **Hướng phát triển thực tế:**
   - **Dự báo khoảng phân vị (Quantile Regression `P10 / P50 / P90`):** Mở rộng Regression Head từ `Linear(64 → 1)` thành `Linear(64 → 3)` với Pinball Loss để vừa dự báo trung tâm `P50`, vừa cảnh báo cận trên `P90` cho khung giờ cao điểm (`17:30–18:50`).
   - **Tích hợp tín hiệu báo trước thật:** Kết hợp thêm cảm biến chuyển động (Occupancy), lịch thiết bị thông minh (Smart-Plug) hoặc đo tách tải (NILM).
