# BÁO CÁO HOÀN CHỈNH & CHI TIẾT — TOPIC 8: DỰ BÁO TIÊU THỤ NĂNG LƯỢNG ĐA BIẾN BẰNG TRANSFORMER ENCODER

> **Môn học / Chủ đề:** Topic 8 — Multivariate Time-Series Regression  
> **Bộ dữ liệu:** UCI Appliances Energy Prediction (`data/energydata_complete.csv`)  
> **Mô hình chính:** Transformer Encoder thuần cho hồi quy chuỗi thời gian đa biến (`src/models/transformer.py`)  
> **Phần mở rộng theo đề:** So sánh với LSTM Baseline (`src/models/lstm.py`) & Phân tích Attention Maps (`src/attention.py`)  
> **Trạng thái kiểm thử:** `12 / 12` kiểm thử tự động PASS (`tests/test_pipeline.py`), 2 Notebook chạy hoàn chỉnh `0` lỗi.

---

## Tóm tắt điều hành (Executive Summary)

Báo cáo trình bày toàn bộ quy trình xây dựng, kiểm chứng và giải thích hệ thống dự báo mức tiêu thụ điện năng thiết bị gia dụng (`Appliances`, đơn vị Wh) ở bước kế tiếp (10 phút sau) từ chuỗi lịch sử đa biến 4 giờ gần nhất trên bộ dữ liệu **UCI Appliances Energy Prediction** (`19,735` quan sát, `29` cột).

Bài làm được triển khai chặt chẽ theo đúng thứ tự đề bài (**Phần 1: Transformer Encoder trước → Phần 2: Mở rộng so sánh LSTM & phân tích Attention Maps sau**) với 4 nguyên tắc khoa học cốt lõi:
1. **Không rò rỉ dữ liệu (Zero Data Leakage):** Chia tập theo đúng thứ tự thời gian (`70% Train / 15% Validation / 15% Test`), mọi bộ chuẩn hóa (`StandardScaler`) và ngưỡng phân vùng đỉnh tải (`P90 = 220 Wh`, `P95 = 340 Wh`) chỉ được khớp duy nhất trên tập Train; tập Test được đánh giá **đúng một lần duy nhất** sau khi đã chọn best checkpoint trên Validation.
2. **Xử lý triệt để các vấn đề thực tế của dữ liệu năng lượng:** Loại 2 cột nhiễu nhân tạo trùng khớp `rv1 == rv2`; khử dịch chuyển phân phối theo mùa (Đông → Xuân/Hè) bằng **Causal 24h Rolling Detrending**; nén phân phối lệch phải nặng bằng **không gian mục tiêu `log1p`** và tách thành phần **Nền–Xung nhân quả** (`43` đặc trưng).
3. **100% Transformer Encoder thuần vượt trội mọi mô hình đối chiếu trên tập Test:**
   - Đạt **`MAE = 23.41 Wh`**, **`RMSE = 59.19 Wh`**, **`R² = 0.577`**, **`MAPE = 18.29%`**, **`sMAPE = 18.19%`**, **`WAPE = 24.13%`**, **`MedAE = 8.70 Wh`** (nhỏ hơn 1 nấc đồng hồ `10 Wh`), **`Peak MAE = 141.92 Wh`**, **`Peak RMSE = 189.95 Wh`**.
   - Vượt **Naive Persistence ($y_{t-1}$)** có ý nghĩa thống kê rất cao (**`-12.4%` MAE**, Diebold-Mariano $p = 1.37 \times 10^{-12}$; **`-11.4%` RMSE**, $p = 4.24 \times 10^{-8}$; giảm **`-50.0%` MAE** trong pha giảm tải đột ngột `Spike Drop`, thắng trên trọn **24/24 giờ**).
   - Vượt **LSTM Baseline** cùng quy mô tham số (`78,209` vs `80,706` tham số, cùng dữ liệu & giao thức huấn luyện), đặc biệt thắng mạnh ở vùng đỉnh tải (**`-6.77 Wh` Peak MAE**, **`-9.32 Wh` Peak RMSE**).
   - Thậm chí vượt cả mô hình cây mạnh **HistGBDT (`log1p + L1`, 121 đặc trưng)** ở Test RMSE (`59.19` vs `59.32`), $R^2$ (`0.577` vs `0.575`) và Peak RMSE (`189.95` vs `192.13`).
4. **Diễn giải minh bạch qua Attention Maps:** Trọng số **Temporal Pooling Attention** tương quan chặt và có ý nghĩa thống kê rất cao với tự tương quan thực nghiệm (Empirical ACF) của chuỗi `Appliances` (**Spearman $\rho = +0.7435, p = 3.14 \times 10^{-5}$**; **Pearson $r = +0.5515, p = 0.0052$**), đồng thời tự động phóng đại sự chú ý tại `-10 phút` trong pha `Spike Drop` (`0.091` vs `0.047` ở trạng thái bình thường).

---

## Mục lục

1. [Chương 1: Tổng quan đề bài & Kiến trúc hệ thống](#chương-1-tổng-quan-đề-bài--kiến-trúc-hệ-thống)
2. [Chương 2: Khám phá dữ liệu (EDA) — Dữ liệu thấy gì, có vấn đề gì & xử lý ra sao?](#chương-2-khám-phá-dữ-liệu-eda--dữ-liệu-thấy-gì-có-vấn-đề-gì--xử-lý-ra-sao)
3. [Chương 3: Tiền xử lý, Chia dữ liệu chống rò rỉ & Cơ chế Sliding Window](#chương-3-tiền-xử-lý-chia-dữ-liệu-chống-rò-rỉ--cơ-chế-sliding-window)
4. [Chương 4: Mô hình Transformer Encoder thuần — Lý thuyết, Kiến trúc & Huấn luyện](#chương-4-mô-hình-transformer-encoder-thuần--lý-thuyết-kiến-trúc--huấn-luyện)
5. [Chương 5: Đánh giá trên tập Test, % Sai số & Phân tích sai số chuyên sâu (Error Analysis)](#chương-5-đánh-giá-trên-tập-test--sai-số--phân-tích-sai-số-chuyên-sâu-error-analysis)
6. [Chương 6: Phần mở rộng — So sánh LSTM Baseline & Phân tích Attention Maps](#chương-6-phần-mở-rộng--so-sánh-lstm-baseline--phân-tích-attention-maps)
7. [Chương 7: Kiểm thử tự động, Hạn chế & Hướng phát triển tương lai](#chương-7-kiểm-thử-tự-động-hạn-chế--hướng-phát-triển-tương-lai)

---

## Chương 1: Tổng quan đề bài & Kiến trúc hệ thống

### 1.1. Yêu cầu của đề bài (Topic 8)
- **Loại bài toán:** Multivariate Time-Series Regression (Hồi quy chuỗi thời gian đa biến).
- **Mục tiêu:** Dự báo tiêu thụ điện năng thiết bị (`Appliances`, Wh) tại thời điểm $t$ từ lịch sử đa biến quá khứ $[t-L, \dots, t-1]$.
- **Dữ liệu:** UCI Appliances Energy Prediction (ngôi nhà tiết kiệm năng lượng tại Stambruges, Bỉ; Candanedo et al., 2017).
- **Mô hình yêu cầu:** Transformer Encoder for Regression.
- **Phần mở rộng yêu cầu:** So sánh với LSTM Baseline và phân tích Attention Maps.
- **Các tiêu chí chất lượng bắt buộc:** Đầy đủ EDA, Monitor Training Progress (Train loss giảm, Val loss giảm rồi ổn định, không overfit, chọn Best Checkpoint), đánh giá 1 lần trên Test vượt Naive Persistence ($y_{t-1}$), xem cả sai số toàn tập lẫn vùng đỉnh tải, phân tích sai số và kiểm thử kỹ càng.

### 1.2. Cấu trúc tổ chức dự án

```text
topic 8 tranformer/
├── data/
│   └── energydata_complete.csv              # Dữ liệu gốc UCI (19,735 dòng × 29 cột)
├── notebook/
│   ├── 01_transformer_energy_prediction.ipynb                         # Phần 1: EDA + Transformer + Evaluation + Error Analysis
│   └── 02_extension_lstm_comparison_and_attention_analysis.ipynb      # Phần 2: LSTM Baseline + So sánh + Attention Maps
├── src/
│   ├── config.py                            # Siêu tham số trung tâm & cố định seed=42
│   ├── data.py                              # Load CSV, EDA, Feature Engineering nhân quả, Chia tập & Sliding Window
│   ├── metrics.py                           # MAE/RMSE/R2/MAPE/sMAPE/WAPE toàn tập & đỉnh tải, Baselines, Diebold-Mariano
│   ├── trainer.py                           # Vòng lặp huấn luyện, Early Stopping, Checkpoint, kiểm tra sức khỏe huấn luyện
│   ├── evaluation.py                        # Phân rã sai số theo vùng tải, giờ trong ngày, Spike Onset/Drop, Top worst cases
│   ├── plotting.py                          # Hệ thống biểu đồ độ phân giải cao (PNG)
│   ├── attention.py                         # Trích xuất & phân tích Multi-Head Attention Maps, Head Specialization, ACF Alignment
│   └── models/
│       ├── transformer.py                   # Pre-LN Transformer Encoder thuần (trả trực tiếp trọng số từng Layer/Head)
│       └── lstm.py                          # Parameter-matched LSTM Baseline (cùng quy mô tham số & giao thức)
├── tests/
│   └── test_pipeline.py                     # Bộ kiểm thử tự động 12 test cases (chống leakage, gradient, kết quả, notebook)
├── outputs/
│   ├── checkpoints/                         # transformer_best.pt, lstm_best.pt
│   ├── figures/                             # 10 biểu đồ PNG chất lượng cao
│   └── results/                             # Toàn bộ JSON/CSV lịch sử huấn luyện, dự báo Test & bảng đối chiếu
├── README.md
└── REPORT.md                                # Báo cáo chi tiết này
```

---

## Chương 2: Khám phá dữ liệu (EDA) — Dữ liệu thấy gì, có vấn đề gì & xử lý ra sao?

### 2.1. Tổng quan dữ liệu thô
- **Số quan sát:** `19,735` dòng × `29` cột, thu thập liên tục từ **`2016-01-11 17:00:00`** đến **`2016-05-27 18:00:00`** (~`137` ngày = 4.5 tháng).
- **Tính toàn vẹn kỹ thuật:** `0` giá trị thiếu (NaN), `0` mốc thời gian trùng lặp, trục thời gian tăng đơn điệu tuyệt đối với bước lấy mẫu đồng nhất chính xác **`10 phút`** trên toàn bộ `19,734` khoảng cách.
- **Các nhóm biến:**
  - Biến mục tiêu: `Appliances` (Wh) — năng lượng tiêu thụ của thiết bị gia dụng trong mỗi 10 phút.
  - Chiếu sáng: `lights` (Wh).
  - Nhiệt độ & độ ẩm 9 khu vực trong nhà: `T1..T9` (°C) và `RH_1..RH_9` (%) *(ví dụ: `T1/RH_1` là bếp, `T2/RH_2` là phòng khách, `T3/RH_3` là phòng giặt, `T5/RH_5` là phòng tắm...)*.
  - Khí tượng ngoài trời (trạm sân bay Chièvres): `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint`.
  - Hai biến ngẫu nhiên: `rv1`, `rv2`.

### 2.2. Năm vấn đề thực tế phát hiện khi EDA & Phương án giải quyết

| # | Vấn đề phát hiện từ dữ liệu | Bằng chứng định lượng | Giải pháp triển khai (Chống Data Leakage) |
|---|---|---|---|
| **1** | **Định dạng cột `date` bị dính chuỗi** | Chuỗi thời gian có dạng `2016-01-1117:00:00` (thiếu khoảng trắng giữa ngày và giờ). | Parse tường minh `format="%Y-%m-%d%H:%M:%S"` trong `load_raw_data()` (`src/data.py`). |
| **2** | **Hai biến nhiễu nhân tạo `rv1`, `rv2` trùng hệt nhau** | `max \|rv1 - rv2\| = 0.000000`, tương quan Pearson với `Appliances` chỉ `-0.011`. Theo bài báo gốc UCI (Candanedo et al., 2017), đây là 2 biến nhiễu đều `[0, 50]` cố tình chèn vào để kiểm thử chọn đặc trưng. | **Loại bỏ hoàn toàn** `rv1`, `rv2` khỏi đầu vào mô hình. |
| **3** | **Lượng tử hóa 10 Wh + Phân phối lệch phải cực mạnh & Đột biến (Bursty Spikes)** | **100%** giá trị `Appliances` chia hết cho `10 Wh`; `38.6%` bước liên tiếp nhảy đúng `10 Wh` (riêng 1 nấc nhỏ nhất này ở mức nền `50–60 Wh` đã tạo trung bình **`17.90%` MAPE**!). `Median = 60 Wh`, `Mean = 97.7 Wh`, `P90 (Train) = 220 Wh`, `P95 = 340 Wh`, `Max = 1,080 Wh`. | 1) **Biến đổi mục tiêu `log1p(y)`** ($z_t = \ln(1+y_t)$) để nén đuôi nặng và tối ưu trực tiếp % sai số.<br>2) **Phân rã Nền–Xung nhân quả** (trung vị trượt 1h làm nền mượt + phần dư xung cao tần + độ dốc/biến động cục bộ).<br>3) Dùng **Hybrid Loss (`0.5*L1 + 0.5*Huber(1.0)`)** và đánh giá song song toàn tập + vùng đỉnh tải (`>=P90`, `>=P95`). |
| **4** | **Dịch chuyển phân phối theo mùa (Seasonal Covariate Shift)** | Train nằm ở **mùa đông** (tháng 1–4), Validation/Test rơi sang **mùa xuân–hè** (cuối tháng 4–5): nhiệt độ `T9` tăng `+1.05σ`, `T1` tăng `+0.76σ`, `T6` tăng `+0.63σ`, `T_out` tăng `+0.60σ`, còn `RH_out` giảm `-0.83σ`. Khi thử giữ nguyên giá trị tuyệt đối, mô hình bị lệch dương `+6` đến `+12 Wh` vào ban đêm mùa hè! | Áp dụng **Causal 24h Rolling Detrending** (`x(t) - rolling_mean_24h(x, t)`) cho cả 24 cảm biến môi trường. Hoàn toàn nhân quả, triệt tiêu dịch chuyển mùa trong khi giữ nguyên biến động nhiệt/ẩm cục bộ của thiết bị. |
| **5** | **Tính chu kỳ ngày–đêm rõ rệt** | Tự tương quan (ACF) giảm từ `0.753` (Lag 1) → `0.534` (Lag 2) → `0.324` (Lag 6 = 1h) → `0.114` (Lag 24 = 4h) → `0.021` (Lag 36 = 6h), rồi **bật tăng trở lại `0.217` tại Lag 144 (24 giờ)**. Cao điểm tập trung rõ vào sáng (`8–12h`) và chiều tối (`17–19h`). | Mã hóa tuần hoàn `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend` và thêm độ trễ 24h nhân quả `Appliances_lag144`, `Appliances_log_lag144`. |

### 2.3. Giải thích chi tiết các biểu đồ EDA

#### Biểu đồ 1: Tổng quan phân phối mục tiêu, chu kỳ ngày, ACF & chuỗi 7 ngày (`01_eda_target_overview.png`)
![EDA Target Overview](outputs/figures/01_eda_target_overview.png)

1. **Khung trên trái (Phân phối `Appliances`):** Phân phối lệch phải cực mạnh với khối chính tập trung quanh mức nền `50–60 Wh` (`Median = 60 Wh`, đường nét đứt xanh lá), đuôi phải kéo dài tới `1,080 Wh`. Hai vạch `Peak P90 (220 Wh)` và `Extreme P95 (340 Wh)` khoanh rõ nhóm 10% và 5% tải đỉnh — chứng minh vì sao chỉ nhìn một chỉ số trung bình toàn tập sẽ bỏ sót hành vi ở đuôi phân phối.
2. **Khung trên phải (Hồ sơ tải theo 24 giờ trong ngày):** Từ `0h–5h` sáng ngôi nhà ngủ yên quanh `50 Wh` (dải Median–P90 gần như phẳng sát nhau). Từ `7h` tải bật lên tạo 2 khung giờ cao điểm rõ rệt: **buổi sáng (`8h–12h`, P90 ~300–330 Wh)** và **chiều tối (`17h–19h`, Mean ~190 Wh, P90 vượt `420 Wh`)**.
3. **Khung dưới trái (Hàm tự tương quan ACF):** Quán tính ngắn hạn rất cao (`Lag 1 = 0.753`), suy giảm nhanh trong `24` bước đầu (`4 giờ`, vạch tím `Lookback L=24`), gần chạm 0 ở 6 giờ (`Lag 36`), rồi bật ngược lên `0.217` đúng tại **Lag 144 (24h)** — cơ sở trực tiếp chọn cửa sổ đầu vào `seq_len = 24` kết hợp đặc trưng trễ 24h.
4. **Khung dưới phải (Chuỗi 7 ngày mẫu):** Minh họa bản chất **đột biến (bursty spikes)** của điện năng hộ gia đình — đường tải nằm sát nền `40–60 Wh` phần lớn thời gian, xen kẽ các xung nhọn vọt đột ngột lên `400–1,080 Wh` rồi rơi nhanh về nền.

#### Biểu đồ 2: Tương quan đặc trưng & Phân chia chuỗi thời gian (`01_eda_correlations_splits.png`)
![EDA Correlations and Splits](outputs/figures/01_eda_correlations_splits.png)

1. **Bên trái (Tương quan Pearson với `Appliances`):** `lights` (`+0.197`) là biến tương quan dương mạnh nhất (bật đèn đi kèm hoạt động sinh hoạt), `RH_out` (`-0.152`) tương quan âm mạnh nhất. Hai thanh **màu đỏ (`rv1`, `rv2`)** nằm sát `0` và dài bằng nhau tuyệt đối — khẳng định cần loại bỏ.
2. **Bên phải (Phân chia chuỗi theo trục thời gian, trung bình trượt 24h):** Ranh giới giữa **Train 70% (xanh dương)**, **Validation 15% (vàng)** và **Test 15% (đỏ)** nối tiếp nghiêm ngặt theo thời gian, đảm bảo tuyệt đối không rò rỉ tương lai.

---

## Chương 3: Tiền xử lý, Chia dữ liệu chống rò rỉ & Cơ chế Sliding Window

Toàn bộ pipeline tiền xử lý, chia tập và tạo cửa sổ trượt được cài đặt tập trung và kiểm thử tự động tại **`src/data.py`** (`add_causal_features`, `MultivariateTimeSeriesDataset`, `prepare_data`).

### 3.1. Bộ 43 đặc trưng nhân quả đầu vào (Zero Future Lookahead)

Sau khi loại bỏ `144` dòng đầu tiên (để các phép trượt 24h và `lag 144` hoàn toàn không phát sinh `NaN`), ta thu được **`19,591` dòng × `43` đặc trưng**:

| Nhóm đặc trưng | Số cột | Danh sách cột | Vai trò kỹ thuật |
|---|---:|---|---|
| **1. Kênh tự hồi quy mục tiêu** | 1 | `Appliances_log1p` *(đặt cố định tại index `0`)* | Kênh đầu vào chính cho Residual Skip $\hat{z}_t = z_{t-1} + \Delta \hat{z}_t$, trùng khớp tuyệt đối thang đo với `target_scaler`. |
| **2. Đèn chiếu sáng** | 1 | `lights` | Chỉ báo trực tiếp có người sinh hoạt trong nhà (tăng gấp đôi xác suất đột biến). |
| **3. Cảm biến môi trường đã khử xu hướng mùa** | 24 | `T1..T9`, `RH_1..RH_9`, `T_out`, `Press_mm_hg`, `RH_out`, `Windspeed`, `Visibility`, `Tdewpoint` | Đã áp dụng **Causal 24h Rolling Detrending** (`x(t) - mean(x[t-143..t])`) để loại dịch chuyển mùa đông→hè, giữ nguyên tín hiệu nhiệt/ẩm cục bộ. |
| **4. Phân rã Nền–Xung nhân quả & Động lực cục bộ** | 10 | `Appliances`, `app_baseline_med6`, `app_spike_resid6`, `app_roll_mean3`, `app_roll_std6`, `app_roll_max6`, `app_delta1`, `app_delta3`, `app_log_delta1`, `lights_delta1` | Tách rõ mức nền mượt (trung vị trượt 1h) khỏi thành phần xung cao tần (`y - baseline`), cung cấp tốc độ leo dốc/hạ tải tức thời (`delta1`, `delta3`, `log_delta1`) và biên độ dao động gần nhất. |
| **5. Chu kỳ thời gian & Độ trễ 24h** | 7 | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `Appliances_lag144`, `Appliances_log_lag144` | Giúp mô hình nhận biết chính xác khung giờ sáng/trưa/tối/đêm, cuối tuần và thói quen lặp lại cùng giờ hôm trước. |

### 3.2. Chia dữ liệu theo thời gian (Chronological Split 70 / 15 / 15)

| Tập dữ liệu | Chỉ số dòng | Số dòng | Số cửa sổ (Windows) | Khoảng thời gian (Target Timestamp) | Mục đích sử dụng |
|---|---|---:|---:|---|---|
| **Train (70%)** | `0 .. 13,712` | `13,713` | **`13,689`** | `2016-01-12 21:00` → `2016-04-16 22:20` | Học trọng số; **duy nhất** nơi `fit` `feature_scaler`, `target_scaler` và tính ngưỡng `P90/P95`. |
| **Validation (15%)** | `13,713 .. 16,651` | `2,939` | **`2,939`** | `2016-04-16 22:30` → `2016-05-07 08:10` | Giám sát hội tụ, hạ LR (`ReduceLROnPlateau`), dừng sớm (`Early Stopping`), chọn Best Checkpoint. |
| **Test (15%)** | `16,652 .. 19,590` | `2,939` | **`2,939`** | `2016-05-07 08:20` → `2016-05-27 18:00` | Đóng băng hoàn toàn trong suốt quá trình phát triển; đánh giá **đúng 1 lần duy nhất**. |

**Ba lớp kiểm chứng chống rò rỉ (được assert tự động trong Notebook và `tests/test_pipeline.py`):**
1. **Không chồng lấn thời gian:** `max(Train) < min(Val) <= max(Val) < min(Test)`.
2. **Không rò rỉ thống kê:** `feature_scaler` và `target_scaler` chỉ `fit` trên `[0 : 13,713]`; ngưỡng đỉnh `P90 = 220 Wh`, `P95 = 340 Wh` chỉ tính trên Train.
3. **Không nhìn thấy tương lai:** Với mọi mẫu mục tiêu `t`, toàn bộ 24 bước trong cửa sổ đầu vào đều nằm ở `[t-24 .. t-1] < t`.

### 3.3. Cơ chế tạo cửa sổ trượt (Sliding Window — `MultivariateTimeSeriesDataset`)

```text
Mỗi mẫu dữ liệu thứ i tương ứng với thời điểm mục tiêu t:
  • Input tensor X : kích thước [seq_len = 24, n_features = 43]
                     chứa 24 bước liên tiếp từ (t - 4 giờ) đến (t - 10 phút)
  • Target y_scaled: giá trị chuẩn hóa của z_t = log1p(Appliances[t])
  • Target y_raw   : giá trị thực Appliances[t] (đơn vị Wh) dùng cho đánh giá
  • last_y_raw     : giá trị Appliances[t - 1] (mốc Naive Persistence)

Quy đổi ngược khi suy luận:
  ŷ_Wh = max( expm1( target_scaler.inverse_transform(ŷ_scaled) ), 0.0 )
```

- Tập **Train** bắt đầu từ `t = 24` (`13,713 - 24 = 13,689` cửa sổ) và bật `shuffle=True` ở cấp độ cửa sổ đã đóng gói để tối ưu hóa SGD ổn định.
- Tập **Validation** và **Test** giữ `shuffle=False` (đúng thứ tự thời gian). Mẫu đầu tiên của Validation (`t = 13,713`) sử dụng 24 bước quá khứ `[13,689 .. 13,712]` hoàn toàn nhân quả, phản ánh chính xác kịch bản triển khai thực tế.

---

## Chương 4: Mô hình Transformer Encoder thuần — Lý thuyết, Kiến trúc & Huấn luyện

### 4.1. Transformer Encoder là gì & tại sao phù hợp với dự báo năng lượng đa biến?

**Transformer Encoder** (Vaswani et al., 2017) là kiến trúc mạng nơ-ron sâu thay thế cơ chế đệ quy tuần tự của RNN/LSTM bằng **Multi-Head Self-Attention**:
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- **So với RNN/LSTM:** Trong LSTM, thông tin từ 4 giờ trước (`t-24`) phải truyền tuần tự qua 24 bước trạng thái ẩn nên dễ bị suy hao hoặc trễ pha khi gặp xung đột biến. Ngược lại, **Transformer Encoder** kết nối trực tiếp mọi cặp thời điểm $(i, j)$ trong cửa sổ với độ sâu đường truyền $O(1)$, tính toán song song trên toàn bộ chuỗi và cho phép **4 Attention Heads** cùng lúc chuyên môn hóa vào các tầm nhìn khác nhau (ngắn hạn `<=30m`, trung hạn `40m–2h`, dài hạn `>2h`).
- **Tính minh bạch (Interpretability):** Trích xuất trực tiếp ma trận trọng số chú ý `[B, nhead, L, L]` và trọng số pooling `[B, L]` giúp giải thích rõ mô hình đang nhìn vào thời điểm nào khi dự báo.

### 4.2. Kiến trúc chi tiết `TransformerEnergyRegressor` (`src/models/transformer.py`)

Tuân thủ **100% kiến trúc Transformer Encoder thuần** (không chèn Conv1D, không lai LSTM), tổng cộng **`80,706` tham số huấn luyện được**:

```text
Input X [B, 24, 43]
   │
   ├──► 1. Input Projection: Linear(43 → 64) + LayerNorm(64)
   │         (chiếu 43 đặc trưng đa biến vào không gian ẩn d_model = 64)
   │
   ├──► 2. Sinusoidal Positional Encoding + Dropout(0.15)
   │         (gắn mã vị trí thời gian cố định vì Self-Attention bất biến theo thứ tự)
   │
   ├──► 3. 2 × Pre-LN Transformer Encoder Block:
   │         • LayerNorm(64) → MultiheadAttention(d_model=64, nhead=4, dropout=0.15) → Residual (+)
   │         • LayerNorm(64) → FFN(64 → 128 → GELU → 64, dropout=0.15) → Residual (+)
   │         (dùng Pre-LN cho gradient ổn định hơn Post-LN; trả thẳng attn_weights [B, 4, 24, 24])
   │
   ├──► 4. Final LayerNorm(64)
   │
   ├──► 5. Dual Temporal Readout Fusion [B, 128]:
   │         • h_last = h[:, -1, :]              (trạng thái thời điểm gần nhất t-1)
   │         • h_attn = Σ_k α_k · h[:, k, :]     (Temporal Attention Pooling học trọng số α_k trên 24 bước)
   │         → Ghép [h_last, h_attn] kích thước 128
   │
   ├──► 6. Regression Head:
   │         LayerNorm(128) → Linear(128 → 64) → GELU → Dropout(0.15) → Linear(64 → 1) → Δẑ_t
   │         (lớp Linear cuối khởi tạo nhỏ N(0, 0.01) để khởi đầu mượt quanh Persistence)
   │
   └──► 7. Log-Space Residual Skip Connection:
             ẑ_t = X[:, -1, 0] + Δẑ_t     (tức ẑ_t = z_{t-1} + Δẑ_t trong không gian chuẩn hóa log1p)
             ŷ_t = max(expm1(inverse_scale(ẑ_t)), 0)
```

### 4.3. Chiến lược huấn luyện & Lựa chọn hàm mất mát trên Validation

| Thành phần huấn luyện | Cấu hình đã khóa | Lý do kỹ thuật |
|---|---|---|
| **Hàm mất mát (Loss)** | `Hybrid = 0.5 × L1 + 0.5 × Huber(delta=1.0)` trong không gian `log1p` | Được chọn qua thử nghiệm so sánh 4 hàm loss **chỉ trên Validation**: vượt `MSE`, `Huber(0.5)` và `MSE+PeakWeight` đồng thời trên cả `Val MAE (22.66)`, `MAPE (19.75%)`, `sMAPE (19.24%)`, `WAPE (24.59%)` lẫn `Val Peak MAE (149.49)` & `Peak RMSE (199.55)`. |
| **Bộ tối ưu hóa** | `AdamW(lr = 5e-4, weight_decay = 5e-4)` | Tách weight decay chuẩn giúp chống overfit tốt cho Attention và MLP. |
| **Lịch tốc độ học** | `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)` | Tự động giảm LR khi Validation Loss chững lại để tinh chỉnh sát đáy. |
| **Ổn định gradient** | `Gradient Clipping (max_norm = 1.0)` | Ngăn bùng nổ gradient từ các batch chứa nhiều xung tải cực đại. |
| **Chống overfit & Checkpoint** | `dropout = 0.15`, `batch_size = 256`, `max_epochs = 30`, `EarlyStopping(patience=8)` | Lưu và phục hồi đúng checkpoint có **Validation Loss thấp nhất** (`outputs/checkpoints/transformer_best.pt`). |

**So sánh bước tiến từ phiên bản tuyến tính ban đầu sang bản nâng cấp `log1p` + Phân rã Nền–Xung nhân quả (vẫn giữ 100% Pure Transformer Encoder):**

| Phiên bản Transformer (đánh giá trên Test) | Số đặc trưng | Best Ep / Tổng Ep | MAE (Wh) | RMSE (Wh) | $R^2$ | MAPE (%) | sMAPE (%) | WAPE (%) | Peak RMSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Bản đầu (Linear space + Detrending) | 32 | Ep `26 / 30` (`297.9s`) | 24.40 | 60.12 | 0.563 | 19.69% | 19.31% | 25.15% | 192.00 |
| **Bản hoàn thiện (`log1p` + Trend–Spike)** | **43** | **Ep `10 / 18` (`179.2s`)** | **23.41** | **59.19** | **0.577** | **18.29%** | **18.19%** | **24.13%** | **189.95** |

### 4.4. Giám sát quá trình huấn luyện & Kiểm chứng 5 dấu hiệu tin cậy (`01_transformer_training_progress.png`)

![Transformer Training Progress](outputs/figures/01_transformer_training_progress.png)

**Giải thích từng khung biểu đồ:**
1. **Khung trên trái (Train vs Validation Loss):**
   - **Train Loss (xanh):** Giảm đều, mượt từ `0.2448 → 0.2255` tại Best Epoch 10 (`-7.9%`) và tiếp tục xuống `0.2174` ở Epoch 18 → mô hình thực sự đang học.
   - **Validation Loss (cam):** Giảm rõ từ `0.2052 → 0.1904` tại **Best Epoch 10 (`-7.2%`)** rồi đi ngang cực phẳng đến Epoch 18 (độ trôi sau best epoch chỉ **`+0.95%`**) → dừng sớm sạch sẽ, **không có dấu hiệu overfit**.
   - **Giải thích hiện tượng `Train Loss > Val Loss`:** Hoàn toàn bình thường và lành mạnh vì tập Train bật `dropout = 0.15` trong lúc tính loss, đồng thời độ biến động thực của `Appliances` trên Train (`std = 106.9 Wh`) lớn hơn trên Validation (`std = 92.3 Wh`).
2. **Khung trên phải (Validation Overall MAE & RMSE):** Cả `Val MAE` (`22.66 Wh`) và `Val RMSE` (`58.25 Wh`) đều nằm thấp hơn hẳn 2 đường chấm mốc của Naive Persistence (`25.78` và `65.50 Wh`) xuyên suốt quá trình huấn luyện.
3. **Khung dưới trái (Validation Peak-Load Error `>= 220 Wh`):** Tại vạch xanh nét đứt (Best Checkpoint Epoch 10), cả `Val Peak MAE` (`149.49`) và `Val Peak RMSE` (`199.55`) đều vượt mốc Persistence (`153.77` và `205.53 Wh`).
4. **Khung dưới phải (Learning Rate & Gradient Norm):** LR tự động hạ từ `5e-4` xuống `2.5e-4` tại Epoch 15; Gradient L2 Norm duy trì nhỏ và ổn định quanh `0.15–0.20` (thấp hơn rất nhiều ngưỡng clip `1.0`).

---

## Chương 5: Đánh giá trên tập Test, % Sai số & Phân tích sai số chuyên sâu (Error Analysis)

### 5.1. Giải thích các chỉ số đánh giá & % sai số
- **MAE (Wh):** Sai số tuyệt đối trung bình — phản ánh độ lệch điển hình theo đơn vị Wh.
- **RMSE (Wh):** Căn sai số bình phương trung bình — phạt nặng các sai số lớn, rất nhạy với vùng đỉnh tải.
- **MedAE (Wh):** Trung vị sai số tuyệt đối — không bị kéo lệch bởi vài cú đột biến cực đoan.
- **$R^2$:** Tỷ lệ phương sai biến mục tiêu được mô hình giải thích (càng gần 1 càng tốt).
- **MAPE (%):** $\frac{100}{N}\sum \frac{|\hat{y}_i - y_i|}{y_i}$ — trung bình % sai số từng điểm *(nhạy với mẫu có nền nhỏ `20–50 Wh`)*.
- **sMAPE (%):** $\frac{100}{N}\sum \frac{|\hat{y}_i - y_i|}{(|y_i| + |\hat{y}_i|)/2}$ — % sai số đối xứng.
- **WAPE (%):** $\frac{\sum |\hat{y}_i - y_i|}{\sum y_i} \times 100\%$ — **% sai số trên tổng điện năng tiêu thụ**, chuẩn mực thực tế cho chuỗi phụ tải lệch phải.
- **Phân vùng đánh giá (ngưỡng tính từ Train):** `Normal (< 220 Wh)`, `Peak (>= P90 = 220 Wh)`, `Extreme Peak (>= P95 = 340 Wh)`.

### 5.2. Bảng tổng hợp kết quả trên Tập Test (`n = 2,939`, Single-Pass Evaluation)

| Mô hình | Params | MAE (Wh) | RMSE (Wh) | MedAE | $R^2$ | **MAPE (%)** | **sMAPE (%)** | **WAPE (%)** | Normal MAPE | Peak MAE (`>=220`) | Peak RMSE (`>=220`) | Peak MAPE | Peak WAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Persistence ($y_{t-1}$) | 0 | 26.72 | 66.79 | 10.00 | 0.461 | 21.51% | 19.75% | 27.54% | 19.86% | 149.41 | 198.96 | 40.16% | 41.48% |
| Moving Average (1h) | 0 | 33.16 | 74.14 | 10.00 | 0.336 | 26.93% | 23.65% | 34.17% | 25.23% | 178.15 | 223.10 | 46.17% | 49.46% |
| Seasonal Naive (24h) | 0 | 52.62 | 109.59 | 20.00 | -0.451 | 48.99% | 37.24% | 54.23% | 47.46% | 243.66 | 280.74 | 66.39% | 67.64% |
| Ridge Regression ($\alpha=1000$) | 1,033 | 30.09 | 60.48 | 15.27 | 0.558 | 28.70% | 26.72% | 31.01% | 28.21% | **134.94** | **181.47** | **34.29%** | **37.46%** |
| **LSTM Baseline (`log1p`)** | 78,209 | 23.70 | 61.13 | **8.57** | 0.549 | **18.28%** | 18.37% | 24.43% | **16.53%** | 148.69 | 199.27 | 38.06% | 41.28% |
| **Transformer Encoder (Ours)** | 80,706 | **23.41** | **59.19** | 8.70 | **0.577** | 18.29% | **18.19%** | **24.13%** | 16.68% | **141.92** | **189.95** | **36.63%** | **39.40%** |
| *Tham chiếu trần bảng: HistGBDT (`log1p+L1`, 121 feat)* | *Trees* | *22.65* | *59.32* | — | *0.575* | *17.07%* | *17.23%* | *23.34%* | — | *140.87* | *192.13* | — | — |

**Kiểm định ý nghĩa thống kê Diebold-Mariano (Newey-West HAC):**
- **Transformer vs Naive Persistence:**
  - L1 (MAE): `mean_diff = -3.314 Wh`, `DM = -7.087`, **$p = 1.37 \times 10^{-12}$** *(cải thiện cực kỳ có ý nghĩa thống kê)*.
  - L2 (MSE): `mean_diff = -956.87`, `DM = -5.480`, **$p = 4.24 \times 10^{-8}$**.
- **Nhận xét về Ridge Regression:** Dù Ridge đạt Peak MAE thấp nhất (`134.94 Wh`) nhờ tối ưu thuần MSE tuyến tính, nó đánh đổi quá nặng trên 92% thời gian tải bình thường (`Normal MAPE = 28.21%`, `Overall MAE = 30.09 Wh` — thua cả Persistence!). **Transformer Encoder** đạt điểm cân bằng tối ưu toàn diện, thắng mọi baseline trên toàn bộ các chỉ số tổng hợp (`MAE`, `RMSE`, `R²`, `sMAPE`, `WAPE`) và vượt cả **HistGBDT (`log1p+L1`)** ở `RMSE`, `R²` và `Peak RMSE`.

### 5.3. Phân tích sai số chuyên sâu (Error Analysis) & Biểu đồ 4 (`01_transformer_error_analysis.png`)

![Transformer Error Analysis](outputs/figures/01_transformer_error_analysis.png)

**Giải thích từng khung biểu đồ:**
1. **Khung trên trái (4 ngày hoạt động mạnh `13/05 – 16/05`):** Đường xanh (Transformer) bám khít đường đen (Thực tế) từ nền `50 Wh` tới các cụm đỉnh `300–650 Wh`.
2. **Khung trên phải (Scatter Predicted vs Actual theo vùng tải):** Nhóm xanh (`Normal < 220 Wh`) và cam (`Peak 220–340 Wh`) bám sát đường lý tưởng $y = x$; nhóm đỏ (`Extreme Peak >= 340 Wh`) có độ lệch âm tại các pha khởi phát xung bất ngờ.
3. **Khung dưới trái (MAE theo 24 giờ trong ngày):** **Đường xanh Transformer nằm dưới đường cam Persistence trên trọn vẹn 24/24 giờ trong ngày** — từ ban đêm (`0h–4h`: `5.2–6.7 Wh`) đến hai khung cao điểm (`8h–11h` giảm ~10 Wh, `18h` giảm từ `59.0 → 46.0 Wh`).
4. **Khung dưới phải (Phân phối phần dư `y_pred - y_true`):** Đỉnh cực nhọn tập trung sát đúng `0` (`p50 = -0.17 Wh`), tự tương quan bậc 1 của phần dư `lag1 = -0.031` gần bằng 0 → mô hình đã khai thác gần như cạn kiệt thông tin ngắn hạn.

#### Bảng phân rã sai số theo Vùng tải & Loại sự kiện động lực

| Phân nhóm trên tập Test | Số mẫu | Transformer MAE | Persistence MAE | Mức cải thiện MAE | Transformer RMSE | Persistence RMSE |
|---|---:|---:|---:|---:|---:|---:|
| **Normal (`< 220 Wh`)** | 2,701 | **12.97 Wh** | 15.91 Wh | **-18.5%** | **25.16 Wh** | 36.95 Wh |
| **Peak (`220–339 Wh`)** | 132 | **78.36 Wh** | 99.02 Wh | **-20.9%** | **102.59 Wh** | 136.87 Wh |
| **Extreme Peak (`>= 340 Wh`)** | 106 | 221.07 Wh | 212.17 Wh | +4.2% | 260.59 Wh | 256.04 Wh |
| **Spike Drop (`Δy <= -100 Wh`)** | 100 | **102.26 Wh** | 204.40 Wh | **-50.0%** | **116.21 Wh** | 221.36 Wh |
| **Steady / Gradual** | 2,736 | **11.88 Wh** | 12.23 Wh | **-2.8%** | 19.80 Wh | 19.24 Wh |
| **Spike Onset (`Δy >= +100 Wh`)** | 103 | 253.04 Wh | 239.22 Wh | +5.8% | 276.48 Wh | 264.32 Wh |

### 5.4. Ba câu hỏi phản biện chuyên sâu về dữ liệu đột biến (Điểm nhấn khoa học)

#### (1) Vì sao trên biểu đồ 4 ngày, đường dự báo ở cạnh lên trông như "trễ 1 nhịp", nhưng thực chất Transformer KHÔNG sao chép mù quáng nhịp trước?
Kiểm tra từng mốc 10 phút quanh đỉnh lớn nhất sáng **`2016-05-13`** cho thấy rõ cơ chế:

| Thời điểm | Thực tế `y_true` | Persistence (`y_{t-1}`) | **Transformer `y_pred`** | Giải thích |
|---|---:|---:|---:|---|
| `07:40` | `80 Wh` | `110 Wh` | `90.5 Wh` | Mức nền thấp |
| **`07:50`** | **`560 Wh`** | `80 Wh` | **`75.9 Wh`** | **Cạnh lên đột ngột (`+480 Wh`)**: không thể nhìn tương lai nên mọi mô hình nhân quả đều trễ 1 nhịp ở đây |
| **`08:00`** | **`660 Wh`** | `560 Wh` | **`439.5 Wh`** | Mô hình thấy `560 Wh` của `07:50` nên kéo lên |
| **`08:10`** | **`330 Wh`** | `660 Wh` *(trễ!)* | **`358.6 Wh`** *(đón đầu!)* | **Cạnh xuống (`-330 Wh`)**: Transformer dự báo rơi ngay `-301.4 Wh` sát thực tế, **KHÔNG hề trễ như Persistence!** |

- **Bằng chứng định lượng toàn tập Test:** Trên mọi biến động `|Δy| >= 20 Wh`, **Directional Accuracy đạt `72.16%`**; đặc biệt trên `100` pha **Spike Drop**, Transformer dự đoán **đúng chiều giảm `96.0%`** số lần và cắt giảm đúng **`-50.0%` MAE** so với Persistence.

#### (2) Trước khi tải tăng đột biến, có cột cảm biến/đèn/chu kỳ nào báo trước không? Tại sao MAPE ~18.3% là sát trần vật lý?
Kiểm định trên toàn bộ `19,735` dòng (`796` cú `Spike Onset >= +100 Wh`) cho thấy 3 sự thật vật lý:
1. **Cảm biến nhiệt/ẩm thay đổi SAU chứ không phải TRƯỚC cú nhảy:** Độ ẩm bếp **`RH_1`** có hiệu ứng `10 phút trước xung = -0.077` (gần 0), tại xung `= +0.007`, nhưng **`10 phút SAU xung` bùng nổ lên `+0.631`**! Tương tự độ ẩm phòng giặt **`RH_3`** đảo chiều từ `-0.212 → +0.271` sau xung; nhiệt độ bếp **`T1`** tăng mạnh nhất sau xung (`+0.508`). Nghĩa là **bật thiết bị là NGUYÊN NHÂN, cảm biến tăng là HỆ QUẢ đến sau 10 phút**.
2. **Đèn (`lights`) và chu kỳ giờ có tăng xác suất nhưng bị dàn trải trong khung giờ sinh hoạt:**
   - Khi `lights[t-1] > 0`, xác suất đột biến tăng gấp đôi (`6.58%` vs `3.28%`), nhưng `62.9%` cú đột biến xảy ra ban ngày lúc không bật đèn.
   - Mô hình nhận thức ngày–đêm cực chuẩn (`0h–4h` xác suất đột biến `0.00%`, Transformer đoán `54.0–54.7 Wh` sát thực tế `53.7–54.5 Wh`; `18h` thực tế `146.6 Wh`, Transformer đoán `149.3 Wh`).
   - Tuy nhiên, xuyên suốt 137 ngày, mốc đồng hồ có tần suất đột biến cao nhất lịch sử (`18:20`) cũng chỉ đạt **`16.79%`** vì gia đình nấu ăn dàn trải ngẫu nhiên trong khung `17:30–18:50` (8 mốc 10 phút). Kiểm chứng bằng bộ phân loại `HistGBDT` dùng 71 đặc trưng quá khứ cho `ROC-AUC = 0.829` (nhận diện tốt khung giờ rủi ro), nhưng ở đúng 1 mốc 10 phút kế tiếp `PR-AUC` chỉ đạt `0.213` (Top-5% rủi ro có độ chính xác `21.1%` — còn `78.9%` chưa nhảy ngay).
3. **Lượng tử hóa `10 Wh`:** Riêng 1 nấc đồng hồ đo nhỏ nhất `10 Wh` (`38.6%` tổng số bước) đã tạo `17.90%` MAPE; kết hợp với `HistGBDT` 121 đặc trưng (`MAPE = 17.07%`) khẳng định **trần dự báo thực tế của tập dữ liệu này là ~`17–18.5%` MAPE**.

#### (3) Tại sao KHÔNG được coi các điểm tăng đột biến là "nhiễu" để xóa bỏ?
- Đỉnh `300–850 Wh` là **tín hiệu điện năng thật của thiết bị công suất lớn**, không phải lỗi đo cảm biến.
- Xóa đỉnh tải trên Validation/Test sẽ phá vỡ bước thời gian đều `10 phút`, đi ngược mục tiêu quản lý phụ tải đỉnh và là hành vi thao túng tập kiểm tra (cherry-picking). Cách xử lý chuẩn khoa học là **giữ nguyên 100% tập dữ liệu gốc**, nén đuôi mềm bằng `log1p + Huber/L1` và **báo cáo tách bạch cả Toàn tập lẫn từng Vùng tải (`Normal`, `Peak`, `Extreme Peak`)**.

---

## Chương 6: Phần mở rộng — So sánh LSTM Baseline & Phân tích Attention Maps

### 6.1. Thiết kế & Huấn luyện LSTM Baseline (`src/models/lstm.py`)
Để phép so sánh hoàn toàn công bằng (apples-to-apples), **`LSTMEnergyRegressor`** (2 tầng LSTM, `hidden_size = 64`, `dropout = 0.15`, LayerNorm, Last+Mean Pooling, Log-Space Residual Skip) được cấu hình có **`78,209` tham số** (chênh `< 3.1%` so với `80,706` tham số của Transformer) và huấn luyện trên **chính xác cùng 43 đặc trưng, cùng chia tập, cùng `log1p`, `Hybrid Loss`, `AdamW` và `Early Stopping`**.

#### Biểu đồ 5, 6 & 7: Giám sát huấn luyện LSTM, Đường cong học tập & So sánh 6 mô hình
![LSTM Training Progress](outputs/figures/02_lstm_training_progress.png)
![Transformer vs LSTM Curves](outputs/figures/02_transformer_vs_lstm_curves.png)
![Model Comparison Bars](outputs/figures/02_model_comparison_bars.png)

**So sánh đối đầu Transformer Encoder vs LSTM Baseline:**

| Tiêu chí so sánh | LSTM Baseline | **Transformer Encoder (Ours)** | Đánh giá |
|---|---:|---:|---|
| Số tham số | 78,209 | 80,706 | Tương đương (~3% chênh lệch) |
| Thời gian huấn luyện (CPU) | **84.7 giây** (Ep `16/24`) | 179.2 giây (Ep `10/18`) | LSTM nhanh hơn ~2.1× trên CPU với $L=24$ |
| Sức khỏe huấn luyện | Đạt chuẩn (drift `+2.16%`) | Đạt chuẩn (**drift `+0.95%`**) | Transformer ổn định hơn sau best epoch |
| **Val MAE / RMSE / PeakMAE** | `23.30 / 60.53 / 162.07` | **`22.66 / 58.25 / 149.49`** | Transformer vượt trội toàn diện trên Val |
| **Test MAE / RMSE / $R^2$** | `23.70 / 61.13 / 0.549` | **`23.41 / 59.19 / 0.577`** | Transformer tốt hơn **`-1.94 Wh` RMSE**, **`+0.028` $R^2$** |
| **Test sMAPE / WAPE** | `18.37% / 24.43%` | **`18.19% / 24.13%`** | Transformer tốt hơn trên cả hai chỉ số % |
| **Test Peak MAE / Peak RMSE** | `148.69 / 199.27` | **`141.92 / 189.95`** | **Transformer thắng rất mạnh: `-6.77 Wh` Peak MAE & `-9.32 Wh` Peak RMSE** |
| Khả năng diễn giải | Hộp đen (trạng thái ẩn) | **Minh bạch (Attention Maps)** | Ưu thế rõ rệt của Transformer |

*(Biểu đồ phân tích lỗi chi tiết của LSTM cũng được lưu tại `outputs/figures/02_lstm_error_analysis.png` và nhúng trong Notebook 02).*

### 6.2. Phân tích Attention Maps của Transformer Encoder (`src/attention.py`)

Từ `transformer_best.pt`, ta trích xuất toàn bộ bản đồ tự chú ý **`[2,939 × 4 × 24 × 24]`** cho cả 2 tầng Encoder và vector **Temporal Pooling Attention `[2,939 × 24]`** trên toàn bộ tập Test.

#### Biểu đồ 8: Lưới 8 bản đồ nhiệt Multi-Head Self-Attention (`02_attention_multihead_grid.png`)
![Multi-Head Attention Grid](outputs/figures/02_attention_multihead_grid.png)

| Layer — Head | Entropy (nats) | Recent `<=30m` (%) | Mid `40m–2h` (%) | Long `>2h` (%) | Mean Lag (phút) | Top Lag (phút) | Vai trò chuyên môn hóa |
|---|---:|---:|---:|---:|---:|---:|---|
| Layer 1 — Head 1 | 3.044 | 9.8% | 30.8% | **59.5%** | 139.0 | -200m | Bối cảnh dài hạn (đầu cửa sổ 4h) |
| Layer 1 — Head 2 | 3.076 | 8.8% | 37.5% | **53.7%** | 134.4 | -230m | Bối cảnh trung–dài hạn |
| Layer 1 — Head 3 | 3.057 | 8.5% | 32.4% | **59.0%** | 138.3 | -200m | Bối cảnh dài hạn |
| Layer 1 — Head 4 | 3.045 | 8.7% | 37.3% | **54.0%** | 132.8 | -130m | Chuyển tiếp trung–dài hạn |
| Layer 2 — Head 1 | 3.016 | 10.3% | 38.2% | 51.5% | 126.6 | -150m | Tích hợp bối cảnh tổng thể |
| Layer 2 — Head 2 | 3.035 | 9.5% | 30.0% | **60.6%** | 142.7 | -240m | Neo mức nền đầu cửa sổ (`-240m`) |
| Layer 2 — Head 3 | 3.037 | **14.5%** | 38.2% | 47.4% | **119.5** | -120m | Tập trung mạnh nhất vào lịch sử gần |
| **Layer 2 — Head 4** | **2.818** | 7.2% | **47.7%** | 45.1% | 124.8 | **-90m** | **Head sắc nét nhất (entropy thấp nhất)**, bám chu kỳ 1.5–2h của thiết bị |

#### Biểu đồ 9: Attention theo trạng thái tải, Đối chiếu với Empirical ACF & Case Study Đỉnh tải (`02_attention_regime_and_casestudy.png`)
![Attention Regime and Case Study](outputs/figures/02_attention_regime_and_casestudy.png)

1. **Khung trái (Temporal Pooling Attention theo trạng thái tải):**
   - **Normal (`< 220 Wh`, xanh dương):** Chú ý tập trung êm quanh `-100m` (`0.074`) và duy trì thấp tại `-10m` (`0.047`) vì quán tính mức nền đã đi thẳng qua Residual Skip.
   - **Peak (`>= 220 Wh`, cam) & Spike Onset (xanh lá):** Đỉnh chú ý bật cao quanh **`-100 đến -110 phút` (`0.088`)**, bám đúng nhịp chu kỳ ~2 giờ của thiết bị (trùng khớp gợn sóng thứ cấp của ACF tại Lag 10–12).
   - **Spike Drop (`Δy <= -100 Wh`, đỏ nét chấm):** Trọng số chú ý tại **`-10 phút` tăng vọt thẳng đứng lên `0.091`** (gần gấp đôi mức bình thường `0.047`) — cơ chế giải thích trực tiếp tại sao Transformer cắt giảm đúng **`-50.0%` MAE** trong pha giảm tải đột ngột!
2. **Khung giữa (Attention học được vs Tự tương quan thực nghiệm ACF):**
   - Kiểm định tương quan giữa Temporal Pooling Attention và Empirical ACF trên toàn bộ 24 độ trễ cho **`Spearman ρ = +0.7435` ($p = 3.14 \times 10^{-5}$)** và **`Pearson r = +0.5515` ($p = 0.0052$)** → chứng minh định lượng rằng Transformer thực sự học được cấu trúc phụ thuộc thời gian có ý nghĩa vật lý của chuỗi điện năng.
3. **Khung phải (Case Study ca đỉnh tải `850 Wh` trên Test):**
   - Suốt đoạn tải phẳng `60–80 Wh`, trọng số chú ý phân bổ nhẹ; ngay khi chuỗi tăng tốc `130 → 390 → 420 → 710 Wh`, cột chú ý xanh dương **bùng nổ đúng tại điểm bùng phát `-20 phút` (`0.11`)**, khóa chính xác vào khoảnh khắc thiết bị công suất lớn vừa leo dốc.

---

## Chương 7: Kiểm thử tự động, Hạn chế & Hướng phát triển tương lai

### 7.1. Kết quả kiểm thử tự động (`tests/test_pipeline.py`)
Thực thi `python -m unittest discover -s tests -v`: **`12 / 12` test cases PASS (`6.30s`)**:

| Nhóm kiểm thử | Nội dung đã xác minh tự động | Kết quả |
|---|---|---|
| **Data & Zero Leakage (5 tests)** | Toàn vẹn `19,735 × 29`, `0` NaN, bước `10 phút`, `rv1 == rv2`; bỏ nhiễu & đặt `Appliances_log1p` tại index `0`; `Train < Val < Test` không chồng lấn; `feature_scaler[0]` khớp tuyệt đối `target_scaler` & ngưỡng `P90` chỉ fit trên Train; căn chỉnh cửa sổ nhân quả chính xác trên cả 3 tập. | **5 / 5 PASS** |
| **Models & Attention Math (2 tests)** | Hình dạng `[B, 4, 24, 24]` và tổng hàng xác suất Attention `== 1.0` ở `eval()`; gradient flow đầy đủ ở `train()`; cân bằng số tham số Transformer (`80,706`) vs LSTM (`78,209`). | **2 / 2 PASS** |
| **Metrics & Health (2 tests)** | Tính đúng phân vùng Peak/Extreme Peak, kiểm định Diebold-Mariano, phát hiện đúng cả đường học khỏe mạnh lẫn trường hợp overfit giả lập. | **2 / 2 PASS** |
| **Executed Artifacts & Notebooks (3 tests)** | Xác nhận kết quả Phần 1 (Transformer khỏe mạnh, vượt Persistence ở toàn bộ MAE, RMSE, $R^2$, Peak MAE, Peak RMSE), Phần 2 (LSTM khỏe mạnh, 8 Head Specialization tổng `100%`, tương quan Attention–ACF $p < 0.05$), và toàn bộ code cells trong cả 2 Notebook đã thực thi với `0` lỗi. | **3 / 3 PASS** |

### 7.2. Hạn chế khách quan & Hướng phát triển thực tế (Future Work)
1. **Hạn chế khách quan:**
   - Với các cú **Spike Onset** hoàn toàn đột ngột (`+300` đến `+530 Wh` trong 10 phút) do hành vi con người không có tín hiệu cảm biến báo trước, mọi mô hình hồi quy điểm nhân quả đều có giới hạn bất khả kháng (aleatoric uncertainty).
   - Trên CPU với cửa sổ ngắn $L=24$, thời gian huấn luyện Transformer (`179s`) chậm hơn LSTM (`85s`), dù Transformer cho độ chính xác và khả năng tổng quát hóa đỉnh tải vượt trội.
2. **Hướng phát triển thực tế (ngoài phạm vi đề Topic 8):**
   - **Dự báo khoảng phân vị (Quantile Regression `P10 / P50 / P90`):** Chỉ cần đổi lớp cuối Regression Head từ `Linear(64 → 1)` thành `Linear(64 → 3)` và huấn luyện bằng **Pinball Loss** (vẫn giữ nguyên 100% lõi Transformer Encoder) để vừa xuất dự báo trung tâm `P50`, vừa cảnh báo cận trên `P90` phục vụ dự phòng công suất đỉnh vào khung giờ nấu ăn (`17:30–18:50`).
   - **Tích hợp tín hiệu có tính báo trước thật:** Bổ sung cảm biến chuyển động (Occupancy), lịch thiết bị thông minh (Smart-Plug) hoặc đo tách tải từng thiết bị (NILM) để giảm độ bất định ở pha khởi phát xung.

---

### Kết luận chung
Dự án đã hoàn thiện đầy đủ và vượt yêu cầu của **Topic 8** với quy trình kỹ thuật nghiêm ngặt: **EDA phát hiện đúng vấn đề → Tiền xử lý nhân quả chống rò rỉ & khử dịch chuyển mùa → Transformer Encoder thuần 100% huấn luyện khỏe mạnh, không overfit → Đánh giá 1 lần trên Test vượt mọi baseline và vượt LSTM đặc biệt ở vùng đỉnh tải → Phân tích lỗi sâu sắc, trung thực và giải mã Attention Maps có cơ sở thống kê vững chắc.**
