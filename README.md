# Topic 8: Multivariate Time-Series Regression — UCI Appliances Energy Prediction

Dự án hoàn thiện trọn vẹn **Topic 8** cho bài toán dự báo mức tiêu thụ điện năng đa biến (`Appliances`, đơn vị Wh) từ dữ liệu cảm biến quá khứ trên bộ dữ liệu **UCI Appliances Energy Prediction** (`data/energydata_complete.csv`).

- **Báo cáo chi tiết toàn bài:** [REPORT.md](REPORT.md)
- **Phần 1 (Cốt lõi — 100% Pure Transformer Encoder):** [01_transformer_energy_prediction.ipynb](notebook/01_transformer_energy_prediction.ipynb) — EDA toàn diện, tiền xử lý nhân quả chống rò rỉ (`Causal 24h Detrending` + `Causal Trend–Spike Decomposition` + không gian mục tiêu `log1p`), mô hình **Transformer Encoder thuần**, giám sát huấn luyện, đánh giá đúng 1 lần trên Test và phân tích sai số chuyên sâu.
- **Phần 2 (Mở rộng):** [02_extension_lstm_comparison_and_attention_analysis.ipynb](notebook/02_extension_lstm_comparison_and_attention_analysis.ipynb) — Huấn luyện & so sánh công bằng **LSTM Baseline** (`78,209` tham số vs Transformer `80,706` tham số trên cùng dữ liệu/giao thức), kiểm định Diebold-Mariano, và phân tích **Attention Maps** (Multi-Head Heatmaps, Head Specialization, Regime-Conditioned Attention, đối chiếu Empirical ACF, Case Study đỉnh tải).

---

## Tóm tắt kết quả trên Tập Test (`n = 2,939`, Single-Pass Evaluation)

Ngưỡng vùng đỉnh tải xác định hoàn toàn từ tập Train: **Peak (`>= P90`) = `220 Wh`**, **Extreme Peak (`>= P95`) = `340 Wh`**.

| Mô hình | Params | MAE (Wh) | RMSE (Wh) | $R^2$ | MAPE (%) | sMAPE (%) | WAPE (%) | Peak MAE (`>=220`) | Peak RMSE (`>=220`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Persistence ($y_{t-1}$) | 0 | 26.72 | 66.79 | 0.461 | 21.51% | 19.75% | 27.54% | 149.41 | 198.96 |
| Moving Average (1h) | 0 | 33.16 | 74.14 | 0.336 | 26.93% | 23.65% | 34.17% | 178.15 | 223.10 |
| Seasonal Naive (24h) | 0 | 52.62 | 109.59 | -0.451 | 48.99% | 37.24% | 54.23% | 243.66 | 280.74 |
| Ridge Regression ($\alpha=1000$) | 1,033 | 30.09 | 60.48 | 0.558 | 28.70% | 26.72% | 31.01% | **134.94** | **181.47** |
| **LSTM Baseline** | 78,209 | 23.70 | 61.13 | 0.549 | **18.28%** | 18.37% | 24.43% | 148.69 | 199.27 |
| **Transformer Encoder (Ours)** | 80,706 | **23.41** | **59.19** | **0.577** | 18.29% | **18.19%** | **24.13%** | **141.92** | **189.95** |

- **Transformer vs Persistence:** Giảm **-12.4% MAE** ($p = 1.37 \times 10^{-12}$), **-11.4% RMSE** ($p = 4.24 \times 10^{-8}$), **-50.0% MAE trong pha Spike Drop**, thắng trên trọn **24/24 giờ trong ngày**.
- **Transformer vs LSTM:** Transformer vượt trội hơn trên cả Validation lẫn Test, đặc biệt ở vùng đỉnh tải (**-6.77 Wh Peak MAE**, **-9.32 Wh Peak RMSE**).
- **Attention Maps:** Tương quan với tự tương quan thực nghiệm (Empirical ACF) đạt **Spearman $\rho = 0.7435$ ($p = 3.14 \times 10^{-5}$)** và **Pearson $r = 0.5515$ ($p = 0.0052$)**.

---

## Chạy kiểm thử tự động (`12 / 12 PASS`)

```powershell
C:\Users\vinh\anaconda3\envs\ml-python311\python.exe -m unittest discover -s tests -v
```
