# Topic 8: Multivariate Time-Series Regression — UCI Appliances Energy Prediction

Dự án thực hiện **Topic 8** cho bài toán dự báo mức tiêu thụ điện năng thiết bị gia dụng (`Appliances`, đơn vị Wh) từ chuỗi dữ liệu đa biến quá khứ trên bộ dữ liệu **UCI Appliances Energy Prediction** (`data/energydata_complete.csv`).

- **Báo cáo chi tiết:** [REPORT.md](REPORT.md)
- **Phần 1 — Mô hình chính (`Transformer Encoder for Regression`):** [01_transformer_energy_prediction.ipynb](notebook/01_transformer_energy_prediction.ipynb) — Nạp dữ liệu & EDA, tiền xử lý nhân quả chống rò rỉ (`Causal 24h Rolling Detrending`, phân rã Nền–Xung, `log1p`, Sliding Window `L = 24`), huấn luyện & giám sát **Transformer Encoder thuần**, đánh giá Single-Pass trên Test và phân tích sai số chuyên sâu.
- **Phần 2 — Mở rộng (`LSTM Baseline` & `Attention Maps`):** [02_extension_lstm_comparison_and_attention_analysis.ipynb](notebook/02_extension_lstm_comparison_and_attention_analysis.ipynb) — Huấn luyện **LSTM Baseline** cân bằng số tham số (`78,209` vs `80,706` tham số) trên cùng dữ liệu & giao thức huấn luyện, so sánh đối đầu trực tiếp **Transformer Encoder vs LSTM Baseline**, và phân tích **Attention Maps** (Multi-Head Heatmaps, Head Specialization, Regime-Conditioned Attention, đối chiếu Empirical ACF, Case Study đỉnh tải).

---

## Cấu trúc thư mục

```text
├── data/
│   └── energydata_complete.csv
├── notebook/
│   ├── 01_transformer_energy_prediction.ipynb
│   └── 02_extension_lstm_comparison_and_attention_analysis.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── metrics.py
│   ├── plotting.py
│   ├── trainer.py
│   ├── attention.py
│   └── models/
│       ├── transformer.py
│       └── lstm.py
├── outputs/
│   ├── checkpoints/          # transformer_best.pt, lstm_best.pt
│   ├── figures/              # Toàn bộ biểu đồ đơn lẻ độ phân giải cao
│   └── results/              # Lịch sử huấn luyện, dự báo Test & bảng tổng hợp (CSV/JSON)
├── de bai.jpg
├── REPORT.md
└── README.md
```

---

## Kết quả trên Tập Test (`n = 2,939`, Single-Pass Evaluation)

Ngưỡng vùng đỉnh tải xác định hoàn toàn từ tập Train: **Peak (`>= P90`) = `220 Wh`**, **Extreme Peak (`>= P95`) = `340 Wh`**.

| Mô hình | Params | MAE (Wh) | RMSE (Wh) | MedAE (Wh) | $R^2$ | MAPE (%) | sMAPE (%) | WAPE (%) | Peak MAE (`>=220`) | Peak RMSE (`>=220`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM Baseline** | 78,209 | 23.70 | 61.13 | **8.57** | 0.549 | **18.28%** | 18.37% | 24.43% | 148.69 | 199.27 |
| **Transformer Encoder** | 80,706 | **23.41** | **59.19** | 8.70 | **0.577** | 18.29% | **18.19%** | **24.13%** | **141.92** | **189.95** |

- **Transformer Encoder vs LSTM Baseline:** Transformer vượt trội hơn LSTM trên cả Validation lẫn Test (`-1.94 Wh` RMSE, `+0.028` $R^2$), đặc biệt thắng rất mạnh ở vùng đỉnh tải (**`-6.77 Wh` Peak MAE**, **`-9.32 Wh` Peak RMSE**).
- **Diễn giải Attention Maps:** Trọng số **Temporal Pooling Attention** tương quan chặt với tự tương quan thực nghiệm (Empirical ACF) của `Appliances` (**Spearman $\rho = +0.7435$, $p = 3.14 \times 10^{-5}$**; **Pearson $r = +0.5515$, $p = 0.0052$**).
