"""Visualization helpers for EDA, training monitoring, error analysis, and model comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def _finalize_fig(fig: plt.Figure, save_path: Optional[Path] = None) -> plt.Figure:
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_eda_target_overview(
    df: pd.DataFrame,
    peak_threshold: float,
    extreme_threshold: float,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 4-panel EDA overview (kept for backward compatibility)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    y = df["Appliances"]

    ax = axes[0, 0]
    sns.histplot(y, bins=60, kde=True, ax=ax, color="#2b6cb0")
    ax.axvline(y.median(), color="green", linestyle="--", label=f"Median ({y.median():.0f} Wh)")
    ax.axvline(peak_threshold, color="orange", linestyle="--", label=f"Peak P90 ({peak_threshold:.0f} Wh)")
    ax.axvline(extreme_threshold, color="red", linestyle=":", label=f"Extreme P95 ({extreme_threshold:.0f} Wh)")
    ax.set_title("Appliances Energy Distribution (Right-Skewed + Heavy Tail)")
    ax.set_xlabel("Appliances (Wh)")
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    tmp = df[["date", "Appliances"]].copy()
    tmp["hour"] = tmp["date"].dt.hour
    hourly = tmp.groupby("hour")["Appliances"].agg(
        mean="mean",
        median="median",
        p90=lambda s: np.quantile(s, 0.90),
    )
    ax.plot(hourly.index, hourly["mean"], marker="o", label="Mean", linewidth=2)
    ax.plot(hourly.index, hourly["median"], marker="s", label="Median", linewidth=1.8)
    ax.fill_between(hourly.index, hourly["median"], hourly["p90"], alpha=0.2, label="Median–P90 band")
    ax.set_title("Diurnal Load Profile by Hour of Day")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Appliances (Wh)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    lags = list(range(1, 145))
    acfs = [y.autocorr(lag=k) for k in lags]
    ax.plot(lags, acfs, color="#2f855a", linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(24, color="purple", linestyle="--", label="Lookback L=24 (4h)")
    ax.axvline(144, color="crimson", linestyle=":", label="24h Cycle (Lag 144)")
    ax.set_title("Autocorrelation Function (ACF) of Appliances (10-min Steps)")
    ax.set_xlabel("Lag (steps of 10 min)")
    ax.set_ylabel("Autocorrelation")
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    sample = df.iloc[144 * 5 : 144 * 12]
    ax.plot(sample["date"], sample["Appliances"], linewidth=1.0, color="#2b6cb0")
    ax.axhline(peak_threshold, color="orange", linestyle="--", label=f"Peak Threshold ({peak_threshold:.0f} Wh)")
    ax.set_title("7-Day Sample Trajectory (Bursty Appliance Spikes)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Appliances (Wh)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=9)

    return _finalize_fig(fig, save_path)


def plot_eda_correlations_and_splits(
    df: pd.DataFrame,
    train_end: int,
    val_end: int,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot correlations and splits side-by-side (kept for backward compatibility)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    num_cols = [c for c in df.columns if c != "date"]
    corrs = df[num_cols].corr(numeric_only=True)["Appliances"].drop("Appliances")
    corrs_sorted = corrs.reindex(corrs.abs().sort_values(ascending=True).index)
    colors = [
        "#e53e3e" if c in ("rv1", "rv2") else ("#3182ce" if v >= 0 else "#dd6b20")
        for c, v in corrs_sorted.items()
    ]
    ax.barh(corrs_sorted.index, corrs_sorted.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Pearson Correlation with Appliances (Red = rv1/rv2 Noise)")
    ax.set_xlabel("Correlation")

    ax = axes[1]
    roll = df["Appliances"].rolling(144, min_periods=1).mean()
    ax.plot(df["date"].iloc[:train_end], roll.iloc[:train_end], label="Train (70%)", color="#2b6cb0")
    ax.plot(df["date"].iloc[train_end:val_end], roll.iloc[train_end:val_end], label="Validation (15%)", color="#d69e2e")
    ax.plot(df["date"].iloc[val_end:], roll.iloc[val_end:], label="Test (15% - Held Out)", color="#e53e3e")
    ax.axvline(df["date"].iloc[train_end], color="black", linestyle="--", alpha=0.7)
    ax.axvline(df["date"].iloc[val_end], color="black", linestyle="--", alpha=0.7)
    ax.set_title("Chronological Split (24h Rolling Mean — Zero Leakage)")
    ax.set_xlabel("Date")
    ax.set_ylabel("24h Rolling Mean Appliances (Wh)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()

    return _finalize_fig(fig, save_path)


def plot_training_progress(
    history_df: pd.DataFrame,
    best_epoch: int,
    model_name: str,
    val_persistence_metrics: Optional[Dict[str, float]] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 4-panel training dashboard (kept for backward compatibility)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ep = history_df["epoch"]

    ax = axes[0, 0]
    ax.plot(ep, history_df["train_loss"], label="Train Loss", marker="o", markersize=3.5, linewidth=2)
    ax.plot(ep, history_df["val_loss"], label="Validation Loss", marker="s", markersize=3.5, linewidth=2)
    ax.axvline(best_epoch, color="green", linestyle="--", label=f"Best Checkpoint (Ep {best_epoch})")
    ax.set_title(f"{model_name}: Train vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (Standardized Space)")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(ep, history_df["val_mae"], label="Val MAE (Wh)", color="#2b6cb0", marker="o", markersize=3.5)
    ax.plot(ep, history_df["val_rmse"], label="Val RMSE (Wh)", color="#dd6b20", marker="s", markersize=3.5)
    if val_persistence_metrics is not None:
        ax.axhline(val_persistence_metrics["mae"], color="#2b6cb0", linestyle=":", alpha=0.8, label="Persistence MAE")
        ax.axhline(val_persistence_metrics["rmse"], color="#dd6b20", linestyle=":", alpha=0.8, label="Persistence RMSE")
    ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.7)
    ax.set_title(f"{model_name}: Validation Overall MAE & RMSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error (Wh)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(ep, history_df["val_peak_mae"], label="Val Peak MAE (Wh)", color="#9b2c2c", marker="o", markersize=3.5)
    ax.plot(ep, history_df["val_peak_rmse"], label="Val Peak RMSE (Wh)", color="#805ad5", marker="s", markersize=3.5)
    if val_persistence_metrics is not None:
        ax.axhline(val_persistence_metrics["peak_mae"], color="#9b2c2c", linestyle=":", alpha=0.8, label="Persistence Peak MAE")
        ax.axhline(val_persistence_metrics["peak_rmse"], color="#805ad5", linestyle=":", alpha=0.8, label="Persistence Peak RMSE")
    ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.7)
    ax.set_title(f"{model_name}: Validation Peak-Load (>=P90) Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error (Wh)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(ep, history_df["lr"], color="#2f855a", marker="o", markersize=3.5, label="Learning Rate")
    l2 = ax2.plot(ep, history_df["mean_grad_norm"], color="#718096", linestyle="--", marker="^", markersize=3.5, label="Mean Grad Norm")
    ax.set_yscale("log")
    ax.set_title(f"{model_name}: Learning Rate Schedule & Gradient Norm")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate (log)", color="#2f855a")
    ax2.set_ylabel("Mean Gradient L2 Norm", color="#718096")
    lines = l1 + l2
    ax.legend(lines, [line.get_label() for line in lines], loc="upper right", fontsize=9)

    return _finalize_fig(fig, save_path)


def plot_predictions_and_error_analysis(
    df_err: pd.DataFrame,
    peak_threshold: float,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 4-panel error analysis dashboard (kept for backward compatibility)."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    win_len = min(144 * 4, len(df_err))
    rolling_peaks = (df_err["y_true"] >= peak_threshold).rolling(win_len, min_periods=1).sum()
    end_pos = int(rolling_peaks.idxmax())
    start_pos = max(0, end_pos - win_len + 1)
    sub = df_err.iloc[start_pos : end_pos + 1]
    ax.plot(sub["date"], sub["y_true"], label="Actual", color="#1a202c", linewidth=1.4)
    ax.plot(sub["date"], sub["y_pred"], label=f"{model_name} Pred", color="#2b6cb0", linewidth=1.2, alpha=0.9)
    ax.axhline(peak_threshold, color="orange", linestyle=":", label=f"Peak P90 ({peak_threshold:.0f} Wh)")
    ax.set_title(f"{model_name}: 4-Day High-Activity Test Excerpt")
    ax.set_ylabel("Appliances (Wh)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    palette = {
        "Normal (<P90)": "#4299e1",
        "Peak (P90-P95)": "#ed8936",
        "Extreme Peak (>=P95)": "#e53e3e",
    }
    for reg, color in palette.items():
        part = df_err[df_err["regime"] == reg]
        if len(part) > 0:
            ax.scatter(part["y_true"], part["y_pred"], s=14, alpha=0.45, label=reg, color=color)
    lim = max(df_err["y_true"].max(), df_err["y_pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.2, label="Ideal y = x")
    ax.set_title(f"{model_name}: Predicted vs Actual by Load Regime")
    ax.set_xlabel("Actual Appliances (Wh)")
    ax.set_ylabel("Predicted Appliances (Wh)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    hr = df_err.groupby("hour").agg(model_mae=("abs_error", "mean"))
    ax.plot(hr.index, hr["model_mae"], marker="o", linewidth=2, label=f"{model_name} MAE")
    ax.set_title("Hourly MAE Breakdown")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("MAE (Wh)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    sns.histplot(df_err["residual"], bins=70, kde=True, ax=ax, color="#4c51bf")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax.axvline(df_err["residual"].mean(), color="red", linestyle=":", label=f"Bias={df_err['residual'].mean():+.2f} Wh")
    ax.set_xlim(-350, 350)
    ax.set_title(f"{model_name}: Residual Distribution (y_pred - y_true)")
    ax.set_xlabel("Residual (Wh)")
    ax.legend(fontsize=9)

    return _finalize_fig(fig, save_path)


def plot_model_comparison_bars(
    comparison_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Side-by-side comparison bar charts (kept for backward compatibility)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    ax = axes[0]
    b1 = ax.bar(x - width / 2, comparison_df["MAE"], width, label="Overall MAE", color="#3182ce")
    b2 = ax.bar(x + width / 2, comparison_df["RMSE"], width, label="Overall RMSE", color="#dd6b20")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("Error (Wh) — Lower is Better")
    ax.set_title("Test Set Comparison: Overall MAE & RMSE")
    ax.legend()

    ax = axes[1]
    b3 = ax.bar(x - width / 2, comparison_df["Peak_MAE"], width, label="Peak MAE (>=P90)", color="#c53030")
    b4 = ax.bar(x + width / 2, comparison_df["Peak_RMSE"], width, label="Peak RMSE (>=P90)", color="#805ad5")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel("Error (Wh) — Lower is Better")
    ax.set_title("Test Set Comparison: Peak-Load (>=P90) MAE & RMSE")
    ax.legend()

    return _finalize_fig(fig, save_path)


# ---------------------------------------------------------------------------
# Clean single-chart visualization helpers (one large clear chart per cell)
# ---------------------------------------------------------------------------


def plot_eda_distribution(
    df: pd.DataFrame,
    peak_threshold: float,
    extreme_threshold: float,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Appliances energy distribution with Median/P90/P95 lines."""
    fig, ax = plt.subplots(figsize=(10, 5))
    y = df["Appliances"]
    sns.histplot(y, bins=60, kde=True, ax=ax, color="#2b6cb0")
    ax.axvline(y.median(), color="green", linestyle="--", linewidth=1.8, label=f"Median ({y.median():.0f} Wh)")
    ax.axvline(peak_threshold, color="orange", linestyle="--", linewidth=1.8, label=f"Peak P90 ({peak_threshold:.0f} Wh)")
    ax.axvline(extreme_threshold, color="red", linestyle=":", linewidth=2.0, label=f"Extreme P95 ({extreme_threshold:.0f} Wh)")
    ax.set_title("Appliances Energy Distribution (Right-Skewed + Heavy Tail)", fontsize=13)
    ax.set_xlabel("Appliances (Wh)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_eda_diurnal_profile(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Diurnal load profile by hour of day."""
    fig, ax = plt.subplots(figsize=(10, 5))
    tmp = df[["date", "Appliances"]].copy()
    tmp["hour"] = tmp["date"].dt.hour
    hourly = tmp.groupby("hour")["Appliances"].agg(
        mean="mean",
        median="median",
        p90=lambda s: np.quantile(s, 0.90),
    )
    ax.plot(hourly.index, hourly["mean"], marker="o", label="Mean", linewidth=2.2)
    ax.plot(hourly.index, hourly["median"], marker="s", label="Median", linewidth=2.0)
    ax.fill_between(hourly.index, hourly["median"], hourly["p90"], alpha=0.2, label="Median–P90 band")
    ax.set_title("Diurnal Load Profile by Hour of Day", fontsize=13)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Appliances (Wh)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_eda_acf(
    df: pd.DataFrame,
    max_lag: int = 144,
    seq_len: int = 24,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Autocorrelation Function (ACF) of Appliances."""
    fig, ax = plt.subplots(figsize=(10, 5))
    y = df["Appliances"]
    lags = list(range(1, max_lag + 1))
    acfs = [y.autocorr(lag=k) for k in lags]
    ax.plot(lags, acfs, color="#2f855a", linewidth=2.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(seq_len, color="purple", linestyle="--", linewidth=1.8, label=f"Lookback L={seq_len} ({seq_len * 10 // 60}h)")
    ax.axvline(144, color="crimson", linestyle=":", linewidth=2.0, label="24h Cycle (Lag 144)")
    ax.set_title("Autocorrelation Function (ACF) of Appliances (10-min Steps)", fontsize=13)
    ax.set_xlabel("Lag (steps of 10 min)", fontsize=11)
    ax.set_ylabel("Autocorrelation", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_eda_7day_sample(
    df: pd.DataFrame,
    peak_threshold: float,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: 7-day sample trajectory showing bursty spikes."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sample = df.iloc[144 * 5 : 144 * 12]
    ax.plot(sample["date"], sample["Appliances"], linewidth=1.2, color="#2b6cb0", label="Appliances (Wh)")
    ax.axhline(peak_threshold, color="orange", linestyle="--", linewidth=1.8, label=f"Peak Threshold P90 ({peak_threshold:.0f} Wh)")
    ax.set_title("7-Day Sample Trajectory (Bursty Appliance Spikes)", fontsize=13)
    ax.set_xlabel("Timestamp", fontsize=11)
    ax.set_ylabel("Appliances (Wh)", fontsize=11)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_eda_correlations(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Pearson correlations with Appliances (red = rv1/rv2 noise)."""
    fig, ax = plt.subplots(figsize=(10, 7.5))
    num_cols = [c for c in df.columns if c != "date"]
    corrs = df[num_cols].corr(numeric_only=True)["Appliances"].drop("Appliances")
    corrs_sorted = corrs.reindex(corrs.abs().sort_values(ascending=True).index)
    colors = [
        "#e53e3e" if c in ("rv1", "rv2") else ("#3182ce" if v >= 0 else "#dd6b20")
        for c, v in corrs_sorted.items()
    ]
    ax.barh(corrs_sorted.index, corrs_sorted.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_title("Pearson Correlation with Appliances (Red = rv1/rv2 Noise)", fontsize=13)
    ax.set_xlabel("Correlation (r)", fontsize=11)
    ax.tick_params(axis="y", labelsize=9.5)
    return _finalize_fig(fig, save_path)


def plot_eda_chronological_splits(
    df: pd.DataFrame,
    train_end: int,
    val_end: int,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Chronological Train/Val/Test split on 24h rolling mean."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    roll = df["Appliances"].rolling(144, min_periods=1).mean()
    ax.plot(df["date"].iloc[:train_end], roll.iloc[:train_end], label="Train (70%)", color="#2b6cb0", linewidth=1.6)
    ax.plot(df["date"].iloc[train_end:val_end], roll.iloc[train_end:val_end], label="Validation (15%)", color="#d69e2e", linewidth=1.6)
    ax.plot(df["date"].iloc[val_end:], roll.iloc[val_end:], label="Test (15% - Held Out)", color="#e53e3e", linewidth=1.6)
    ax.axvline(df["date"].iloc[train_end], color="black", linestyle="--", alpha=0.75)
    ax.axvline(df["date"].iloc[val_end], color="black", linestyle="--", alpha=0.75)
    ax.set_title("Chronological Split (24h Rolling Mean — Zero Leakage)", fontsize=13)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("24h Rolling Mean Appliances (Wh)", fontsize=11)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_loss_curve(
    history_df: pd.DataFrame,
    best_epoch: int,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Train vs Validation Loss trajectory."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ep = history_df["epoch"]
    ax.plot(ep, history_df["train_loss"], label="Train Loss", marker="o", markersize=4.5, linewidth=2.2)
    ax.plot(ep, history_df["val_loss"], label="Validation Loss", marker="s", markersize=4.5, linewidth=2.2)
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.8, label=f"Best Checkpoint (Ep {best_epoch})")
    ax.set_title(f"{model_name}: Train vs Validation Loss", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss (Standardized log1p Space)", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_val_mae_rmse_curve(
    history_df: pd.DataFrame,
    best_epoch: int,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Validation Overall MAE & RMSE by epoch."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ep = history_df["epoch"]
    ax.plot(ep, history_df["val_mae"], label="Val MAE (Wh)", color="#2b6cb0", marker="o", markersize=4.5, linewidth=2.2)
    ax.plot(ep, history_df["val_rmse"], label="Val RMSE (Wh)", color="#dd6b20", marker="s", markersize=4.5, linewidth=2.2)
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.8, label=f"Best Checkpoint (Ep {best_epoch})")
    ax.set_title(f"{model_name}: Validation Overall MAE & RMSE", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Error (Wh)", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_val_peak_error_curve(
    history_df: pd.DataFrame,
    best_epoch: int,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Validation Peak-Load (>=P90) MAE & RMSE by epoch."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ep = history_df["epoch"]
    ax.plot(ep, history_df["val_peak_mae"], label="Val Peak MAE (Wh)", color="#9b2c2c", marker="o", markersize=4.5, linewidth=2.2)
    ax.plot(ep, history_df["val_peak_rmse"], label="Val Peak RMSE (Wh)", color="#805ad5", marker="s", markersize=4.5, linewidth=2.2)
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1.8, label=f"Best Checkpoint (Ep {best_epoch})")
    ax.set_title(f"{model_name}: Validation Peak-Load (>=P90) MAE & RMSE", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Error (Wh)", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_lr_and_grad_norm(
    history_df: pd.DataFrame,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Learning Rate schedule & Mean Gradient L2 Norm."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ep = history_df["epoch"]
    ax2 = ax.twinx()
    l1 = ax.plot(ep, history_df["lr"], color="#2f855a", marker="o", markersize=4.5, linewidth=2.2, label="Learning Rate")
    l2 = ax2.plot(
        ep, history_df["mean_grad_norm"], color="#4a5568", linestyle="--", marker="^", markersize=4.5, linewidth=2.0, label="Mean Grad Norm"
    )
    ax.set_yscale("log")
    ax.set_title(f"{model_name}: Learning Rate Schedule & Gradient Norm", fontsize=13)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Learning Rate (log)", color="#2f855a", fontsize=11)
    ax2.set_ylabel("Mean Gradient L2 Norm", color="#4a5568", fontsize=11)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_4day_forecast(
    df_err: pd.DataFrame,
    peak_threshold: float,
    model_name: str,
    secondary_pred: Optional[np.ndarray] = None,
    secondary_name: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: 4-day high-activity Test forecast vs Actual."""
    fig, ax = plt.subplots(figsize=(11, 5))
    win_len = min(144 * 4, len(df_err))
    rolling_peaks = (df_err["y_true"] >= peak_threshold).rolling(win_len, min_periods=1).sum()
    end_pos = int(rolling_peaks.idxmax())
    start_pos = max(0, end_pos - win_len + 1)
    sub = df_err.iloc[start_pos : end_pos + 1]

    ax.plot(sub["date"], sub["y_true"], label="Actual", color="#1a202c", linewidth=1.6)
    ax.plot(sub["date"], sub["y_pred"], label=f"{model_name}", color="#2b6cb0", linewidth=1.4, alpha=0.92)
    if secondary_pred is not None and secondary_name is not None:
        sec_slice = np.asarray(secondary_pred)[start_pos : end_pos + 1]
        ax.plot(sub["date"], sec_slice, label=secondary_name, color="#dd6b20", linewidth=1.2, linestyle="--", alpha=0.88)
    ax.axhline(peak_threshold, color="crimson", linestyle=":", linewidth=1.4, label=f"Peak P90 ({peak_threshold:.0f} Wh)")
    title_suffix = f" vs {secondary_name}" if secondary_name else ""
    ax.set_title(f"{model_name}{title_suffix}: 4-Day High-Activity Test Forecast", fontsize=13)
    ax.set_xlabel("Timestamp", fontsize=11)
    ax.set_ylabel("Appliances (Wh)", fontsize=11)
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_pred_vs_actual_scatter(
    df_err: pd.DataFrame,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Predicted vs Actual scatter colored by load regime."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    palette = {
        "Normal (<P90)": "#4299e1",
        "Peak (P90-P95)": "#ed8936",
        "Extreme Peak (>=P95)": "#e53e3e",
    }
    for reg, color in palette.items():
        part = df_err[df_err["regime"] == reg]
        if len(part) > 0:
            ax.scatter(part["y_true"], part["y_pred"], s=18, alpha=0.5, label=reg, color=color)
    lim = max(df_err["y_true"].max(), df_err["y_pred"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.4, label="Ideal y = x")
    ax.set_title(f"{model_name}: Predicted vs Actual by Load Regime", fontsize=13)
    ax.set_xlabel("Actual Appliances (Wh)", fontsize=11)
    ax.set_ylabel("Predicted Appliances (Wh)", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_hourly_mae(
    df_err: pd.DataFrame,
    model_name: str,
    df_err_secondary: Optional[pd.DataFrame] = None,
    secondary_name: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: MAE by hour of day (single model or head-to-head comparison)."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    hr1 = df_err.groupby("hour")["abs_error"].mean()
    ax.plot(hr1.index, hr1.values, marker="o", linewidth=2.2, color="#2b6cb0", label=f"{model_name} MAE")
    if df_err_secondary is not None and secondary_name is not None:
        hr2 = df_err_secondary.groupby("hour")["abs_error"].mean()
        ax.plot(hr2.index, hr2.values, marker="s", linewidth=2.0, linestyle="--", color="#dd6b20", label=f"{secondary_name} MAE")
    title = f"Hourly MAE: {model_name} vs {secondary_name}" if secondary_name else f"{model_name}: Hourly MAE Breakdown"
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("MAE (Wh)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_residual_distribution(
    df_err: pd.DataFrame,
    model_name: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Residual distribution (y_pred - y_true)."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.histplot(df_err["residual"], bins=70, kde=True, ax=ax, color="#4c51bf")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.4, label="Zero Error")
    ax.axvline(df_err["residual"].mean(), color="red", linestyle=":", linewidth=2.0, label=f"Mean Bias = {df_err['residual'].mean():+.2f} Wh")
    ax.set_xlim(-350, 350)
    ax.set_title(f"{model_name}: Residual Distribution (y_pred - y_true)", fontsize=13)
    ax.set_xlabel("Residual (Wh)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)


def plot_single_comparison_bar(
    comparison_df: pd.DataFrame,
    metric_cols: List[str],
    metric_labels: List[str],
    colors: List[str],
    title: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single grouped bar chart comparing models on selected metrics."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    models = comparison_df["Model"].tolist()
    x = np.arange(len(models))
    n_metrics = len(metric_cols)
    width = 0.34 if n_metrics == 2 else 0.25

    for idx, (col, label, color) in enumerate(zip(metric_cols, metric_labels, colors)):
        offset = (idx - (n_metrics - 1) / 2.0) * width
        bars = ax.bar(x + offset, comparison_df[col], width, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel("Error (Wh) — Lower is Better", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_ylim(0, comparison_df[metric_cols].to_numpy().max() * 1.18)
    ax.legend(fontsize=10)
    return _finalize_fig(fig, save_path)
