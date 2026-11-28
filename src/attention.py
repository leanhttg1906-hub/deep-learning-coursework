"""Attention Map extraction, head-specialization metrics, and regime-conditioned visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy import stats
from torch.utils.data import DataLoader

from src.models.transformer import TransformerEnergyRegressor


@torch.no_grad()
def extract_attention_maps(
    model: TransformerEnergyRegressor,
    loader: DataLoader,
    device: str = "cpu",
) -> Dict[str, object]:
    """Collect per-layer multi-head self-attention matrices and temporal pooling weights over a DataLoader."""
    model.eval()
    layer_buffers: List[List[np.ndarray]] = [[] for _ in range(model.num_layers)]
    pooling_buffers: List[np.ndarray] = []
    target_indices: List[np.ndarray] = []
    y_raw_buffers: List[np.ndarray] = []
    last_y_buffers: List[np.ndarray] = []

    for batch in loader:
        x = batch["x"].to(device)
        _, attn_info = model(x, return_attention=True)
        for l_idx, w in enumerate(attn_info["layer_attentions"]):
            layer_buffers[l_idx].append(w.cpu().numpy())
        pooling_buffers.append(attn_info["pooling_weights"].cpu().numpy())
        target_indices.append(batch["target_idx"].numpy())
        y_raw_buffers.append(batch["y_raw"].numpy())
        last_y_buffers.append(batch["last_y_raw"].numpy())

    return {
        "layer_attentions": [np.concatenate(buf, axis=0) for buf in layer_buffers],  # each: [N, H, L, L]
        "pooling_weights": np.concatenate(pooling_buffers, axis=0),                  # [N, L]
        "target_idx": np.concatenate(target_indices, axis=0),
        "y_raw": np.concatenate(y_raw_buffers, axis=0),
        "last_y_raw": np.concatenate(last_y_buffers, axis=0),
    }


def summarize_head_specialization(layer_attentions: List[np.ndarray]) -> pd.DataFrame:
    """Compute quantitative specialization statistics for each (Layer, Head) pair."""
    rows = []
    eps = 1e-12
    for layer_idx, attn in enumerate(layer_attentions):
        _, nhead, seq_len, _ = attn.shape
        lags_steps = np.arange(seq_len, 0, -1, dtype=np.float64)

        for head_idx in range(nhead):
            w_all = attn[:, head_idx, :, :]
            w_last_q = w_all[:, -1, :]

            ent_all = -np.sum(w_all * np.log(np.clip(w_all, eps, 1.0)), axis=-1).mean()
            ent_last = -np.sum(w_last_q * np.log(np.clip(w_last_q, eps, 1.0)), axis=-1).mean()
            max_ent = float(np.log(seq_len))

            mean_last_profile = w_last_q.mean(axis=0)
            recent_30m = float(mean_last_profile[-3:].sum())
            mid_30m_2h = float(mean_last_profile[-12:-3].sum())
            long_2h_4h = float(mean_last_profile[:-12].sum())
            mean_lag_min = float(np.sum(mean_last_profile * lags_steps) * 10.0)
            peak_lag_step = int(lags_steps[int(np.argmax(mean_last_profile))])

            rows.append(
                {
                    "Layer": f"Layer {layer_idx + 1}",
                    "Head": f"Head {head_idx + 1}",
                    "Entropy (nats)": float(ent_all),
                    "Normalized Entropy": float(ent_all / max_ent),
                    "LastQuery Entropy": float(ent_last),
                    "Recent <=30m (%)": 100.0 * recent_30m,
                    "Mid 40m-2h (%)": 100.0 * mid_30m_2h,
                    "Long >2h (%)": 100.0 * long_2h_4h,
                    "Mean Attended Lag (min)": mean_lag_min,
                    "Top Attended Lag (min)": peak_lag_step * 10,
                }
            )
    return pd.DataFrame(rows)


def compute_attention_acf_alignment(
    pooling_weights: np.ndarray,
    last_layer_attn: np.ndarray,
    raw_target_series: pd.Series,
) -> Dict[str, float]:
    """Measure correlation between learned attention profile across lags and empirical ACF of Appliances."""
    seq_len = pooling_weights.shape[1]
    lags = list(range(seq_len, 0, -1))
    empirical_acf = np.array([float(raw_target_series.autocorr(lag=k)) for k in lags])

    mean_pool = pooling_weights.mean(axis=0)
    mean_last_q = last_layer_attn[:, :, -1, :].mean(axis=(0, 1))

    r_pool, p_pool = stats.pearsonr(mean_pool, empirical_acf)
    rho_pool, ps_pool = stats.spearmanr(mean_pool, empirical_acf)
    r_q, p_q = stats.pearsonr(mean_last_q, empirical_acf)
    rho_q, ps_q = stats.spearmanr(mean_last_q, empirical_acf)

    return {
        "pooling_vs_acf_pearson_r": float(r_pool),
        "pooling_vs_acf_pearson_p": float(p_pool),
        "pooling_vs_acf_spearman_rho": float(rho_pool),
        "pooling_vs_acf_spearman_p": float(ps_pool),
        "last_query_vs_acf_pearson_r": float(r_q),
        "last_query_vs_acf_pearson_p": float(p_q),
        "last_query_vs_acf_spearman_rho": float(rho_q),
        "last_query_vs_acf_spearman_p": float(ps_q),
    }


def plot_multihead_attention_grid(
    layer_attentions: List[np.ndarray],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot average self-attention heatmaps for every Layer and Head (kept for compatibility)."""
    num_layers = len(layer_attentions)
    nhead = layer_attentions[0].shape[1]
    seq_len = layer_attentions[0].shape[2]

    fig, axes = plt.subplots(num_layers, nhead, figsize=(4.2 * nhead, 3.8 * num_layers))
    if num_layers == 1:
        axes = np.expand_dims(axes, axis=0)

    tick_pos = np.linspace(0, seq_len - 1, 5, dtype=int)
    tick_labels = [f"-{(seq_len - p) * 10}m" for p in tick_pos]

    for l_idx in range(num_layers):
        mean_attn = layer_attentions[l_idx].mean(axis=0)
        for h_idx in range(nhead):
            ax = axes[l_idx, h_idx]
            sns.heatmap(
                mean_attn[h_idx],
                ax=ax,
                cmap="viridis",
                cbar=True,
                cbar_kws={"shrink": 0.8},
                square=True,
            )
            ax.set_title(f"Layer {l_idx + 1} — Head {h_idx + 1}", fontsize=11)
            ax.set_xticks(tick_pos + 0.5)
            ax.set_xticklabels(tick_labels, rotation=30, fontsize=8.5)
            ax.set_yticks(tick_pos + 0.5)
            ax.set_yticklabels(tick_labels, rotation=0, fontsize=8.5)
            if l_idx == num_layers - 1:
                ax.set_xlabel("Key Lag (Past Time)")
            if h_idx == 0:
                ax.set_ylabel("Query Lag")

    fig.suptitle("Mean Multi-Head Self-Attention Heatmaps Across Test Set", fontsize=14, y=1.02)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_regime_attention_and_case_study(
    attn_data: Dict[str, object],
    peak_threshold: float,
    raw_target_series: pd.Series,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 3-panel interpretability figure (kept for compatibility)."""
    pool_w = attn_data["pooling_weights"]
    last_layer = attn_data["layer_attentions"][-1]
    y_raw = attn_data["y_raw"]
    last_y = attn_data["last_y_raw"]
    delta = y_raw - last_y
    seq_len = pool_w.shape[1]
    lag_minutes = np.arange(seq_len, 0, -1) * 10

    normal_mask = y_raw < peak_threshold
    peak_mask = y_raw >= peak_threshold
    onset_mask = delta >= 100.0
    drop_mask = delta <= -100.0

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    ax = axes[0]
    for label, mask, style in [
        (f"Normal (<{peak_threshold:.0f} Wh, n={normal_mask.sum()})", normal_mask, "-o"),
        (f"Peak (>={peak_threshold:.0f} Wh, n={peak_mask.sum()})", peak_mask, "-s"),
        (f"Spike Onset (+>=100, n={onset_mask.sum()})", onset_mask, "--^"),
        (f"Spike Drop (-<=100, n={drop_mask.sum()})", drop_mask, ":d"),
    ]:
        if mask.sum() > 0:
            ax.plot(lag_minutes, pool_w[mask].mean(axis=0), style, markersize=4, linewidth=1.8, label=label)
    ax.invert_xaxis()
    ax.set_title("Temporal Pooling Attention by Load Regime")
    ax.set_xlabel("Lookback Lag (minutes before t)")
    ax.set_ylabel("Mean Attention Weight")
    ax.legend(fontsize=8)

    ax = axes[1]
    lags_steps = list(range(seq_len, 0, -1))
    acf_vals = np.array([float(raw_target_series.autocorr(lag=k)) for k in lags_steps])
    mean_last_q = last_layer[:, :, -1, :].mean(axis=(0, 1))
    mean_pool = pool_w.mean(axis=0)

    ax2 = ax.twinx()
    l1 = ax.plot(lag_minutes, mean_pool, "-o", color="#2b6cb0", markersize=4, linewidth=2, label="Pooling Attention")
    l2 = ax.plot(lag_minutes, mean_last_q, "--s", color="#805ad5", markersize=3.5, linewidth=1.8, label="Last-Layer Self-Attn (q_{t-1})")
    l3 = ax2.plot(lag_minutes, acf_vals, ":^", color="#dd6b20", markersize=4, linewidth=2, label="Empirical ACF(Appliances)")
    ax.invert_xaxis()
    ax.set_title("Learned Attention vs Empirical Autocorrelation")
    ax.set_xlabel("Lookback Lag (minutes before t)")
    ax.set_ylabel("Attention Weight", color="#2b6cb0")
    ax2.set_ylabel("Empirical ACF", color="#dd6b20")
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.5)

    ax = axes[2]
    peak_candidates = np.where((y_raw >= peak_threshold) & (last_y >= 150.0))[0]
    chosen = int(peak_candidates[np.argmax(y_raw[peak_candidates])]) if len(peak_candidates) > 0 else int(np.argmax(y_raw))
    t_idx = int(attn_data["target_idx"][chosen])
    hist_appliances = raw_target_series.iloc[t_idx - seq_len : t_idx].to_numpy()
    sample_pool_w = pool_w[chosen]

    ax_b = ax.twinx()
    b = ax_b.bar(lag_minutes, sample_pool_w, width=7.0, alpha=0.35, color="#3182ce", label="Pooling Attn Weight")
    ln = ax.plot(lag_minutes, hist_appliances, "-o", color="#c53030", linewidth=2, markersize=4, label="Past Appliances (Wh)")
    ax.invert_xaxis()
    ax.set_title(f"Peak Case Study (Actual y_t = {y_raw[chosen]:.0f} Wh)")
    ax.set_xlabel("Lookback Lag (minutes before t)")
    ax.set_ylabel("Historical Appliances (Wh)", color="#c53030")
    ax_b.set_ylabel("Attention Weight", color="#3182ce")
    ax.legend([ln[0], b], ["Past Appliances (Wh)", "Pooling Attn Weight"], loc="upper left", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Clean individual attention plots (large, readable, zero crowding)
# ---------------------------------------------------------------------------


def plot_attention_head_pair(
    layer_attention: np.ndarray,
    layer_num: int,
    head_indices: List[int],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot 2 attention heads side-by-side in a spacious figure so labels never overlap."""
    mean_attn = layer_attention.mean(axis=0)  # [H, L, L]
    seq_len = mean_attn.shape[1]
    tick_pos = np.linspace(0, seq_len - 1, 5, dtype=int)
    tick_labels = [f"-{(seq_len - p) * 10}m" for p in tick_pos]

    fig, axes = plt.subplots(1, len(head_indices), figsize=(6.4 * len(head_indices), 5.4))
    if len(head_indices) == 1:
        axes = [axes]

    for ax, h_idx in zip(axes, head_indices):
        sns.heatmap(
            mean_attn[h_idx],
            ax=ax,
            cmap="viridis",
            cbar=True,
            cbar_kws={"shrink": 0.85},
            square=True,
        )
        ax.set_title(f"Layer {layer_num} — Head {h_idx + 1}", fontsize=13)
        ax.set_xticks(tick_pos + 0.5)
        ax.set_xticklabels(tick_labels, rotation=25, fontsize=10)
        ax.set_yticks(tick_pos + 0.5)
        ax.set_yticklabels(tick_labels, rotation=0, fontsize=10)
        ax.set_xlabel("Key Lag (Past Time)", fontsize=11)
        ax.set_ylabel("Query Lag", fontsize=11)

    fig.tight_layout(w_pad=3.0)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_regime_pooling_attention(
    attn_data: Dict[str, object],
    peak_threshold: float,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Temporal Pooling Attention across Load Regimes."""
    pool_w = attn_data["pooling_weights"]
    y_raw = attn_data["y_raw"]
    last_y = attn_data["last_y_raw"]
    delta = y_raw - last_y
    seq_len = pool_w.shape[1]
    lag_minutes = np.arange(seq_len, 0, -1) * 10

    normal_mask = y_raw < peak_threshold
    peak_mask = y_raw >= peak_threshold
    onset_mask = delta >= 100.0
    drop_mask = delta <= -100.0

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, mask, style in [
        (f"Normal (<{peak_threshold:.0f} Wh, n={normal_mask.sum()})", normal_mask, "-o"),
        (f"Peak (>={peak_threshold:.0f} Wh, n={peak_mask.sum()})", peak_mask, "-s"),
        (f"Spike Onset (+>=100, n={onset_mask.sum()})", onset_mask, "--^"),
        (f"Spike Drop (-<=100, n={drop_mask.sum()})", drop_mask, ":d"),
    ]:
        if mask.sum() > 0:
            ax.plot(lag_minutes, pool_w[mask].mean(axis=0), style, markersize=5, linewidth=2.0, label=label)

    ax.invert_xaxis()
    ax.set_title("Temporal Pooling Attention by Load Regime", fontsize=13)
    ax.set_xlabel("Lookback Lag (minutes before t)", fontsize=11)
    ax.set_ylabel("Mean Attention Weight", fontsize=11)
    ax.legend(fontsize=10)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_attention_vs_acf(
    attn_data: Dict[str, object],
    raw_target_series: pd.Series,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Learned Attention Profile vs Empirical ACF of Appliances."""
    pool_w = attn_data["pooling_weights"]
    last_layer = attn_data["layer_attentions"][-1]
    seq_len = pool_w.shape[1]
    lag_minutes = np.arange(seq_len, 0, -1) * 10
    lags_steps = list(range(seq_len, 0, -1))
    acf_vals = np.array([float(raw_target_series.autocorr(lag=k)) for k in lags_steps])
    mean_last_q = last_layer[:, :, -1, :].mean(axis=(0, 1))
    mean_pool = pool_w.mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax2 = ax.twinx()
    l1 = ax.plot(lag_minutes, mean_pool, "-o", color="#2b6cb0", markersize=5, linewidth=2.2, label="Pooling Attention")
    l2 = ax.plot(lag_minutes, mean_last_q, "--s", color="#805ad5", markersize=4.5, linewidth=2.0, label="Last-Layer Self-Attn (q_{t-1})")
    l3 = ax2.plot(lag_minutes, acf_vals, ":^", color="#dd6b20", markersize=5, linewidth=2.2, label="Empirical ACF(Appliances)")

    ax.invert_xaxis()
    ax.set_title("Learned Attention vs Empirical Autocorrelation (ACF)", fontsize=13)
    ax.set_xlabel("Lookback Lag (minutes before t)", fontsize=11)
    ax.set_ylabel("Attention Weight", color="#2b6cb0", fontsize=11)
    ax2.set_ylabel("Empirical ACF", color="#dd6b20", fontsize=11)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=10)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_peak_attention_case_study(
    attn_data: Dict[str, object],
    peak_threshold: float,
    raw_target_series: pd.Series,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Single chart: Peak-load case study showing 4h past Appliances + Pooling Attention weights."""
    pool_w = attn_data["pooling_weights"]
    y_raw = attn_data["y_raw"]
    last_y = attn_data["last_y_raw"]
    seq_len = pool_w.shape[1]
    lag_minutes = np.arange(seq_len, 0, -1) * 10

    peak_candidates = np.where((y_raw >= peak_threshold) & (last_y >= 150.0))[0]
    chosen = int(peak_candidates[np.argmax(y_raw[peak_candidates])]) if len(peak_candidates) > 0 else int(np.argmax(y_raw))
    t_idx = int(attn_data["target_idx"][chosen])
    hist_appliances = raw_target_series.iloc[t_idx - seq_len : t_idx].to_numpy()
    sample_pool_w = pool_w[chosen]

    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax_b = ax.twinx()
    b = ax_b.bar(lag_minutes, sample_pool_w, width=7.0, alpha=0.35, color="#3182ce", label="Pooling Attn Weight")
    ln = ax.plot(lag_minutes, hist_appliances, "-o", color="#c53030", linewidth=2.2, markersize=5, label="Past Appliances (Wh)")

    ax.invert_xaxis()
    ax.set_title(f"Peak-Load Case Study (Actual y_t = {y_raw[chosen]:.0f} Wh)", fontsize=13)
    ax.set_xlabel("Lookback Lag (minutes before t)", fontsize=11)
    ax.set_ylabel("Historical Appliances (Wh)", color="#c53030", fontsize=11)
    ax_b.set_ylabel("Attention Weight", color="#3182ce", fontsize=11)
    ax.legend([ln[0], b], ["Past Appliances (Wh)", "Pooling Attn Weight"], loc="upper left", fontsize=10)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
