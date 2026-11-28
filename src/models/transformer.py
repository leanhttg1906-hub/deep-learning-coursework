"""Transformer Encoder architecture for multivariate time-series energy regression.

Exposes per-layer, per-head self-attention weights and temporal readout attention weights
natively for downstream attention-map analysis.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Standard fixed sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class PreLNTransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer Encoder block that returns exact per-head attention weights."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-LN Multi-Head Self-Attention
        h = self.norm1(x)
        attn_out, attn_weights = self.self_attn(
            h,
            h,
            h,
            need_weights=need_weights,
            average_attn_weights=False,  # preserve [B, nhead, L, L]
        )
        x = x + self.dropout1(attn_out)

        # Pre-LN Position-wise Feed-Forward Network
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class TemporalAttentionPooling(nn.Module):
    """Learnable additive attention pooling over temporal encoder states."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: [B, L, d_model]
        logits = self.score(h).squeeze(-1)              # [B, L]
        weights = torch.softmax(logits, dim=-1)         # [B, L]
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # [B, d_model]
        return pooled, weights


class TransformerEnergyRegressor(nn.Module):
    """Multivariate Time-Series Transformer Encoder for next-step energy regression."""

    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        max_len: int = 256,
        target_feature_idx: int = 0,
        use_residual_skip: bool = True,
        pooling: str = "last_and_attn",
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")

        self.n_features = n_features
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.target_feature_idx = target_feature_idx
        self.use_residual_skip = use_residual_skip
        self.pooling = pooling

        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)

        self.layers = nn.ModuleList(
            [
                PreLNTransformerEncoderBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.attn_pool = TemporalAttentionPooling(d_model)

        head_in_dim = 2 * d_model if pooling == "last_and_attn" else d_model
        self.head = nn.Sequential(
            nn.LayerNorm(head_in_dim),
            nn.Linear(head_in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        # Initialize final layer gently when predicting residual delta around y_{t-1}
        if self.use_residual_skip:
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, object]]:
        """Forward pass.

        Args:
            x: [B, L, n_features] scaled multivariate history window.
            return_attention: If True, also returns a dict containing
                'layer_attentions' (list of [B, nhead, L, L]) and
                'pooling_weights' ([B, L]).
        """
        h = self.input_proj(x)
        h = self.pos_encoder(h)

        layer_attentions: List[torch.Tensor] = []
        for layer in self.layers:
            h, attn_w = layer(h, need_weights=return_attention)
            if return_attention and attn_w is not None:
                layer_attentions.append(attn_w)

        h = self.final_norm(h)
        pooled_attn, pool_weights = self.attn_pool(h)

        if self.pooling == "last_and_attn":
            rep = torch.cat([h[:, -1, :], pooled_attn], dim=-1)
        elif self.pooling == "attn":
            rep = pooled_attn
        elif self.pooling == "last":
            rep = h[:, -1, :]
        else:
            rep = h.mean(dim=1)

        out = self.head(rep).squeeze(-1)  # [B]
        if self.use_residual_skip:
            last_target = x[:, -1, self.target_feature_idx]
            pred = last_target + out
        else:
            pred = out

        if return_attention:
            return pred, {
                "layer_attentions": layer_attentions,
                "pooling_weights": pool_weights,
            }
        return pred


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
