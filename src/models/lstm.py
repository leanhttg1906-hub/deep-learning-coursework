"""Parameter-matched LSTM baseline for multivariate time-series energy regression (Extension)."""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMEnergyRegressor(nn.Module):
    """Multi-layer LSTM baseline matching the Transformer Encoder's preprocessing and residual readout."""

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        target_feature_idx: int = 0,
        use_residual_skip: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.target_feature_idx = target_feature_idx
        self.use_residual_skip = use_residual_skip

        self.input_proj = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden_size),
            nn.Linear(2 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

        if self.use_residual_skip:
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, n_features]
        h_in = self.input_proj(x)
        h_seq, _ = self.lstm(h_in)       # [B, L, hidden_size]
        h_seq = self.norm(h_seq)

        h_last = h_seq[:, -1, :]         # most recent hidden state
        h_mean = h_seq.mean(dim=1)       # global context across window
        rep = torch.cat([h_last, h_mean], dim=-1)

        out = self.head(rep).squeeze(-1)
        if self.use_residual_skip:
            return x[:, -1, self.target_feature_idx] + out
        return out
