"""Central configuration and reproducibility utilities for Topic 8."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "energydata_complete.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
RESULTS_DIR = ARTIFACTS_DIR / "results"


@dataclass
class ExperimentConfig:
    """Configuration for preprocessing, windowing, model architecture, and training."""

    # Reproducibility
    seed: int = 42

    # Data & windowing
    data_path: Path = DATA_PATH
    target_col: str = "Appliances"
    drop_cols: List[str] = field(default_factory=lambda: ["rv1", "rv2"])
    seq_len: int = 24          # 24 x 10 min = 4 hours of past multivariate readings
    horizon: int = 1           # Predict next 10-minute energy consumption
    train_ratio: float = 0.70
    val_ratio: float = 0.15    # Remaining 0.15 is Test
    peak_quantile: float = 0.90
    extreme_peak_quantile: float = 0.95
    use_daily_lag: bool = True
    detrend_env_sensors: bool = True        # Causal 24h rolling centering to remove seasonal covariate shift
    use_log_target: bool = True             # Model target in log1p(Wh) space to compress heavy tail & optimize % error
    use_causal_spike_features: bool = True  # Causal Trend-Spike decomposition & local slope/volatility features

    # DataLoader
    batch_size: int = 256
    num_workers: int = 0

    # Transformer Encoder architecture
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.15
    use_residual_skip: bool = True
    pooling: str = "last_and_attn"

    # LSTM Baseline architecture (Extension — parameter-matched to Transformer ~77k-80k params)
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.15

    # Optimization & training monitoring
    learning_rate: float = 5e-4
    weight_decay: float = 5e-4
    max_epochs: int = 30
    early_stopping_patience: int = 8
    early_stopping_min_delta: float = 1e-4
    grad_clip_norm: float = 1.0
    loss_name: str = "hybrid"  # 0.5*L1 + 0.5*Huber(delta=1.0): balances overall MAE & peak-load RMSE
    huber_delta: float = 1.0   # Used when loss_name is "huber" or "hybrid"
    peak_loss_weight: float = 0.0  # Optional extra weight on peak samples

    # Device
    device: str = "cpu"


def set_seed(seed: int = 42) -> None:
    """Set seeds across Python, NumPy, and PyTorch for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def ensure_output_dirs() -> None:
    """Create output subdirectories if they do not exist."""
    for d in (ARTIFACTS_DIR, CHECKPOINTS_DIR, FIGURES_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
