"""Data loading, EDA helpers, leakage-free chronological splitting, and windowing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.config import ExperimentConfig


def load_raw_data(path: Path | str) -> pd.DataFrame:
    """Load the UCI Appliances Energy Prediction CSV and parse timestamps cleanly."""
    df = pd.read_csv(path)
    # Handle compact format 'YYYY-MM-DDHH:MM:SS' present in this dataset as well as standard ISO
    parsed = pd.to_datetime(df["date"], format="%Y-%m-%d%H:%M:%S", errors="coerce")
    if parsed.isna().any():
        parsed = pd.to_datetime(df["date"], errors="raise")
    df["date"] = parsed
    df = df.sort_values("date").reset_index(drop=True)
    return df


def compute_eda_summary(df: pd.DataFrame, target_col: str = "Appliances") -> Dict[str, object]:
    """Return structured EDA diagnostics for validation and reporting."""
    diffs = df["date"].diff().dropna()
    y = df[target_col]
    rv_diff = float((df["rv1"] - df["rv2"]).abs().max()) if {"rv1", "rv2"}.issubset(df.columns) else None
    numeric_cols = [c for c in df.columns if c != "date"]
    corr_with_target = (
        df[numeric_cols].corr(numeric_only=True)[target_col].drop(target_col).sort_values(key=abs, ascending=False)
    )
    acf_lags = {lag: float(y.autocorr(lag=lag)) for lag in [1, 2, 3, 6, 12, 18, 24, 36, 72, 144]}

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_total": int(df.isna().sum().sum()),
        "duplicate_timestamps": int(df["date"].duplicated().sum()),
        "date_start": str(df["date"].iloc[0]),
        "date_end": str(df["date"].iloc[-1]),
        "is_monotonic_increasing": bool(df["date"].is_monotonic_increasing),
        "uniform_step_minutes": float(diffs.dt.total_seconds().median() / 60.0),
        "unique_step_counts": {str(k): int(v) for k, v in diffs.value_counts().items()},
        "rv1_rv2_max_abs_diff": rv_diff,
        "target_stats": {
            "mean": float(y.mean()),
            "std": float(y.std()),
            "min": float(y.min()),
            "p25": float(y.quantile(0.25)),
            "median": float(y.median()),
            "p75": float(y.quantile(0.75)),
            "p90": float(y.quantile(0.90)),
            "p95": float(y.quantile(0.95)),
            "p99": float(y.quantile(0.99)),
            "max": float(y.max()),
            "skewness": float(y.skew()),
            "kurtosis": float(y.kurt()),
        },
        "top_correlations": {k: float(v) for k, v in corr_with_target.head(10).items()},
        "rv_correlations": {
            k: float(corr_with_target[k]) for k in ("rv1", "rv2") if k in corr_with_target.index
        },
        "acf_lags": acf_lags,
    }


ENV_SENSOR_COLS: Tuple[str, ...] = (
    "T1", "RH_1", "T2", "RH_2", "T3", "RH_3", "T4", "RH_4", "T5", "RH_5",
    "T6", "RH_6", "T7", "RH_7", "T8", "RH_8", "T9", "RH_9",
    "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint",
)


def add_causal_features(df: pd.DataFrame, cfg: ExperimentConfig) -> Tuple[pd.DataFrame, List[str]]:
    """Engineer strictly causal features:
    - Drop random noise columns (`rv1`, `rv2`)
    - Optional Causal 24h rolling detrending for slow-drifting environmental sensors
    - Optional Causal Trend-Spike decomposition (1h rolling median baseline + high-frequency
      spike residual + short-term slopes & volatility)
    - Cyclical calendar encodings + optional 24h target lag
    - Places the autoregressive target channel (`Appliances_log1p` if `cfg.use_log_target` else
      `Appliances`) at index 0 of `feature_cols` so Residual Skip aligns identically with `target_scaler`.
    """
    out = df.copy()

    # Drop noise columns if present
    cols_to_drop = [c for c in cfg.drop_cols if c in out.columns]
    if cols_to_drop:
        out = out.drop(columns=cols_to_drop)

    # Strictly causal 24h rolling centering for slow-drifting environmental sensors
    if cfg.detrend_env_sensors:
        for col in ENV_SENSOR_COLS:
            if col in out.columns:
                out[col] = out[col] - out[col].rolling(window=144, min_periods=144).mean()

    y_raw_s = out[cfg.target_col].astype(np.float64)
    y_log_s = np.log1p(y_raw_s)

    if cfg.use_log_target:
        out["Appliances_log1p"] = y_log_s

    # Strictly causal Trend-Spike decomposition & local dynamics (zero future lookahead)
    if cfg.use_causal_spike_features:
        base_med_6 = y_raw_s.rolling(window=6, min_periods=6).median()
        out["app_baseline_med6"] = base_med_6
        out["app_spike_resid6"] = y_raw_s - base_med_6
        out["app_roll_mean3"] = y_raw_s.rolling(window=3, min_periods=3).mean()
        out["app_roll_std6"] = y_raw_s.rolling(window=6, min_periods=6).std()
        out["app_roll_max6"] = y_raw_s.rolling(window=6, min_periods=6).max()
        out["app_delta1"] = y_raw_s.diff(1)
        out["app_delta3"] = y_raw_s.diff(3)
        out["app_log_delta1"] = y_log_s.diff(1)
        if "lights" in out.columns:
            out["lights_delta1"] = out["lights"].diff(1)

    # Strictly causal calendar encodings
    hour_frac = out["date"].dt.hour + out["date"].dt.minute / 60.0
    dow = out["date"].dt.dayofweek
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(np.float32)

    # Strictly causal 24-hour seasonal lag (144 * 10 min = 24 hours)
    if cfg.use_daily_lag:
        out["Appliances_lag144"] = y_raw_s.shift(144)
        if cfg.use_log_target:
            out["Appliances_log_lag144"] = y_log_s.shift(144)

    if cfg.use_daily_lag or cfg.detrend_env_sensors:
        out = out.iloc[144:].reset_index(drop=True)
    elif cfg.use_causal_spike_features:
        out = out.iloc[6:].reset_index(drop=True)

    # Place autoregressive target channel at index 0
    primary_target_channel = "Appliances_log1p" if cfg.use_log_target else cfg.target_col
    other_cols = [c for c in out.columns if c not in ("date", primary_target_channel)]
    feature_cols = [primary_target_channel] + other_cols
    return out, feature_cols


class MultivariateTimeSeriesDataset(Dataset):
    """Causal sliding-window dataset returning (X_window, y_scaled, y_raw, last_y_raw, target_idx)."""

    def __init__(
        self,
        features_scaled: np.ndarray,
        target_scaled: np.ndarray,
        target_raw: np.ndarray,
        target_indices: np.ndarray,
        seq_len: int,
        horizon: int = 1,
    ) -> None:
        self.features_scaled = features_scaled.astype(np.float32)
        self.target_scaled = target_scaled.astype(np.float32)
        self.target_raw = target_raw.astype(np.float32)
        self.target_indices = target_indices.astype(np.int64)
        self.seq_len = int(seq_len)
        self.horizon = int(horizon)

        # Safety check: every target index must have a full causal history window
        min_required = self.seq_len + self.horizon - 1
        if len(self.target_indices) > 0 and int(self.target_indices.min()) < min_required:
            raise ValueError(
                f"Target index {int(self.target_indices.min())} < required lookback {min_required}"
            )

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t = int(self.target_indices[idx])
        win_end = t - self.horizon + 1          # exclusive end of input window
        win_start = win_end - self.seq_len      # inclusive start of input window
        x = self.features_scaled[win_start:win_end]          # [seq_len, n_features]
        y_s = self.target_scaled[t]                          # scalar
        y_r = self.target_raw[t]                             # scalar (Wh)
        last_y_r = self.target_raw[win_end - 1]              # most recent Appliances (Wh)
        return {
            "x": torch.from_numpy(x),
            "y_scaled": torch.tensor(y_s, dtype=torch.float32),
            "y_raw": torch.tensor(y_r, dtype=torch.float32),
            "last_y_raw": torch.tensor(last_y_r, dtype=torch.float32),
            "target_idx": torch.tensor(t, dtype=torch.long),
        }


@dataclass
class PreparedDataBundle:
    """Complete leakage-free data bundle for training, validation, and single-pass test evaluation."""

    df_engineered: pd.DataFrame
    feature_cols: List[str]
    target_col: str
    target_feature_idx: int
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    train_end_row: int
    val_end_row: int
    peak_threshold: float
    extreme_peak_threshold: float
    train_dataset: MultivariateTimeSeriesDataset
    val_dataset: MultivariateTimeSeriesDataset
    test_dataset: MultivariateTimeSeriesDataset
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    timestamps: pd.Series
    raw_target: np.ndarray
    use_log_target: bool = False

    def make_loaders(self, batch_size: int, num_workers: int = 0) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Create DataLoaders (shuffle ONLY on Train; chronological on Val and Test)."""
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        )
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        )
        return train_loader, val_loader, test_loader

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Convert standardized model-space target values back to original Wh scale."""
        arr = np.asarray(y_scaled, dtype=np.float64).reshape(-1, 1)
        y_model = self.target_scaler.inverse_transform(arr).ravel()
        if self.use_log_target:
            return np.expm1(np.clip(y_model, 0.0, 8.0))
        return y_model


def prepare_data(cfg: ExperimentConfig) -> PreparedDataBundle:
    """Load data, engineer causal features, split chronologically, fit scalers on Train only, and window."""
    raw_df = load_raw_data(cfg.data_path)
    df, feature_cols = add_causal_features(raw_df, cfg)

    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    if train_end <= cfg.seq_len + cfg.horizon:
        raise ValueError("Train split is too small for the requested seq_len and horizon.")

    features_raw = df[feature_cols].to_numpy(dtype=np.float64)
    target_raw = df[cfg.target_col].to_numpy(dtype=np.float64)
    target_model = np.log1p(target_raw) if cfg.use_log_target else target_raw

    # Fit scalers STRICTLY on Train rows [0:train_end] to guarantee zero leakage
    feature_scaler = StandardScaler()
    feature_scaler.fit(features_raw[:train_end])
    features_scaled = feature_scaler.transform(features_raw)

    target_scaler = StandardScaler()
    target_scaler.fit(target_model[:train_end].reshape(-1, 1))
    target_scaled = target_scaler.transform(target_model.reshape(-1, 1)).ravel()

    # Define Peak-Load thresholds STRICTLY from Train split
    peak_threshold = float(np.quantile(target_raw[:train_end], cfg.peak_quantile))
    extreme_peak_threshold = float(np.quantile(target_raw[:train_end], cfg.extreme_peak_quantile))

    # Build strictly non-overlapping chronological target index sets
    min_target_idx = cfg.seq_len + cfg.horizon - 1
    train_indices = np.arange(min_target_idx, train_end, dtype=np.int64)
    val_indices = np.arange(train_end, val_end, dtype=np.int64)
    test_indices = np.arange(val_end, n, dtype=np.int64)

    train_dataset = MultivariateTimeSeriesDataset(
        features_scaled, target_scaled, target_raw, train_indices, cfg.seq_len, cfg.horizon
    )
    val_dataset = MultivariateTimeSeriesDataset(
        features_scaled, target_scaled, target_raw, val_indices, cfg.seq_len, cfg.horizon
    )
    test_dataset = MultivariateTimeSeriesDataset(
        features_scaled, target_scaled, target_raw, test_indices, cfg.seq_len, cfg.horizon
    )

    primary_target_channel = "Appliances_log1p" if cfg.use_log_target else cfg.target_col

    return PreparedDataBundle(
        df_engineered=df,
        feature_cols=feature_cols,
        target_col=cfg.target_col,
        target_feature_idx=feature_cols.index(primary_target_channel),
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        train_end_row=train_end,
        val_end_row=val_end,
        peak_threshold=peak_threshold,
        extreme_peak_threshold=extreme_peak_threshold,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        timestamps=df["date"],
        raw_target=target_raw,
        use_log_target=cfg.use_log_target,
    )
