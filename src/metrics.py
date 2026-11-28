"""Regression metrics (overall + peak-load regimes), baselines, and statistical tests."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge

from src.data import PreparedDataBundle


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error (%)."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + eps
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denom))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    peak_threshold: float,
    extreme_peak_threshold: float | None = None,
) -> Dict[str, float]:
    """Compute comprehensive overall, normal-load, peak-load, and extreme-peak metrics."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    abs_err = np.abs(err)
    sq_err = err ** 2

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    medae = float(np.median(abs_err))
    mape = float(100.0 * np.mean(abs_err / np.clip(np.abs(y_true), 1e-8, None)))
    wape = float(100.0 * np.sum(abs_err) / max(float(np.sum(np.abs(y_true))), 1e-8))
    ss_res = float(np.sum(sq_err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    bias = float(np.mean(err))

    peak_mask = y_true >= peak_threshold
    normal_mask = ~peak_mask

    def _subset_metrics(mask: np.ndarray, prefix: str) -> Dict[str, float]:
        count = int(mask.sum())
        if count == 0:
            return {
                f"{prefix}_count": 0,
                f"{prefix}_mae": float("nan"),
                f"{prefix}_rmse": float("nan"),
                f"{prefix}_mape": float("nan"),
                f"{prefix}_wape": float("nan"),
                f"{prefix}_bias": float("nan"),
            }
        return {
            f"{prefix}_count": count,
            f"{prefix}_mae": float(np.mean(abs_err[mask])),
            f"{prefix}_rmse": float(np.sqrt(np.mean(sq_err[mask]))),
            f"{prefix}_mape": float(100.0 * np.mean(abs_err[mask] / np.clip(np.abs(y_true[mask]), 1e-8, None))),
            f"{prefix}_wape": float(100.0 * np.sum(abs_err[mask]) / max(float(np.sum(np.abs(y_true[mask]))), 1e-8)),
            f"{prefix}_bias": float(np.mean(err[mask])),
        }

    metrics: Dict[str, float] = {
        "n_samples": int(len(y_true)),
        "mae": mae,
        "rmse": rmse,
        "medae": medae,
        "r2": r2,
        "mape": mape,
        "smape": smape(y_true, y_pred),
        "wape": wape,
        "bias": bias,
        "peak_threshold": float(peak_threshold),
    }
    metrics.update(_subset_metrics(normal_mask, "normal"))
    metrics.update(_subset_metrics(peak_mask, "peak"))

    if extreme_peak_threshold is not None:
        ext_mask = y_true >= extreme_peak_threshold
        metrics["extreme_peak_threshold"] = float(extreme_peak_threshold)
        metrics.update(_subset_metrics(ext_mask, "extreme_peak"))

    return metrics


def persistence_predictions(bundle: PreparedDataBundle, indices: np.ndarray, horizon: int = 1) -> np.ndarray:
    """Naive persistence baseline: y_hat(t) = y(t - horizon)."""
    return bundle.raw_target[indices - horizon].astype(np.float64)


def moving_average_predictions(
    bundle: PreparedDataBundle, indices: np.ndarray, window: int = 6, horizon: int = 1
) -> np.ndarray:
    """Causal moving average baseline over the past `window` steps."""
    preds = np.empty(len(indices), dtype=np.float64)
    for i, t in enumerate(indices):
        end = int(t) - horizon + 1
        start = end - window
        preds[i] = np.mean(bundle.raw_target[start:end])
    return preds


def seasonal_naive_predictions(
    bundle: PreparedDataBundle, indices: np.ndarray, period: int = 144
) -> np.ndarray:
    """Seasonal naive baseline using reading from exactly 24h earlier (`Appliances_lag144`)."""
    if "Appliances_lag144" in bundle.df_engineered.columns and period == 144:
        return bundle.df_engineered["Appliances_lag144"].to_numpy(dtype=np.float64)[indices]
    return bundle.raw_target[indices - period].astype(np.float64)


def fit_ridge_baseline(
    bundle: PreparedDataBundle,
    seq_len: int,
    horizon: int = 1,
    alphas: Tuple[float, ...] = (1.0, 10.0, 100.0, 500.0, 1000.0),
) -> Tuple[Ridge, float, Dict[str, np.ndarray]]:
    """Fit a causal linear Ridge regression baseline on flattened scaled windows (tuned on Val only)."""
    feats = bundle.train_dataset.features_scaled

    def _build_flat(indices: np.ndarray) -> np.ndarray:
        out = np.empty((len(indices), seq_len * feats.shape[1]), dtype=np.float32)
        for i, t in enumerate(indices):
            end = int(t) - horizon + 1
            out[i] = feats[end - seq_len : end].ravel()
        return out

    X_train = _build_flat(bundle.train_indices)
    y_train = bundle.raw_target[bundle.train_indices]
    X_val = _build_flat(bundle.val_indices)
    y_val = bundle.raw_target[bundle.val_indices]

    best_alpha = alphas[0]
    best_model = None
    best_val_rmse = float("inf")
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)
        pred_val = np.clip(model.predict(X_val), 0.0, None)
        val_rmse = float(np.sqrt(np.mean((pred_val - y_val) ** 2)))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_alpha = alpha
            best_model = model

    assert best_model is not None
    X_test = _build_flat(bundle.test_indices)
    preds = {
        "val": np.clip(best_model.predict(X_val), 0.0, None),
        "test": np.clip(best_model.predict(X_test), 0.0, None),
    }
    return best_model, best_alpha, preds


def paired_error_significance_test(
    y_true: np.ndarray,
    pred_model_a: np.ndarray,
    pred_model_b: np.ndarray,
    loss_type: str = "abs",
) -> Dict[str, float]:
    """Paired Diebold-Mariano-style test (Newey-West / lag-1 corrected t-test) comparing Model A vs Model B.

    Negative mean_diff means Model A has LOWER loss than Model B.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    err_a = np.asarray(pred_model_a, dtype=np.float64).ravel() - y_true
    err_b = np.asarray(pred_model_b, dtype=np.float64).ravel() - y_true

    if loss_type == "sq":
        d = err_a ** 2 - err_b ** 2
    else:
        d = np.abs(err_a) - np.abs(err_b)

    n = len(d)
    mean_d = float(np.mean(d))
    # Newey-West HAC variance with bandwidth L = floor(n^(1/3)) for time-series autocorrelation
    max_lag = max(1, int(round(n ** (1.0 / 3.0))))
    d_centered = d - mean_d
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_hat = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_hat += 2.0 * weight * gamma_k
    se = float(np.sqrt(max(var_hat, 1e-12) / n))
    dm_stat = mean_d / se
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return {
        "loss_type": loss_type,
        "mean_diff_a_minus_b": mean_d,
        "dm_statistic": float(dm_stat),
        "p_value": p_value,
        "significant_at_0_05": bool(p_value < 0.05),
    }
