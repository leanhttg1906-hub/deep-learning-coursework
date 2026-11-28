"""Error analysis utilities for energy consumption regression."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.data import PreparedDataBundle


def build_error_dataframe(
    bundle: PreparedDataBundle,
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    persistence_pred: np.ndarray,
) -> pd.DataFrame:
    """Build a detailed per-timestep error table for regime, temporal, and event diagnostics."""
    ts = bundle.timestamps.iloc[indices].reset_index(drop=True)
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    persistence_pred = np.asarray(persistence_pred, dtype=np.float64)

    residual = y_pred - y_true
    abs_err = np.abs(residual)
    pers_abs_err = np.abs(persistence_pred - y_true)
    actual_delta = y_true - persistence_pred
    pred_delta = y_pred - persistence_pred

    regime = np.where(
        y_true >= bundle.extreme_peak_threshold,
        "Extreme Peak (>=P95)",
        np.where(y_true >= bundle.peak_threshold, "Peak (P90-P95)", "Normal (<P90)"),
    )
    event_type = np.where(
        actual_delta >= 100.0,
        "Spike Onset (+>=100 Wh)",
        np.where(actual_delta <= -100.0, "Spike Drop (-<=100 Wh)", "Steady / Gradual"),
    )

    df_err = pd.DataFrame(
        {
            "target_idx": indices,
            "date": ts,
            "hour": ts.dt.hour,
            "dayofweek": ts.dt.dayofweek,
            "is_weekend": (ts.dt.dayofweek >= 5).astype(int),
            "y_true": y_true,
            "y_pred": y_pred,
            "persistence_pred": persistence_pred,
            "residual": residual,
            "abs_error": abs_err,
            "sq_error": residual ** 2,
            "persistence_abs_error": pers_abs_err,
            "improvement_vs_persistence": pers_abs_err - abs_err,
            "actual_delta": actual_delta,
            "pred_delta": pred_delta,
            "regime": regime,
            "event_type": event_type,
        }
    )
    return df_err


def summarize_error_analysis(df_err: pd.DataFrame) -> Dict[str, pd.DataFrame | Dict[str, float]]:
    """Aggregate errors by load regime, dynamic event type, hour of day, and worst cases."""

    def _agg(group_col: str) -> pd.DataFrame:
        grouped = (
            df_err.groupby(group_col, observed=False)
            .agg(
                count=("y_true", "size"),
                mean_true=("y_true", "mean"),
                mean_pred=("y_pred", "mean"),
                mae=("abs_error", "mean"),
                rmse=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
                bias=("residual", "mean"),
                persistence_mae=("persistence_abs_error", "mean"),
                persistence_rmse=(
                    "persistence_pred",
                    lambda s: float(
                        np.sqrt(np.mean((s - df_err.loc[s.index, "y_true"]) ** 2))
                    ),
                ),
            )
            .reset_index()
        )
        grouped["mae_gain_vs_pers"] = grouped["persistence_mae"] - grouped["mae"]
        grouped["rmse_gain_vs_pers"] = grouped["persistence_rmse"] - grouped["rmse"]
        return grouped

    by_regime = _agg("regime")
    by_event = _agg("event_type")
    by_hour = _agg("hour")
    worst_cases = df_err.nlargest(15, "abs_error")[
        ["date", "y_true", "y_pred", "persistence_pred", "residual", "abs_error", "regime", "event_type"]
    ].reset_index(drop=True)

    resid = df_err["residual"]
    resid_stats = {
        "mean_bias": float(resid.mean()),
        "std": float(resid.std()),
        "skewness": float(resid.skew()),
        "p05_error": float(resid.quantile(0.05)),
        "p50_error": float(resid.quantile(0.50)),
        "p95_error": float(resid.quantile(0.95)),
        "lag1_autocorr": float(resid.autocorr(lag=1)),
        "lag6_autocorr": float(resid.autocorr(lag=6)),
        "pct_better_than_persistence": float(100.0 * (df_err["abs_error"] < df_err["persistence_abs_error"]).mean()),
    }

    return {
        "by_regime": by_regime,
        "by_event": by_event,
        "by_hour": by_hour,
        "worst_cases": worst_cases,
        "residual_stats": resid_stats,
    }
