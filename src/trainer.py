"""Training loop with rich progress monitoring, checkpointing, and training-health checks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.data import PreparedDataBundle
from src.metrics import compute_regression_metrics


def _compute_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    cfg: ExperimentConfig,
    peak_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute regression loss in standardized space, with optional extra peak-load emphasis."""
    if cfg.loss_name == "huber":
        per_sample = nn.functional.smooth_l1_loss(preds, targets, beta=cfg.huber_delta, reduction="none")
    elif cfg.loss_name == "mse":
        per_sample = nn.functional.mse_loss(preds, targets, reduction="none")
    elif cfg.loss_name == "l1":
        per_sample = nn.functional.l1_loss(preds, targets, reduction="none")
    elif cfg.loss_name == "hybrid":
        l1 = nn.functional.l1_loss(preds, targets, reduction="none")
        huber = nn.functional.smooth_l1_loss(preds, targets, beta=cfg.huber_delta, reduction="none")
        per_sample = 0.5 * l1 + 0.5 * huber
    else:
        raise ValueError(f"Unsupported loss_name: {cfg.loss_name}")

    if peak_mask is not None and cfg.peak_loss_weight > 0.0:
        weights = torch.ones_like(per_sample)
        weights = weights + cfg.peak_loss_weight * peak_mask.float()
        return torch.mean(per_sample * weights)
    return torch.mean(per_sample)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    bundle: PreparedDataBundle,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    """Run inference on a DataLoader and return predictions in both scaled and original Wh units."""
    model.eval()
    preds_scaled: List[np.ndarray] = []
    targets_scaled: List[np.ndarray] = []
    targets_raw: List[np.ndarray] = []
    last_y_raw: List[np.ndarray] = []
    indices: List[np.ndarray] = []

    for batch in loader:
        x = batch["x"].to(device)
        out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        preds_scaled.append(out.cpu().numpy())
        targets_scaled.append(batch["y_scaled"].numpy())
        targets_raw.append(batch["y_raw"].numpy())
        last_y_raw.append(batch["last_y_raw"].numpy())
        indices.append(batch["target_idx"].numpy())

    pred_s = np.concatenate(preds_scaled)
    y_s = np.concatenate(targets_scaled)
    y_r = np.concatenate(targets_raw)
    last_r = np.concatenate(last_y_raw)
    idx = np.concatenate(indices)

    # Energy consumption cannot be negative; clip lower bound at 0.0 Wh
    pred_wh = np.clip(bundle.inverse_transform_target(pred_s), 0.0, None)
    return {
        "pred_scaled": pred_s,
        "y_scaled": y_s,
        "pred_wh": pred_wh,
        "y_wh": y_r,
        "last_y_wh": last_r,
        "target_idx": idx,
    }


def evaluate_training_health(history_df: pd.DataFrame, best_epoch: int) -> Dict[str, object]:
    """Audit training curves against reliability criteria:
    1. Train loss decreases meaningfully.
    2. Validation loss decreases and stabilizes (best checkpoint selected).
    3. Train and Validation do not diverge sharply (overfitting check);
       notes that slightly higher Train loss than Val loss can be normal under dropout.
    """
    init_train = float(history_df["train_loss"].iloc[0])
    final_train = float(history_df["train_loss"].iloc[-1])
    best_row = history_df.loc[history_df["epoch"] == best_epoch].iloc[0]
    best_val = float(best_row["val_loss"])
    init_val = float(history_df["val_loss"].iloc[0])
    final_val = float(history_df["val_loss"].iloc[-1])
    best_train = float(best_row["train_loss"])

    train_reduction_pct = 100.0 * (init_train - best_train) / max(init_train, 1e-12)
    val_reduction_pct = 100.0 * (init_val - best_val) / max(init_val, 1e-12)

    # Overfitting divergence check after best epoch
    post_best_val_increase_pct = 100.0 * (final_val - best_val) / max(best_val, 1e-12)
    train_dropped_after_best = final_train < best_train * 0.95
    severe_overfit = bool(train_dropped_after_best and post_best_val_increase_pct > 10.0)

    train_gt_val_at_best = bool(best_train > best_val)
    val_stabilized = bool(post_best_val_increase_pct <= 10.0)

    return {
        "best_epoch": int(best_epoch),
        "total_epochs_run": int(len(history_df)),
        "init_train_loss": init_train,
        "best_epoch_train_loss": best_train,
        "final_train_loss": final_train,
        "init_val_loss": init_val,
        "best_val_loss": best_val,
        "final_val_loss": final_val,
        "train_loss_reduction_pct": float(train_reduction_pct),
        "val_loss_reduction_pct": float(val_reduction_pct),
        "post_best_val_drift_pct": float(post_best_val_increase_pct),
        "train_loss_decreased": bool(final_train < init_train and best_train <= init_train),
        "val_loss_improved": bool(best_val <= init_val),
        "val_stabilized": val_stabilized,
        "no_severe_overfitting": not severe_overfit,
        "train_higher_than_val_at_best_dropout_effect": train_gt_val_at_best,
        "overall_healthy": bool(
            (final_train < init_train) and (best_val <= init_val) and (not severe_overfit)
        ),
    }


@dataclass
class TrainingResult:
    """Outputs of a complete model training run."""

    model_name: str
    best_epoch: int
    best_val_loss: float
    checkpoint_path: Path
    history: pd.DataFrame
    health: Dict[str, object]
    val_metrics: Dict[str, float]
    total_train_time_sec: float


def train_model(
    model: nn.Module,
    bundle: PreparedDataBundle,
    cfg: ExperimentConfig,
    model_name: str,
    checkpoint_path: Path,
    verbose: bool = True,
) -> TrainingResult:
    """Train a PyTorch regression model with full monitoring, LR scheduling, and best-val checkpointing."""
    device = cfg.device
    model = model.to(device)
    train_loader, val_loader, _ = bundle.make_loaders(cfg.batch_size, cfg.num_workers)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = 1
    epochs_no_improve = 0
    records: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        grad_norms: List[float] = []

        for batch in train_loader:
            x = batch["x"].to(device)
            y_s = batch["y_scaled"].to(device)
            y_r = batch["y_raw"].to(device)
            peak_mask = y_r >= bundle.peak_threshold

            optimizer.zero_grad(set_to_none=True)
            preds = model(x)
            if isinstance(preds, tuple):
                preds = preds[0]
            loss = _compute_loss(preds, y_s, cfg, peak_mask=peak_mask)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm))
            grad_norms.append(grad_norm)
            optimizer.step()

            bs = x.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

        train_loss = train_loss_sum / max(train_count, 1)

        # Validation evaluation (no gradient updates, dropout disabled)
        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        val_preds_s: List[np.ndarray] = []
        val_targets_r: List[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y_s = batch["y_scaled"].to(device)
                y_r = batch["y_raw"].to(device)
                peak_mask = y_r >= bundle.peak_threshold

                preds = model(x)
                if isinstance(preds, tuple):
                    preds = preds[0]
                vloss = _compute_loss(preds, y_s, cfg, peak_mask=peak_mask)
                bs = x.size(0)
                val_loss_sum += float(vloss.item()) * bs
                val_count += bs
                val_preds_s.append(preds.cpu().numpy())
                val_targets_r.append(batch["y_raw"].numpy())

        val_loss = val_loss_sum / max(val_count, 1)
        val_pred_wh = np.clip(bundle.inverse_transform_target(np.concatenate(val_preds_s)), 0.0, None)
        val_y_wh = np.concatenate(val_targets_r)
        val_metrics = compute_regression_metrics(
            val_y_wh, val_pred_wh, bundle.peak_threshold, bundle.extreme_peak_threshold
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)
        ep_time = time.perf_counter() - ep_t0

        records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "val_peak_mae": val_metrics["peak_mae"],
                "val_peak_rmse": val_metrics["peak_rmse"],
                "lr": current_lr,
                "mean_grad_norm": float(np.mean(grad_norms)),
                "epoch_time_sec": ep_time,
            }
        )

        improved = val_loss < (best_val_loss - cfg.early_stopping_min_delta)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved or epochs_no_improve >= cfg.early_stopping_patience):
            marker = "*" if improved else " "
            print(
                f"[{model_name}] Ep {epoch:02d}/{cfg.max_epochs} {marker} | "
                f"TrainLoss={train_loss:.5f} | ValLoss={val_loss:.5f} | "
                f"ValMAE={val_metrics['mae']:.2f} | ValRMSE={val_metrics['rmse']:.2f} | "
                f"PeakMAE={val_metrics['peak_mae']:.2f} | PeakRMSE={val_metrics['peak_rmse']:.2f} | "
                f"LR={current_lr:.1e} ({ep_time:.1f}s)"
            )

        if epochs_no_improve >= cfg.early_stopping_patience:
            if verbose:
                print(
                    f"[{model_name}] Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val_loss={best_val_loss:.5f})."
                )
            break

    total_time = time.perf_counter() - t_start

    # Restore best checkpoint strictly selected by lowest Validation loss
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    best_val_out = predict_loader(model, val_loader, bundle, device=device)
    best_val_metrics = compute_regression_metrics(
        best_val_out["y_wh"],
        best_val_out["pred_wh"],
        bundle.peak_threshold,
        bundle.extreme_peak_threshold,
    )
    history_df = pd.DataFrame(records)
    health = evaluate_training_health(history_df, best_epoch=best_epoch)

    return TrainingResult(
        model_name=model_name,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        checkpoint_path=checkpoint_path,
        history=history_df,
        health=health,
        val_metrics=best_val_metrics,
        total_train_time_sec=total_time,
    )
