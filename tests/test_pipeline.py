"""Comprehensive automated test suite verifying data integrity, zero leakage, models, training health,
attention maps, metrics, and final executed experiment artifacts.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attention import compute_attention_acf_alignment, extract_attention_maps, summarize_head_specialization
from src.config import CHECKPOINTS_DIR, DATA_PATH, RESULTS_DIR, ExperimentConfig, set_seed
from src.data import compute_eda_summary, load_raw_data, prepare_data
from src.evaluation import build_error_dataframe, summarize_error_analysis
from src.metrics import (
    compute_regression_metrics,
    moving_average_predictions,
    paired_error_significance_test,
    persistence_predictions,
    seasonal_naive_predictions,
)
from src.models import LSTMEnergyRegressor, TransformerEnergyRegressor, count_trainable_parameters
from src.trainer import evaluate_training_health, train_model


class TestDataAndZeroLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = ExperimentConfig()
        cls.raw_df = load_raw_data(DATA_PATH)
        cls.bundle = prepare_data(cls.cfg)

    def test_raw_data_integrity(self) -> None:
        eda = compute_eda_summary(self.raw_df, self.cfg.target_col)
        self.assertEqual(eda["n_rows"], 19735)
        self.assertEqual(eda["n_cols"], 29)
        self.assertEqual(eda["missing_total"], 0)
        self.assertEqual(eda["duplicate_timestamps"], 0)
        self.assertTrue(eda["is_monotonic_increasing"])
        self.assertAlmostEqual(eda["uniform_step_minutes"], 10.0)
        self.assertAlmostEqual(eda["rv1_rv2_max_abs_diff"], 0.0)

    def test_noise_columns_dropped_and_target_first(self) -> None:
        self.assertNotIn("rv1", self.bundle.feature_cols)
        self.assertNotIn("rv2", self.bundle.feature_cols)
        expected_first = "Appliances_log1p" if self.cfg.use_log_target else "Appliances"
        self.assertEqual(self.bundle.feature_cols[0], expected_first)
        self.assertEqual(self.bundle.target_feature_idx, 0)
        self.assertEqual(self.bundle.df_engineered.isna().sum().sum(), 0)

    def test_strict_chronological_splits_no_overlap(self) -> None:
        tr_ts = self.bundle.timestamps.iloc[self.bundle.train_indices]
        va_ts = self.bundle.timestamps.iloc[self.bundle.val_indices]
        te_ts = self.bundle.timestamps.iloc[self.bundle.test_indices]
        self.assertLess(tr_ts.max(), va_ts.min())
        self.assertLess(va_ts.max(), te_ts.min())
        self.assertEqual(len(set(self.bundle.train_indices) & set(self.bundle.val_indices)), 0)
        self.assertEqual(len(set(self.bundle.val_indices) & set(self.bundle.test_indices)), 0)

    def test_scaler_fit_strictly_on_train(self) -> None:
        train_raw_target = self.bundle.raw_target[: self.bundle.train_end_row]
        expected_target_model = np.log1p(train_raw_target) if self.cfg.use_log_target else train_raw_target
        self.assertAlmostEqual(float(self.bundle.target_scaler.mean_[0]), float(expected_target_model.mean()), places=5)
        self.assertAlmostEqual(float(self.bundle.target_scaler.scale_[0]), float(expected_target_model.std()), places=5)
        # Residual skip channel 0 must share identical mean/scale with target_scaler
        self.assertAlmostEqual(float(self.bundle.feature_scaler.mean_[0]), float(self.bundle.target_scaler.mean_[0]), places=5)
        self.assertAlmostEqual(float(self.bundle.feature_scaler.scale_[0]), float(self.bundle.target_scaler.scale_[0]), places=5)
        # Peak threshold strictly from Train P90
        expected_p90 = float(np.quantile(train_raw_target, self.cfg.peak_quantile))
        self.assertAlmostEqual(self.bundle.peak_threshold, expected_p90, places=5)

    def test_causal_window_alignment(self) -> None:
        for ds in (self.bundle.train_dataset, self.bundle.val_dataset, self.bundle.test_dataset):
            for idx in (0, len(ds) // 2, len(ds) - 1):
                item = ds[idx]
                t = int(item["target_idx"].item())
                self.assertEqual(tuple(item["x"].shape), (self.cfg.seq_len, len(self.bundle.feature_cols)))
                self.assertAlmostEqual(
                    float(item["last_y_raw"].item()),
                    float(self.bundle.raw_target[t - self.cfg.horizon]),
                    places=4,
                )
                self.assertAlmostEqual(
                    float(item["y_raw"].item()),
                    float(self.bundle.raw_target[t]),
                    places=4,
                )


class TestModelsAndAttentionMath(unittest.TestCase):
    def setUp(self) -> None:
        set_seed(42)
        self.batch_size = 8
        self.seq_len = 24
        self.n_features = 32
        self.x = torch.randn(self.batch_size, self.seq_len, self.n_features)

    def test_transformer_forward_backward_and_attention_probabilities(self) -> None:
        model = TransformerEnergyRegressor(
            n_features=self.n_features,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
        )
        # In eval mode (dropout off), attention rows must form exact probability distributions
        model.eval()
        with torch.no_grad():
            preds_eval, attn_info = model(self.x, return_attention=True)
        self.assertEqual(tuple(preds_eval.shape), (self.batch_size,))
        self.assertEqual(len(attn_info["layer_attentions"]), 2)
        for layer_w in attn_info["layer_attentions"]:
            self.assertEqual(tuple(layer_w.shape), (self.batch_size, 4, self.seq_len, self.seq_len))
            row_sums = layer_w.sum(dim=-1)
            self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))
            self.assertGreaterEqual(float(layer_w.min().item()), 0.0)

        pool_w = attn_info["pooling_weights"]
        self.assertEqual(tuple(pool_w.shape), (self.batch_size, self.seq_len))
        self.assertTrue(torch.allclose(pool_w.sum(dim=-1), torch.ones(self.batch_size), atol=1e-5))

        # In train mode, verify gradients flow through all trainable parameters
        model.train()
        preds_train = model(self.x)
        loss = preds_train.pow(2).mean()
        loss.backward()
        grads_present = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
        self.assertGreater(grads_present, 10)

    def test_lstm_forward_backward_and_parameter_parity(self) -> None:
        trf = TransformerEnergyRegressor(n_features=self.n_features, d_model=64, nhead=4, num_layers=2, dim_feedforward=128)
        lstm = LSTMEnergyRegressor(n_features=self.n_features, hidden_size=64, num_layers=2, dropout=0.15)
        preds = lstm(self.x)
        self.assertEqual(tuple(preds.shape), (self.batch_size,))
        loss = preds.pow(2).mean()
        loss.backward()
        grads_present = sum(1 for p in lstm.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
        self.assertGreater(grads_present, 5)

        p_trf = count_trainable_parameters(trf)
        p_lstm = count_trainable_parameters(lstm)
        # Parameter-matched within 15%
        self.assertLess(abs(p_trf - p_lstm) / max(p_trf, p_lstm), 0.15)


class TestMetricsErrorAnalysisAndHealth(unittest.TestCase):
    def test_metrics_peak_slicing_and_dm_test(self) -> None:
        rng = np.random.default_rng(7)
        y_true = np.concatenate([rng.uniform(40, 120, size=180), rng.uniform(250, 600, size=20)])
        pred_good = y_true + rng.normal(0, 10, size=200)
        pred_bad = y_true + rng.normal(0, 40, size=200)

        m_good = compute_regression_metrics(y_true, pred_good, peak_threshold=220.0, extreme_peak_threshold=340.0)
        m_bad = compute_regression_metrics(y_true, pred_bad, peak_threshold=220.0, extreme_peak_threshold=340.0)
        self.assertLess(m_good["mae"], m_bad["mae"])
        self.assertLess(m_good["rmse"], m_bad["rmse"])
        self.assertLess(m_good["peak_mae"], m_bad["peak_mae"])
        self.assertEqual(m_good["peak_count"], 20)

        dm = paired_error_significance_test(y_true, pred_good, pred_bad, loss_type="abs")
        self.assertLess(dm["mean_diff_a_minus_b"], 0.0)
        self.assertTrue(dm["significant_at_0_05"])

    def test_training_health_diagnostics(self) -> None:
        healthy_hist = pd.DataFrame(
            {
                "epoch": [1, 2, 3, 4, 5],
                "train_loss": [0.50, 0.44, 0.41, 0.39, 0.38],
                "val_loss": [0.42, 0.36, 0.35, 0.352, 0.355],
            }
        )
        h_ok = evaluate_training_health(healthy_hist, best_epoch=3)
        self.assertTrue(h_ok["overall_healthy"])
        self.assertTrue(h_ok["train_loss_decreased"])
        self.assertTrue(h_ok["val_loss_improved"])
        self.assertTrue(h_ok["no_severe_overfitting"])

        overfit_hist = pd.DataFrame(
            {
                "epoch": [1, 2, 3, 4, 5],
                "train_loss": [0.50, 0.40, 0.30, 0.15, 0.08],
                "val_loss": [0.42, 0.35, 0.39, 0.48, 0.55],
            }
        )
        h_bad = evaluate_training_health(overfit_hist, best_epoch=2)
        self.assertFalse(h_bad["no_severe_overfitting"])
        self.assertFalse(h_bad["overall_healthy"])


class TestExecutedArtifactsAndScientificCriteria(unittest.TestCase):
    """Verify the actual trained checkpoints and saved Part 1 & Part 2 results meet all reliability criteria."""

    def test_part1_transformer_results_reliable_and_beats_persistence(self) -> None:
        p1_path = RESULTS_DIR / "part1_transformer_results.json"
        self.assertTrue(p1_path.exists(), "Part 1 results JSON must exist.")
        self.assertTrue((CHECKPOINTS_DIR / "transformer_best.pt").exists())

        with open(p1_path, "r", encoding="utf-8") as f:
            p1 = json.load(f)

        # Training health
        health = p1["transformer_health"]
        self.assertTrue(health["train_loss_decreased"])
        self.assertTrue(health["val_loss_improved"])
        self.assertTrue(health["val_stabilized"])
        self.assertTrue(health["no_severe_overfitting"])
        self.assertTrue(health["overall_healthy"])

        # Verify Transformer test quality against reference persistence computed directly from data
        m_trf = p1["test_metrics"]["Transformer Encoder"]
        y_te = self.bundle.raw_target[self.bundle.test_indices] if hasattr(self, "bundle") else None
        if y_te is None:
            bundle = prepare_data(ExperimentConfig())
            y_te = bundle.raw_target[bundle.test_indices]
            pers_te = persistence_predictions(bundle, bundle.test_indices, 1)
            m_pers = compute_regression_metrics(y_te, pers_te, bundle.peak_threshold, bundle.extreme_peak_threshold)
        self.assertLess(m_trf["mae"], m_pers["mae"], "Transformer Test MAE must be lower than lag-1 reference")
        self.assertLess(m_trf["rmse"], m_pers["rmse"], "Transformer Test RMSE must be lower than lag-1 reference")
        self.assertGreater(m_trf["r2"], m_pers["r2"], "Transformer Test R2 must exceed lag-1 reference")
        self.assertLess(m_trf["peak_mae"], m_pers["peak_mae"], "Transformer Test Peak MAE must be lower than lag-1 reference")
        self.assertLess(m_trf["peak_rmse"], m_pers["peak_rmse"], "Transformer Test Peak RMSE must be lower than lag-1 reference")

    def test_part2_extension_results_and_attention_outputs(self) -> None:
        p2_path = RESULTS_DIR / "part2_extension_results.json"
        if not p2_path.exists():
            self.skipTest("Part 2 has not been executed yet.")
        self.assertTrue((CHECKPOINTS_DIR / "lstm_best.pt").exists())

        with open(p2_path, "r", encoding="utf-8") as f:
            p2 = json.load(f)

        # LSTM training health
        self.assertTrue(p2["lstm_health"]["overall_healthy"])
        # Attention analysis outputs populated
        self.assertEqual(len(p2["head_specialization"]), 8)  # 2 layers x 4 heads
        for row in p2["head_specialization"]:
            total_pct = row["Recent <=30m (%)"] + row["Mid 40m-2h (%)"] + row["Long >2h (%)"]
            self.assertAlmostEqual(total_pct, 100.0, places=2)

        # Attention aligns significantly with empirical ACF
        align = p2["attention_acf_alignment"]
        self.assertGreater(align["pooling_vs_acf_pearson_r"], 0.4)
        self.assertLess(align["pooling_vs_acf_pearson_p"], 0.05)

    def test_executed_notebooks_have_no_errors_and_all_code_cells_executed(self) -> None:
        import nbformat

        nb_dir = PROJECT_ROOT / "notebook"
        expected = [
            nb_dir / "01_transformer_energy_prediction.ipynb",
            nb_dir / "02_extension_lstm_comparison_and_attention_analysis.ipynb",
        ]
        for nb_path in expected:
            self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
            nb = nbformat.read(nb_path, as_version=4)
            code_cells = [c for c in nb.cells if c.cell_type == "code"]
            self.assertGreater(len(code_cells), 5)
            for idx, cell in enumerate(code_cells):
                self.assertIsNotNone(
                    cell.get("execution_count"),
                    f"{nb_path.name} code cell #{idx} was not executed!",
                )
                for out in cell.get("outputs", []):
                    self.assertNotEqual(
                        out.get("output_type"),
                        "error",
                        f"{nb_path.name} code cell #{idx} raised an error: {out.get('evalue')}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
