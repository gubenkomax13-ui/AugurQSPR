import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules import prediction_uncertainty as uncertainty
from modules import prognostic_model_core as prediction
from modules import qspr_core as core


class PredictionDiagnosticIntegrity(unittest.TestCase):
    def test_training_rejects_invalid_selection_or_schema_before_fitting(self):
        data = pd.DataFrame({"SMILES": ["C", "CC", "CCC"], "y": [1., 5., 9.],
                             "record_id": ["a", "b", "c"]})
        args = (data, "SMILES", "y", [[1.], [2.], [3.]], [1., 5., 9.])
        with patch.object(prediction, "st", SimpleNamespace(session_state={})):
            cases = [
                ([0, 1, 2], [-1, 0], ["x"], "selected training"),
                ([0, 1, 2], [1.9, 0], ["x"], "selected training"),
                ([0, 1, 2], [0, 0], ["x"], "unique"),
                ([0, 1, 2], [0, 1], ["a", "b"], "feature matrix"),
                ([0, 1], [0, 1], ["x"], "must align"),
            ]
            for dataset, selected, names, message in cases:
                with self.subTest(selected=selected, names=names):
                    with self.assertRaisesRegex(ValueError, message):
                        prediction.qspr_prog_train_selected_model(
                            *args, dataset, selected, names, "linear_regression",
                        )
            trained = prediction.qspr_prog_train_selected_model(
                *args, [0, 1, 2], [2, 0], ["x"], "linear_regression",
            )
        self.assertEqual(trained["train_record_ids"], ["c", "a"])

    def test_ad_range_and_saved_leverage_agree_with_live_estimator(self):
        train = np.c_[np.arange(12.), np.ones(12)]
        saved = prediction.qspr_prog_build_ad_profile(X_train_scaled=train)["leverage"]
        live = prediction.qspr_prog_calculate_leverage_ad(train)
        self.assertEqual(saved["threshold"], .5)
        self.assertEqual(saved["threshold"], live["threshold"])
        self.assertEqual(saved["warnings"], live["warnings"])
        for check in (prediction.qspr_prog_range_ad, uncertainty.uncertainty_range_ad):
            with self.assertRaisesRegex(ValueError, "feature dimensions"):
                check([[0, 10], [1, 11]], [[.5]])

    def test_constant_r2_is_undefined_and_empty_seed_list_is_diagnosed(self):
        metrics = core.qspr_metrics([2.] * 10, [2.] * 10)
        self.assertTrue(np.isnan(metrics["R2"]))
        self.assertEqual(metrics["R2_reliability"], "not_interpretable_constant_target")
        self.assertEqual(metrics["RMSE"], 0)
        with self.assertRaisesRegex(ValueError, "at least one seed"):
            core.qspr_seed_stability_holdout(np.ones((4, 1)), np.arange(4.), "Ridge", seeds=[])

    def test_prediction_consensus_rejects_nonfinite_and_reports_equal_fallback(self):
        def model(value):
            return SimpleNamespace(predict=lambda X: np.full(len(X), value))

        entries = {"a": (model(2.), None), "b": (model(np.inf), None)}
        query = [[1.], [2.]]
        with self.assertRaisesRegex(RuntimeError, "finite consensus prediction"):
            core.qspr_consensus_predictions(entries, query)
        entries["b"] = (model(10.), None)
        result = core.qspr_consensus_predictions(
            entries, query, method="weighted_cv_rmse", weights={"a": 0., "b": 0.},
        )
        self.assertEqual(result["Consensus_mean"].tolist(), [6., 6.])
        self.assertEqual(set(result["Consensus_method"]), {"equal_mean"})

    def test_padel_dependency_status_is_machine_readable(self):
        with patch.object(core, "padel_available", False):
            values, diagnostics = core.qspr_calc_padel_descriptors_filtered(
                "CC", ["nAtom"], return_diagnostics=True,
            )
            self.assertEqual(core.qspr_calc_padel_descriptors_filtered("CC", ["nAtom"]), {})
        self.assertFalse(values)
        self.assertEqual(diagnostics[0]["source"], "PaDEL")
        self.assertEqual(diagnostics[0]["status"], "dependency_unavailable")
