import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules import qspr_core as core
from modules import validation_extensions_core as validation


class SelectionAndStressIntegrity(unittest.TestCase):
    def setUp(self):
        self.y = np.arange(12.)
        self.X = np.c_[self.y, self.y ** 2]

    def test_local_gep_remains_available(self):
        model = core.qspr_create_regression_model("GEP", params={"gep_generations": 3})
        self.assertIsInstance(model, core.QSPRSymbolicRegressor)
        self.assertEqual(model.generations, 3)

    def test_nested_validation_adapts_to_outer_training_size(self):
        with patch.object(core, "qspr_get_param_grid", return_value={"model__alpha": [1.]}):
            result = core.qspr_auto_select_and_tune(
                self.X[:5], self.y[:5], ["a", "b"], "Ridge", cv=5, feature_selection_method="none",
            )
        self.assertEqual(result["cv_status"], "ok")
        self.assertEqual(result["nested_inner_cv_folds"], 4)
        self.assertTrue(np.isfinite(result["y_cv_pred"]).all())

    def test_imputer_preserves_feature_identity_for_selector(self):
        x = np.c_[np.full(len(self.y), np.nan), self.X]
        names = ["empty", "a", "b"]
        result = core.qspr_auto_select_and_tune(
            x, self.y, names, "Ridge", feature_selection_method="basic_cleaning",
            remove_correlated=False, optimize_hyperparams=False,
        )
        self.assertEqual(result["selected_indices"], [1, 2])
        self.assertEqual(result["selected_desc_names"], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "match the feature matrix"):
            core.qspr_auto_select_and_tune(x, self.y, names[:2], "Ridge", optimize_hyperparams=False)

    def test_selector_validates_choice_and_prediction_schema(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            core.QSPRDescriptorSelector(method="not_a_selector").fit(self.X, self.y)
        selector = core.QSPRDescriptorSelector(desc_names=["a", "b"], method="none").fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "width"):
            selector.transform(np.c_[self.X, self.y])
        with self.assertRaisesRegex(ValueError, "order"):
            selector.transform(pd.DataFrame(self.X, columns=["b", "a"]))
        with self.assertRaisesRegex(ValueError, "input names"):
            selector.get_feature_names_out(["b", "a"])

    def test_grid_never_invents_unrequested_pls_or_knn_parameter(self):
        for model, parameter in (("pls_regression", "n_components"), ("knn_regression", "n_neighbors")):
            key = f"model__{parameter}"
            with self.assertRaisesRegex(ValueError, "No requested"):
                core.qspr_filter_param_grid_for_cv(model, {key: [9]}, 12, 3, 3)
            self.assertEqual(core.qspr_filter_param_grid_for_cv(model, {key: [2, 9]}, 12, 3, 3),
                             {key: [2]})

    def test_curve_only_calls_a_plateau_when_supported(self):
        curve = pd.DataFrame({"train_size": [10, 20], "train_rmse_mean": [1., 2.],
                              "cv_rmse_mean": [1., 2.], "cv_rmse_std": [.1, .2]})
        self.assertEqual(validation.interpret_learning_curve_table(curve)["primary_diagnosis"],
                         "worsening_validation_error")
        self.assertEqual(validation.interpret_learning_curve_table(curve.iloc[:1])["primary_diagnosis"],
                         "insufficient_curve_points")
        curve.loc[1, ["train_rmse_mean", "cv_rmse_mean"]] = 1.01
        self.assertEqual(validation.interpret_learning_curve_table(curve)["primary_diagnosis"], "curve_plateau")

    def test_stress_test_preserves_text_ids_and_checks_input_before_fitting(self):
        simulate = core.qspr_external_validation_simulator
        ids = [f"cmp{i}" for i in range(12)]
        result = simulate(self.X, self.y, "Ridge", valid_indices=ids, n_repeats=1)
        self.assertEqual(set(result["test_selection_frequency"]["original_index"]), set(ids))
        self.assertFalse(result["is_external_validation"])
        self.assertIn("Internal distance-based", result["combined_test_table"].iloc[0, -1])
        with self.assertRaisesRegex(ValueError, "matching rows"):
            simulate(self.X, self.y[:-1], "Ridge", n_repeats=1)
        with self.assertRaisesRegex(ValueError, "metadata"):
            simulate(self.X, self.y, "Ridge", valid_indices=ids[:-1], n_repeats=1)
        with self.assertRaisesRegex(ValueError, "at least one repetition"):
            simulate(self.X, self.y, "Ridge", n_repeats=0)
