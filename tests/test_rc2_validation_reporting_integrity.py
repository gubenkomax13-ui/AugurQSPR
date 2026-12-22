import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules import methodology_generator as methodology
from modules import qspr_core as core


class ValidationReportingIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_path = Path(__file__).resolve().parents[1] / "qspr_app.py"
        source = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        functions = {"qspr_bootstrap_validation", "qspr_y_randomization_test"}
        isolated = ast.Module(body=[node for node in source.body if isinstance(node, ast.FunctionDef)
                                    and node.name in functions], type_ignores=[])
        cls.app = {"np": np, "pd": pd, "qspr_core": core, "t": lambda key: key}
        exec(compile(isolated, str(source_path), "exec"), cls.app)

    def setUp(self):
        self.y = np.arange(12.)
        self.X = self.y[:, None]

    def test_y_randomization_requires_full_coverage_of_all_trials(self):
        for coverage, score, expected_status in [
            (12, np.nan, "undefined_statistic"),
            (8, .1, "incomplete_coverage"),
            (12, .1, "ok"),
        ]:
            scores = iter(((.8, 12), (.2, 12), (score, coverage), (.25, 12)))

            def fold(**_):
                result, count = next(scores)
                return {"metrics": {"R2": result, "RMSE": 1, "MAE": 1, "N_used": count}}

            with patch.object(core, "qspr_kfold_validation", side_effect=fold):
                output = self.app["qspr_y_randomization_test"](
                    self.X, self.y, "Ridge", list(range(12)), ["C"] * 12, n_permutations=3,
                )
            self.assertEqual(output["permutation_table"].at[1, "y_randomization.status"], expected_status)
            self.assertEqual(output["permutation_table"].at[1, "n_scored"], coverage)
            p_value = output["summary"]["p_value"]
            if expected_status == "ok":
                self.assertEqual(p_value, .25)
            else:
                self.assertTrue(np.isnan(p_value))

    def test_oof_rejects_overlapping_and_incomplete_partitions(self):
        split = qspr_split = core._qspr_cross_validation_with_coverage
        for folds, expected in (
            ([(np.array([0, 1, 2]), np.array([2, 3]))], "disjoint"),
            ([(np.array([0, 1, 2]), np.array([3]))], "exactly once"),
        ):
            with self.assertRaisesRegex(ValueError, expected):
                qspr_split(self.X[:4], self.y[:4], folds, "Ridge", None, True, None, None, None)

    def test_bootstrap_trial_has_one_status_and_respects_text_identifiers(self):
        ids = [f"cmp{i}" for i in range(12)]
        args = (self.X, self.y, "Ridge", ids, ["C"] * 12, "property")
        bootstrap = self.app["qspr_bootstrap_validation"]
        complete = bootstrap(*args, n_iterations=1)
        self.assertEqual(len(complete["iterations_table"]), 1)
        self.assertEqual(complete["summary"]["n_iterations_successful"], 1)
        saved = complete["oob_predictions_table"]["bootstrap.original_row"]
        self.assertGreater(len(saved), 0)
        self.assertTrue(set(saved).issubset(ids))
        partial_regressor = SimpleNamespace(
            fit=lambda *_: None,
            predict=lambda queries: np.array([np.nan] + [1.] * (len(queries) - 1)),
        )
        with patch.object(core, "qspr_make_model_pipeline", return_value=partial_regressor):
            partial = bootstrap(*args, n_iterations=1)
        self.assertEqual(len(partial["iterations_table"]), 1)
        self.assertEqual(partial["summary"]["n_iterations_successful"], 0)
        failed = partial["failed_iterations_table"].iloc[0]
        self.assertEqual(failed["oob_n"] - failed["oob_scored_n"], 1)

    def test_methodology_preserves_missing_values_and_labels_stress_test(self):
        result = methodology.generate_methodology_text({
            "validation": {
                "holdout": {"r2": .6},
                "external": {"fraction": .2, "r2_mean": .8, "r2_std": .1, "is_external_validation": False},
            }
        }, language="en")
        self.assertNotIn("External validation", result)
        self.assertIn("Internal distance-based hold-out stress test", result)
        self.assertNotIn("RMSE = 0.00", result)
        self.assertNotIn("MAE = 0.00", result)
        self.assertIn("R² = 0.600", result)
