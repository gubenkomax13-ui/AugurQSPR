import unittest

import numpy as np
import pandas as pd

from modules import descriptor_project as project
from modules import prognostic_model_core as prediction
from modules import qspr_core as core


class NumericAndRowIntegrity(unittest.TestCase):
    def test_numeric_text_preserves_values_and_explicit_grouping(self):
        text = ["1.234", "0.001", ".001", "1.234e0", "1,234", "1 234", "1,234.5", "1.234,5"]
        expected = [1.234, .001, .001, 1.234, 1.234, 1234., 1234.5, 1234.5]
        np.testing.assert_allclose(core.qspr_to_numeric(text), expected)
        self.assertEqual(core.qspr_parse_numeric_value("1 2")["status"], "parse_failed")
        complex_value = core.qspr_parse_numeric_value(np.complex128(2 + 3j))
        self.assertEqual(complex_value["status"], "parse_failed")
        self.assertTrue(np.isnan(complex_value["value"]))

    def test_numeric_uncertainty_and_empty_input(self):
        for text in ("1 +/- -2", "1 +/- unknown", "1 +/- inf"):
            parsed = core.qspr_parse_numeric_value(text)
            self.assertEqual(parsed["status"], "invalid_uncertainty")
            self.assertTrue(np.isnan(parsed["value"]))
        self.assertEqual(core.qspr_parse_numeric_value("1 +/- 0.002")["uncertainty"], .002)
        empty = core.qspr_parse_numeric_series([])
        self.assertTrue(empty.empty)
        self.assertIn("value", empty)

    def test_import_rejects_leakage_and_excludes_censored_targets(self):
        data = pd.DataFrame({
            "SMILES": ["C", "CC", "CCC", "CCCC"], "y": ["<4", 6., 8., 10.],
            "row_position": [90, 95, 99, 103], "y__censor": ["", "", ">", ""],
            "d": [2, 3, 5, 6],
        })
        for col in ("y", "row_position", "y__censor"):
            with self.assertRaisesRegex(ValueError, "cannot be descriptors"):
                core.qspr_prepare_custom_descriptors_from_file(data, "y", [col])
        bundle = core.qspr_prepare_custom_descriptors_from_file(data, "y", ["d"])
        np.testing.assert_array_equal(bundle["y_all"], [6, 10])
        np.testing.assert_array_equal(bundle["X_all"], [[3], [6]])
        self.assertEqual(bundle["report"]["n_censored_target_rows"], 2)
        self.assertEqual(bundle["valid_indices"], [1, 3])

    def test_holdout_rejects_misalignment_before_training(self):
        x = np.arange(8.).reshape(-1, 1)
        y = x.ravel()
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            core.qspr_holdout_validation(x, y[:-1], "linear_regression")
        with self.assertRaisesRegex(ValueError, "Unknown manual"):
            core.qspr_holdout_validation(
                x, y, "linear_regression", use_random=False, manual_indices=[0, 999],
            )
        with self.assertRaisesRegex(ValueError, "unique source"):
            core.qspr_holdout_validation(
                x, y, "linear_regression", use_random=False, manual_indices=[5],
                valid_indices=[5, 5, 6, 7, 8, 9, 10, 11],
            )
        result = core.qspr_holdout_validation(x, y, "linear_regression", use_random=False, manual_indices=[1, 3])
        self.assertEqual(result["test_orig_indices"], [1, 3])

    def test_ready_schema_rejects_bad_tokens_but_accepts_missing(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            prediction.qspr_prog_validate_descriptor_schema(
                pd.DataFrame([[1, 2]], columns=["x", "x"]), ["x", "x"],
            )
        with self.assertRaises(ValueError):
            prediction.qspr_prog_validate_descriptor_schema(
                pd.DataFrame({"x": ["bad"]}), ["x"], allow_missing=True,
            )
        number, _ = prediction.qspr_prog_validate_descriptor_schema(
            pd.DataFrame({"x": [None, "", "2.5"]}), ["x"], allow_missing=True,
        )
        np.testing.assert_allclose(number["x"], [np.nan, np.nan, 2.5])

    def test_project_validates_dimensions_and_matrix_order_before_save(self):
        data = pd.DataFrame({"SMILES": ["C", "CC"], "y": [1., 2.]})
        descriptors = pd.DataFrame({"MolWt": [16., 30.]})
        bundle = dict(record_ids=core.qspr_descriptor_record_ids(data), valid_indices=[0, 1],
                      df_desc=descriptors, y_all=[1., 2.])
        for frame, match in ((descriptors.iloc[:1], "dimensions"),
                             (descriptors.iloc[::-1], "bundle order")):
            with self.assertRaisesRegex(ValueError, match):
                project.save_descriptor_project(
                    data, dict(bundle, df_desc=frame), smiles_col="SMILES", target_col="y",
                )
        encoded = project.save_descriptor_project(data, bundle, smiles_col="SMILES", target_col="y")
        restored, restored_bundle, _ = project.load_descriptor_project(encoded)
        self.assertEqual(restored["SMILES"].tolist(), ["C", "CC"])
        pd.testing.assert_frame_equal(restored_bundle["df_desc"], descriptors)
