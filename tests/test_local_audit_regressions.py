"""Regression cases for the local e6f3a8c audit."""
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from modules import analysis_state as state
from modules import data_quality_core as qc
from modules import prediction_uncertainty as uncertainty
from modules import qspr_core as core
from modules import validation_extensions_core as validation
from modules.report_ui import _qmrf_validation_table


class LocalAuditTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(24.).reshape(-1, 1)
        self.y = np.arange(1., 25.)
        self.frame = pd.DataFrame({"a": self.x[:, 0], "y": self.y})

    def custom(self, *names):
        return core.qspr_prepare_custom_descriptors_from_file(self.frame, "y", list(names))

    def holdout(self, **kwargs):
        return core.qspr_holdout_validation(self.x, self.y, "Linear Regression", **kwargs)

    def test_custom_target_leakage(self):
        with self.assertRaisesRegex(ValueError, "Target"):
            self.custom("a", "y")

    def test_custom_service_row_as_feature(self):
        with self.assertRaisesRegex(ValueError, "service"):
            self.custom("row_position")

    def test_custom_censored_label(self):
        self.frame["y"] = self.frame.y.astype(str)
        self.frame.loc[0, "y"] = "<4"
        self.frame.loc[1, "y__censor"] = ">"
        self.assertEqual(self.custom("a")["valid_indices"], list(range(2, 24)))

    def test_aud121_duplicate_descriptor(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.custom("a", "a")

    def test_aud122_pipeline_description(self):
        for scale in (True, False):
            result = core.qspr_kfold_validation(self.x, self.y, "Linear Regression", scale=scale)
            self.assertEqual("scale" in result["preprocessing_pipeline"], scale)

    def test_aud123_train_only_imputation(self):
        for last in (0, 100):
            self.frame = pd.DataFrame({"a": [1, np.nan, 5, last], "y": [1, 2, 3, 4]})
            self.frame["b"] = [1, 2, 3, 4]
            matrix = self.custom("a", "b")["X_all"]
            self.assertTrue(np.isnan(matrix[1, 0]))
            pipe = core.qspr_make_model_pipeline(DummyRegressor())
            pipe.fit(matrix[:3], self.y[:3])
            self.assertEqual(pipe.named_steps["imputer"].statistics_[0], 3)

    def test_holdout_x_extra(self):
        self.y = self.y[:-1]
        with self.assertRaisesRegex(ValueError, "same number"):
            self.holdout()

    def test_holdout_manual_partial(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.holdout(use_random=False, manual_indices=[1, 99])

    def test_holdout_manual_duplicate_id(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.holdout(use_random=False, manual_indices=[1], valid_indices=[1, 1]+list(range(2,24)))

    def test_cache_array_schema(self):
        sig = state.descriptor_matrix_signature
        self.assertEqual(sig(self.x, self.y, ["a"], list(range(24))),
                         sig(self.x, self.y, np.array(["a"]), np.arange(24)))

    def test_cache_hash_tail(self):
        frame = pd.DataFrame({"a": [[1]]*1001})
        before = state.dataset_signature(frame)
        frame.at[1000, "a"] = [2]
        self.assertNotEqual(state.dataset_signature(frame), before)

    def test_interval_calibration_rank(self):
        quantile = uncertainty.uncertainty_conformal_quantile
        self.assertEqual(quantile(np.arange(1,11), .5), 6)
        self.assertTrue(np.isinf(quantile([1,2], .05)))

    def test_ad_empty_molecule(self):
        self.assertIsNone(uncertainty.uncertainty_similarity_ad([""], [""]))
        self.assertTrue(validation.murcko_scaffold_labels([""])[0].startswith("invalid"))

    def test_consensus_weight_domain(self):
        models = {i: {"model": DummyRegressor(strategy="constant", constant=i).fit(self.x, self.y)}
                  for i in (1, 2)}
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            uncertainty.uncertainty_model_consensus(models, self.x, {1: -1, 2: 2})

    def test_metrics_r2_constant_reference(self):
        result = core.qspr_metrics([2]*12, [2]*12)
        self.assertTrue(np.isnan(result["R2"]))
        self.assertIn("constant", result["R2_reliability"])

    def test_metrics_shape(self):
        with self.assertRaisesRegex(ValueError, "scalar"):
            core.qspr_metrics([[1,2],[3,4]], [1,2,3,4])

    def test_metrics_ccc_scale(self):
        for scale in (1, 1e-8):
            self.assertAlmostEqual(core.qspr_metrics(self.y*scale,self.y*scale)["CCC"], 1)

    def test_qmrf_oof_length(self):
        with self.assertRaisesRegex(ValueError, "align"):
            _qmrf_validation_table({"y":[1,2], "y_pred_cv":[1]}, "kfold")

    def test_interval_replicate_overlap(self):
        smiles = np.array(["C"*n + "O" for n in range(1,13)] + ["O"+"C"*n for n in range(1,13)])
        result = validation.prediction_interval_holdout_coverage(self.x, self.y, "Linear Regression", smiles=smiles)
        self.assertFalse(set(result["train_idx"] % 12) & set(result["test_idx"] % 12))

    def clean(self, **kwargs):
        return qc.run_input_data_quality_control(self.frame, "s", "y", **kwargs)["cleaned_df"]

    def test_qc_mixed_unit_replicates(self):
        self.frame = pd.DataFrame({"s":["CC"]*2, "y":[1,1000], "u":["M","nM"]})
        self.assertEqual(len(self.clean(unit_col="u", convert_units=False)), 2)

    def test_qc_missing_smiles(self):
        self.frame = pd.DataFrame({"s":[None,None], "y":[1,9]})
        self.assertEqual(self.clean().y.tolist(), [1,9])

    def test_qc_censored_replicate(self):
        self.frame = pd.DataFrame({"s":["CC"]*2, "y":["1","<9"]})
        self.assertEqual(self.clean(censored_policy="keep_boundary").y__censor.tolist(), ["","<"])

    def test_metrics_missing_schema(self):
        self.assertEqual(set(core.qspr_metrics(self.y,self.y)), set(core.qspr_metrics([1],[np.nan])))

    def test_metrics_rmse_overflow(self):
        with np.errstate(all="ignore"):
            result = core.qspr_metrics([1e200,2e200],[0,0])
        self.assertAlmostEqual(result["RMSE"]/1e200, np.sqrt(2.5))

    def test_qc_conversion_overflow(self):
        self.frame = pd.DataFrame({"s":["CC"], "y":[1e308], "u":["M"]})
        self.assertTrue(self.clean(unit_col="u", target_unit="nM").empty)

    def test_qc_unit_provenance(self):
        self.frame = pd.DataFrame({"s":["CC","CC"], "y":[1,2], "u":["","nM"]})
        cleaned = self.clean(unit_col="u", target_unit="nM")
        self.assertEqual(len(cleaned),2)
        self.assertTrue(pd.isna(cleaned.y__unit_after_qc.iloc[0]))

