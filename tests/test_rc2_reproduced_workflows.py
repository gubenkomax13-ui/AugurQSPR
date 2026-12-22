import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

from modules import data_quality_core as quality
from modules import descriptor_bank_core as bank
from modules import error_analysis_core as errors
from modules import prediction_uncertainty as uncertainty
from modules import qspr_core as core
from modules import validation_extensions_core as validation


class FixedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, value=3.0, reject_fit=False, single=False):
        self.value = value
        self.reject_fit = reject_fit
        self.single = single

    def fit(self, X, y):
        if self.reject_fit:
            raise ValueError("Controlled failure")
        return self

    def predict(self, X):
        return np.full(1 if self.single else len(X), self.value)


class ScientificResults(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(12.).reshape(-1, 1)
        self.y = self.X.ravel()

    def test_quality_conversion_and_replicate_identity(self):
        def clean(structures, targets, units=None, **options):
            data = {"SMILES": structures, "activity": targets}
            if units is not None:
                data["units"] = units
            return quality.run_input_data_quality_control(
                pd.DataFrame(data), "SMILES", "activity",
                unit_col="units" if units is not None else None, **options,
            )

        overflow = clean(["O"], ["1e308"], ["M"], target_unit="pM")
        self.assertTrue(overflow["cleaned_df"].empty)
        self.assertIn("nonfinite_unit_conversion", overflow["audit_df"].to_string())
        for result in (
            clean(["O", "O"], [1, 1000], ["M", "mM"], convert_units=False),
            clean([None, None], [1, 9]),
            clean(["C", "C"], [1, "<9"], censored_policy="keep"),
        ):
            self.assertEqual(len(result["cleaned_df"]), 2)

    def test_calibration_rank_and_unavailable_finite_interval(self):
        self.assertEqual(uncertainty.uncertainty_conformal_quantile(np.arange(1, 10), .3), 7)
        result = uncertainty.uncertainty_conformal_interval([10], [1, 2], .05)
        self.assertEqual(result["calibration_status"], "insufficient_calibration_size")
        self.assertEqual(result["radius"], np.inf)

    def test_validation_checks_dimensions_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            validation.prediction_interval_holdout_coverage(
                self.X, self.y, "linear_regression", smiles=["C"] * 11,
            )
        with self.assertRaisesRegex(ValueError, "observations"):
            validation.fixed_holdout_permutation_test(
                LinearRegression(), {}, self.X, self.y, np.repeat(np.arange(4), 3),
                self.X[:3], [1.], n_permutations=1,
            )
        _, _, summary = core.qspr_evaluate_descriptor_fold(
            self.X, self.y, [0, 1], [2, 3], [""] * 12, lambda _: FixedRegressor(single=True),
        )
        self.assertEqual(summary["coverage"], 0)
        repeated = validation.repeated_kfold_validation(
            self.X[:4], self.y[:4], "linear_regression", k=4, n_repeats=1,
        )
        self.assertTrue(np.isnan(repeated["summary_table"].set_index("metric").at["R2", "std"]))

    def test_empty_structures_and_invalid_bootstrap(self):
        self.assertIsNone(uncertainty.uncertainty_similarity_ad([""], [""]))
        self.assertTrue(validation.murcko_scaffold_labels([""])[0].startswith("invalid"))
        bad = uncertainty.uncertainty_bootstrap_query(
            FixedRegressor(np.inf), None, self.X, self.y, self.X[:1], n_bootstrap=3,
        )
        self.assertEqual((bad["successful"], bad["failed"]), (0, 3))

    def test_failed_oof_does_not_fall_back_to_equal_weights(self):
        model = LinearRegression().fit(self.X, self.y)
        result = uncertainty.uncertainty_full_analysis(
            model, None, self.X, self.y, self.X[:1],
            model_entries={"a": {"model": FixedRegressor(reject_fit=True)}}, cv=3, n_bootstrap=3,
        )
        self.assertEqual(result["consensus_status"], "no_validated_consensus_prediction")
        self.assertTrue(result["table"]["consensus_mean"].isna().all())
        absent = [np.nan]
        reliability = uncertainty.uncertainty_reliability(
            [1, 2], [0, 0], np.nan, absent, absent, absent, absent, absent, absent,
        )
        self.assertEqual(reliability["status"].tolist(), ["not_assessed"])

    def test_target_join_metrics_and_error_summary(self):
        source = pd.DataFrame({"SMILES": ["C", "CC"], "y": [1, 2]})
        with self.assertRaisesRegex(ValueError, "identifiers"):
            bank.descriptor_bank_attach_target(source.iloc[[1]][["SMILES"]], source, "y")
        self.assertTrue(core.qspr_rename_duplicate_columns(
            pd.DataFrame([[1, 2, 3]], columns=["x", "x", "x__duplicate_2"]),
        ).columns.is_unique)
        with self.assertRaisesRegex(ValueError, "scalar"):
            core.qspr_metrics([[1, 2], [3, 4]], [1, 2, 3, 4])
        self.assertTrue(np.isclose(core.qspr_metrics([1, 2], [1e155] * 2)["RMSE"], 1e155))
        self.assertAlmostEqual(core.qspr_metrics(self.y * 1e-8, self.y * 1e-8)["CCC"], 1)
        self.assertEqual(set(core.qspr_metrics([1, 2], [1, 2])),
                         set(core.qspr_metrics([1, 2], [np.nan, np.nan])))
        table = pd.DataFrame({"row_position": [0], "error": [np.nan]})
        self.assertTrue(errors.error_analysis_group_summary(
            table, pd.DataFrame({"row_position": [0]}),
        )[0].empty)
        with self.assertRaises(pd.errors.MergeError):
            errors.error_analysis_group_summary(table, pd.DataFrame({"row_position": [0, 0]}))
