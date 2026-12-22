import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from modules import chemical_diversity_core as diversity
from modules import descriptor_mechanism_core as mechanism
from modules import qspr_core as core
from modules import saod2_core as saod
from modules import spectra_core as spectra


class ScientificDiagnosticsRepairs(unittest.TestCase):
    def test_raw_equation_reproduces_fitted_prediction_across_scaler_options(self):
        base = np.arange(4.).reshape(-1, 1)
        y = 7 + 3 * base.ravel()
        for scaler, transform in [
            (StandardScaler(with_mean=False), base),
            (StandardScaler(with_std=False), base),
            (RobustScaler(), base),
            (RobustScaler(with_centering=False), base),
            (StandardScaler(), base * 1e-13),
        ]:
            with self.subTest(scaler=scaler, step=transform[1, 0]):
                model = Pipeline([("scale", scaler), ("model", LinearRegression())]).fit(transform, y)
                result = mechanism.raw_scale_linear_equation(model, None, np.array(["x"]))
                intercept = float(result["equation"].split(" = ", 1)[1].split()[0])
                coefficient = result["coefficient_table"].loc[0, "raw_coefficient"]
                np.testing.assert_allclose(intercept + transform.ravel() * coefficient, model.predict(transform))

    def test_numpy_feature_names_keep_observed_range(self):
        base = np.arange(4.).reshape(-1, 1)
        self.assertTrue(mechanism.mechanism_observed_range(
            np.c_[base, base], np.array(["a", "b"]), "a",
        ).startswith("0 .. 3"))

    def test_spectral_svd_imputes_from_the_training_partition(self):
        x = pd.DataFrame({"a": [1., 2., 3., 1e9], "b": [2., np.nan, 4., 1e9], "other": [0, 1, 2, 3]})
        pipeline = core.qspr_make_model_pipeline(
            LinearRegression(), spectral_svd_columns=["a", "b"], spectral_svd_components=1,
        ).fit(x.iloc[:3], [0., 1., 2.])
        branch = pipeline.named_steps["spectral_projection"].named_transformers_["spectral_svd"]
        np.testing.assert_array_equal(branch.named_steps["imputer"].statistics_, [2., 3.])
        self.assertTrue(np.isfinite(pipeline.predict(x.iloc[3:])).all())
        np.testing.assert_array_equal(branch.named_steps["imputer"].statistics_, [2., 3.])

    def test_spectrum_and_pca_preserve_physical_or_row_identity(self):
        peaks = spectra.spectra_mona_parse_peak_string("-31:100 0:20 45:15")
        self.assertEqual(peaks.values.tolist(), [[45., 15.]])
        frame = pd.DataFrame({"x": np.arange(5), "z": [1, 3, 7, 13, 21]}, index=[51, 71, 98, 104, 123])
        sampled = diversity._descriptor_space_diagnostics(frame, max_rows=3)["pca_coordinates"]
        self.assertEqual(sampled.index.tolist(), frame.sample(3, random_state=42).index.tolist())

    def test_saod_counts_unscored_injections_and_rejects_duplicate_scores(self):
        status = saod.SAOD_STATUS_PRIORITY_REVIEW
        evaluated = pd.DataFrame({"compound_id": ["a"], "final_status": [status]})
        labels = pd.DataFrame({"compound_id": ["a", "b"]})
        metrics = saod.saod2_evaluate_artificial_error_detection(evaluated, labels).iloc[0]
        self.assertEqual((metrics["tp"], metrics["fn"], metrics["sensitivity"]), (1, 1, .5))
        self.assertEqual(metrics["unevaluated_injected_compounds"], 1)
        self.assertEqual(metrics["injected_coverage"], .5)
        empty = saod.saod2_evaluate_artificial_error_detection(pd.DataFrame(), labels).iloc[0]
        self.assertEqual((empty["fn"], empty["injected_coverage"]), (2, 0))
        with self.assertRaisesRegex(ValueError, "one scored row"):
            saod.saod2_evaluate_artificial_error_detection(pd.concat([evaluated, evaluated]), labels)
