"""Local algorithm regressions reproduced at 07547b5."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from modules import descriptor_importance_core as imp
from modules import prediction_uncertainty as u
from modules import qspr_core as core
from modules import validation_extensions_core as v


class InvalidRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), np.nan)


class LocalAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(24.).reshape(-1, 1)
        self.y = self.x[:, 0] + 1
        self.model = LinearRegression().fit(self.x, self.y)

    def full(self, **kwargs):
        return u.uncertainty_full_analysis(self.model, None, self.x, self.y, self.x[5:7],
                                           cv=4, n_bootstrap=8, random_state=42, **kwargs)

    def test_aud124_imputation(self):
        frame = pd.DataFrame({"a": self.y, "b": self.y**2, "y": self.y})
        frame.loc[5, "a"] = np.nan
        self.x = core.qspr_prepare_custom_descriptors_from_file(frame, "y", ["a", "b"])["X_all"]
        self.model = core.qspr_train_analysis_model(self.x, self.y, "Linear Regression")["model"]
        result = self.full()
        np.testing.assert_allclose(result["point_prediction"], self.model.predict(self.x[5:7]))
        self.assertTrue(np.isfinite(result["oof_prediction"]).all())
        self.assertTrue(np.isnan(self.x[5, 0]))

    def test_aud125_multioutput(self):
        with self.assertRaises(ValueError):
            v.repeated_kfold_validation(self.x, self.y.reshape(12, 2), "Linear Regression")

    def test_aud126_width(self):
        with self.assertRaises(ValueError):
            u.uncertainty_range_ad([[0, 0], [1, 1]], [[.5]])

    def test_aud127_units(self):
        for k in (1, 1e-14):
            result = u.uncertainty_range_ad([[0], [k]], [[1.02*k], [1.1*k]])
            self.assertEqual(result["inside"].tolist(), [True, False])

    def test_aud128_query_alignment(self):
        with self.assertRaisesRegex(ValueError, "query_smiles"):
            self.full(train_smiles=["CC"]*24, query_smiles=["CC"])

    def test_aud129_train_alignment(self):
        with self.assertRaisesRegex(ValueError, "train_smiles"):
            self.full(train_smiles=["CC"], query_smiles=["CC", "CC"])

    def test_aud130_no_fold_scores(self):
        result = v.repeated_kfold_validation(self.x[:6], self.y[:6], "Linear Regression", k=6, n_repeats=2)
        self.assertTrue(np.isnan(result["summary_table"].set_index("metric").loc["R2", "std"]))

    def test_aud131_loo(self):
        result = core.qspr_loo_validation(self.x, self.y, "Linear Regression", scale=False)
        self.assertEqual(result["preprocessing_pipeline"], "imputer -> model")

    def test_aud132_name_collision(self):
        entries = {name: {"model": DummyRegressor(strategy="constant", constant=i).fit(self.x, self.y)}
                   for i, name in enumerate(["A B", "A\nB", "A B_2"])}
        columns = self.full(model_entries=entries)["table"].filter(like="prediction_")
        self.assertEqual(columns.iloc[0].tolist(), [0, 1, 2])

    def test_aud133_gpr_passthrough(self):
        model = Pipeline([("scale", "passthrough"), ("gpr", GaussianProcessRegressor())]).fit(self.x, self.y)
        np.testing.assert_allclose(u.uncertainty_gpr_std(model, self.x[:2]),
                                   model.predict(self.x[:2], return_std=True)[1])

    def test_aud134_insufficient_calibration(self):
        result = self.full(alpha=.001)
        self.assertEqual(result["table"]["reliability_status"].tolist(), ["not_assessed"]*2)
        self.assertTrue(np.isinf(result["conformal"]["radius"]))

    def test_importance_numpy_names(self):
        model = LinearRegression().fit(np.c_[self.x, self.x], self.y)
        self.assertEqual(set(imp.descriptor_coefficient_importance(model, np.array(["a","b"]))["descriptor"]), {"a","b"})

    def test_interval_metadata_alignment(self):
        with self.assertRaises(ValueError):
            v.prediction_interval_holdout_coverage(self.x, self.y, "Linear Regression", smiles=["CC"]*23)

    def test_bootstrap_nonfinite(self):
        result = u.uncertainty_bootstrap_query(InvalidRegressor(), None, self.x, self.y, self.x[:2], n_bootstrap=8)
        self.assertEqual((result["successful"], result["failed"]), (0, 8))

    def test_reliability_nan(self):
        for flags in ([True], [np.nan]):
            result = u.uncertainty_reliability(self.y, self.y, np.nan, *([[np.nan]]*4), flags, flags)
            self.assertEqual(result["status"].tolist(), ["not_assessed"])
            self.assertTrue(np.isnan(result["score"][0]))
