
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from modules import prognostic_model_core as prog
from modules.qspr_core import qspr_train_analysis_model
from modules.rc2_prediction_policy import IpcRepresentation, voting_diagnostics


class Session(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class TestRC2Policy(unittest.TestCase):
    names = ["RDKit::Ipc@exact_v1", "RDKit::AvgIpc@exact_v1", "MolWt"]

    def test_transform_and_internal_selection(self):
        X = np.column_stack([np.expm1(np.arange(1., 13.)), np.ones(12), np.ones(12)])
        y = np.arange(1., 13.)
        raw = X.copy()
        for arm, width in (("log1p", 3), ("avg_only", 2), ("exclude", 1)):
            self.assertEqual(IpcRepresentation((0, 1), arm).fit_transform(X).shape[1], width)
        result = qspr_train_analysis_model(
            X, y, "ridge_regression", params={"ridge_alpha": 1e-8},
            descriptor_names=self.names, ipc_representation="auto", ipc_groups=np.arange(12),
        )
        self.assertEqual(result["ipc_representation"]["selected"], "log1p")
        self.assertEqual(len(result["ipc_representation"]["mean_fold_mse"]), 4)
        np.testing.assert_array_equal(X, raw)
        with self.assertRaisesRegex(ValueError, "three distinct"):
            qspr_train_analysis_model(X, y, "ridge_regression", descriptor_names=self.names,
                                      ipc_representation="auto", ipc_groups=[0] * 12)

    def test_prognostic_joblib_and_legacy_defaults(self):
        X = np.arange(1., 19.).reshape(6, 3)
        rows = pd.DataFrame({"SMILES": ["C", "CC", "CCC", "CO", "CN", "CCO"]})
        state = Session()
        with patch.object(prog, "st", SimpleNamespace(session_state=state)):
            trained = prog.qspr_prog_train_selected_model(
                rows, "SMILES", "y", X, X[:, 0], np.arange(6), range(6), self.names,
                "ridge_regression", ipc_representation="exclude", ad_mode="strict",
            )
            prog.qspr_prog_store_model_in_session(trained)
            package = prog.qspr_prog_make_save_package("y", "SMILES", self.names, "ridge_regression")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "package.joblib"
                joblib.dump(package, path)
                saved = joblib.load(path)
            prog.qspr_prog_load_saved_package_to_session(saved)
            np.testing.assert_allclose(state.prog_model.predict(X), trained["y_pred"])
            self.assertEqual(saved["desc_names"], self.names)
            self.assertEqual(state.prog_ipc_representation["selected"], "exclude")
            self.assertEqual(state.prog_ad_mode, "strict")
            legacy = Ridge().fit(X, X[:, 0])
            prog.qspr_prog_load_saved_package_to_session(
                dict(model=legacy, scaler=None, desc_names=self.names)
            )
            self.assertIsNone(state.prog_ipc_representation)
            self.assertEqual(state.prog_ad_mode, "warn")
            np.testing.assert_allclose(state.prog_model.predict(X), legacy.predict(X))

    def test_strict_coverage_and_warning(self):
        X = np.ones((5, 1))
        rows = pd.DataFrame({"label": list("abcde")})
        result = rows.iloc[:4].assign(
            test_prediction=[1, 2, 3, np.inf], **{"Voting member: ridge": [1, 2, 3, 4],
            "AD-статус": ["в AD", "вне AD", "не оценено", "в AD"]},
        ).rename(columns={"test_prediction": "Прогноз_y"})
        state = Session(prog_ad_mode="warn")
        with patch.object(prog, "st", SimpleNamespace(session_state=state)), \
             patch.object(prog, "qspr_prog_predict_from_matrix", return_value=(result, True)):
            warn, _ = prog.qspr_prog_predict_with_refusals(X, rows, "y", reasons=[""]*4+["missing"])
            self.assertEqual(warn.prediction_ad_warning.sum(), 2)
            self.assertEqual(warn.prediction_coverage.iloc[0], .6)
            state.prog_ad_mode = "strict"
            strict, _ = prog.qspr_prog_predict_with_refusals(X, rows, "y", reasons=[""]*4+["missing"])
        self.assertEqual(strict.prediction_coverage.iloc[0], .2)
        self.assertEqual(strict.prediction_refusal_reason.tolist(),
                         ["", "outside_applicability_domain", "applicability_domain_not_assessed",
                          "nonfinite_prediction", "missing"])
        self.assertTrue(strict["Voting member: ridge"].iloc[1:3].isna().all())

    def test_voting_members_use_preprocessed_inputs(self):
        X = np.arange(1., 19.).reshape(6, 3)
        model = Pipeline([("ipc", IpcRepresentation((0, 1), "exclude")),
                          ("model", VotingRegressor([("a", Ridge(1)), ("b", Ridge(20))],
                                                    weights=[1, 3]))]).fit(X, X[:, 0])
        result = voting_diagnostics(model, X)
        a, b = result["Voting member: a"], result["Voting member: b"]
        np.testing.assert_allclose(model.predict(X), (a + 3 * b) / 4)
        np.testing.assert_allclose(result["Voting member range"], abs(a - b))
        np.testing.assert_allclose(result["Voting member SD"], abs(a - b) / 2)
