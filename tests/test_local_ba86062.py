import ast
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from modules import data_quality_core, qspr_core


class MolecularJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "qspr_app.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        names = {"qspr_append_xtb_to_bundle", "qspr_make_xtb_bundle_from_dataframe",
                 "_qspr_descriptor_table_row_positions"}
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        scope = dict(globals(), t=lambda key, **kw: key)
        exec(compile(tree, str(path), "exec"), scope)
        cls.join = staticmethod(scope["qspr_append_xtb_to_bundle"])

    def setUp(self):
        data = pd.DataFrame({"s": ["CCO", "CC", "CCC"], "y": [1., 1., 1.],
                             "record_id": ["aa", "bb", "cc"], "source_index": [10, 20, 30]})
        self.base = qspr_core.qspr_calculate_molecular_descriptors(
            data, "s", "y", mode="rdkit_fast", allowed_rdkit_names=["MolWt", "MaxPartialCharge"])
        self.frame = pd.DataFrame({"row_position": [0, 1, 2], "source_index": [30, 10, 20],
                                   "SMILES": ["CCC", "CCO", "CC"], "y": [1., 1., 1.],
                                   "xtb_status": ["complete"] * 3, "xtb_energy": [-3., -1., -2.]})

    def test_reordered_sources_with_identical_targets(self):
        result = self.join(self.base, self.frame, "y")
        np.testing.assert_equal(result["df_desc"].xtb_energy.to_numpy(), [-1., -2., -3.])
        with self.assertRaisesRegex(ValueError, "structures disagree"):
            self.join(self.base, self.frame.assign(SMILES="CC"), "y")

    def test_conflicting_targets(self):
        for policy in ("left", "inner"):
            with self.assertRaisesRegex(ValueError, "target values disagree"):
                self.join(self.base, self.frame.assign(y=[1., 2., 1.]), "y", policy)

    def test_holdout_cannot_change_training_imputation(self):
        for value in (-5., -100.):
            frame = self.frame.iloc[:2].assign(xtb_energy=[value, -1.])
            result = self.join(self.base, frame, "y", "left")
            train = result["X_all"][:2, -1:]
            self.assertTrue(np.isnan(train[1, 0]))
            self.assertEqual(SimpleImputer(strategy="median").fit_transform(train)[1, 0], -1.)

    def test_left_join_counts_only_matches(self):
        for count, frame in [(2, self.frame.iloc[:2]), (0, self.frame.assign(source_index=[4, 5, 6]))]:
            result = self.join(self.base, frame, "y", "left")
            report = result["report"]
            self.assertEqual(report["rows_after_xtb_join"], 3)
            self.assertEqual(report["rows_after_xtb_inner_join"], count)
            self.assertEqual(report["rows_lost_by_xtb_inner_join"], 3 - count)
            self.assertEqual(np.isfinite(result["X_all"][:, -1]).sum(), count)

    def test_record_ids_follow_inner_join(self):
        result = self.join(self.base, self.frame.iloc[:2], "y")
        self.assertEqual(result["record_ids"], ["aa", "cc"])
        self.assertEqual(result["source_indices"], [10, 30])
        self.assertEqual(result["valid_indices"], [0, 2])

    def test_charge_diagnostics_follow_inner_join(self):
        result = self.join(self.base, self.frame.iloc[:2], "y")
        pd.testing.assert_frame_equal(result["rdkit_charge_diagnostics"],
                                      self.base["rdkit_charge_diagnostics"].iloc[[0, 2]].reset_index(drop=True))


class LocalModelTests(unittest.TestCase):
    def test_r2_is_scale_invariant(self):
        y = np.arange(5.)
        for factor in (1., 1e-170, 1e160):
            with np.errstate(all="ignore"):
                metrics = qspr_core.qspr_metrics(y * factor, (y + 1) * factor)
            self.assertAlmostEqual(metrics["R2"], .5)

    def test_duplicate_consensus_member_rejected(self):
        x = np.arange(5.)[:, None]
        models = {k: (DummyRegressor(strategy="constant", constant=v).fit(x, x.ravel()), None)
                  for k, v in [("a", 1.), ("b", 7.)]}
        self.assertEqual(qspr_core.qspr_consensus_predictions(models, x[:1]).Consensus_mean[0], 4.)
        with self.assertRaisesRegex(ValueError, "unique"):
            qspr_core.qspr_consensus_predictions(models, x[:1], model_names=["a", "b", "a"])

    def test_identically_named_models_can_be_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "prognostic_models"
            folder.mkdir()
            for name, values in [("A", [2., 5.]), ("B", [20., 50.])]:
                model = LinearRegression().fit([[0.], [1.]], values)
                joblib.dump(dict(model=model, scaler=None, model_name="LinearRegression",
                                 descriptor_source="molecular_calculated", target_col="y",
                                 desc_names=["NumHDonors"]), folder / f"model_prognostic_{name}.pkl")
            script = f"""
from modules import prognostic_model_core as p
from unittest.mock import patch
p.st.session_state.prediction_uncertainty_enabled = False
with patch.object(p.os, 'getcwd', return_value={tmp!r}):
    p.qspr_show_prediction_capability_tool()
"""
            app = AppTest.from_string(script, default_timeout=80).run()
            app.text_area[0].set_value("CCO")
            app.button(key="prediction_capability_run").click().run()
            for name, expected in [("A", 5.), ("B", 50.), ("A", 5.)]:
                app.run()
                selector = app.selectbox(key="prediction_capability_selected_model")
                self.assertEqual(len(selector.options), len(set(selector.options)))
                key = "1::" + str((folder / f"model_prognostic_{name}.pkl").resolve())
                selector.set_value(key).run()
                app.button(key="prediction_capability_launch_prediction").click().run()
                self.assertFalse(app.error or app.exception)
                self.assertAlmostEqual(app.dataframe[-1].value["Прогноз_y"].iloc[0], expected)
