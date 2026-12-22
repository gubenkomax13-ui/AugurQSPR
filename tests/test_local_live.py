import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from modules import prognostic_model_core as prediction
from modules import qspr_core as core


class LocalLiveTests(unittest.TestCase):
    def test_training_leverage_is_projector_diagonal(self):
        x = np.arange(10.0)
        matrix = np.c_[x, x, 3*x, x**2]
        design = np.c_[np.ones(len(x)), matrix]
        result = prediction.qspr_prog_calculate_leverage_ad(matrix)
        np.testing.assert_allclose(result["leverage"], np.diag(design @ np.linalg.pinv(design)))
        self.assertLessEqual(result["leverage"].max(), 1.0 + 1e-12)

    def test_saved_threshold_uses_matrix_rank(self):
        x = np.arange(20.)
        matrix = np.c_[x, 5*x + 3, -x, np.ones_like(x)]
        saved = prediction.qspr_prog_build_ad_profile(X_train_scaled=matrix)["leverage"]
        self.assertEqual(saved["rank"], 2)
        self.assertAlmostEqual(saved["threshold"], .3)

    def xtb_rows(self, index):
        data = pd.DataFrame({"smiles": ["CCO", "CC"]}, index=index)
        with patch.object(core, "qspr_calc_xtb_descriptors_single",
                          return_value={"xtb_status": "complete", "xtb_energy_hartree": -5.}):
            return core.qspr_calc_xtb_descriptors_dataframe(data, "smiles")[0]

    def test_xtb_text_source_index(self):
        rows = self.xtb_rows(["cmp1", "cmp2"])
        self.assertEqual(rows.source_index.tolist(), ["cmp1", "cmp2"])
        self.assertEqual(rows.row_position.tolist(), [0, 1])

    def test_xtb_duplicate_index_keeps_distinct_positions(self):
        rows = self.xtb_rows([7, 7])
        self.assertEqual(rows.source_index.tolist(), [7, 7])
        self.assertEqual(rows.row_position.tolist(), [0, 1])

    def test_legacy_xtb_offer(self):
        card = {"descriptor_source": "xtb_quantum_descriptors", "desc_names": ["xtb_energy_hartree"]}
        self.assertFalse(prediction.qspr_prog_smiles_runnable_for_card(card)[0])
        card["desc_names"] = ["xtb_energy_hartree@" + core.XTB_GEOMETRY_VERSION]
        self.assertTrue(prediction.qspr_prog_smiles_runnable_for_card(card)[0])

    def test_fragment_table_counts(self):
        patterns = dict(core._fallback_fragment_functions())
        count = patterns["fr_unbrch_alkane"]
        self.assertEqual([count(core.Chem.MolFromSmiles(s)) for s in ("CCO", "CCCC", "CCCCC")], [0, 1, 2])

    def test_capability_launch_on_rerun_with_legacy_rdkit_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "prognostic_models"
            folder.mkdir()
            model = LinearRegression().fit([[0., 1.], [1., 2.], [2., 1.]], [1., 3., 5.])
            joblib.dump(dict(model=model, scaler=None, model_name="LinearRegression",
                             descriptor_source="molecular_calculated", target_col="y",
                             desc_names=["fr_unbrch_alkane", "NumHDonors"]),
                        folder / "model_prognostic_test.pkl")
            script = f"""
from modules import prognostic_model_core as p
from unittest.mock import patch
p.st.session_state.prediction_uncertainty_enabled = False
with patch.object(p.os, "getcwd", return_value={tmp!r}):
    p.qspr_show_prediction_capability_tool()
"""
            app = AppTest.from_string(script, default_timeout=60).run()
            app.text_area[0].set_value("CCCC")
            app.button(key="prediction_capability_run").click().run()
            app.button(key="prediction_capability_launch_prediction").click().run()
            self.assertFalse(app.exception or app.error)
            self.assertAlmostEqual(app.dataframe[-1].value["Прогноз_y"].iloc[0], 3.)
            app.text_area[0].set_value("CCO").run()
            self.assertEqual(len(app.dataframe), 0)

    def test_symbolic_cache_is_fit_local(self):
        model = core.QSPRSymbolicRegressor(population_size=20, generations=3, random_state=42)
        x = np.arange(20.).reshape(-1, 1)
        first = model.fit(x, x.ravel()).predict(x)
        second = model.fit(x, x.ravel() + 100.).predict(x)
        np.testing.assert_allclose(second, first + 100.)
