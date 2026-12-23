import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from streamlit.testing.v1 import AppTest

from modules import data_quality_core, qspr_core, prediction_uncertainty as uncertainty


class LocalAuditTests(unittest.TestCase):
    def calculate(self, target):
        data = pd.DataFrame({"s": ["CC", "O"], target: [123., 456.]})
        output = {"xtb_status": "complete", "xtb_energy_hartree": -5., "xtb_gradient_norm": .03}
        with patch.object(qspr_core, "qspr_calc_xtb_descriptors_single", return_value=output):
            return qspr_core.qspr_calc_xtb_descriptors_dataframe(data, "s", target)

    def test_xtb_prefixed_target_preserved(self):
        table, report = self.calculate("xtb_reference")
        self.assertEqual(table.xtb_reference.tolist(), [123., 456.])
        self.assertEqual(report["descriptor_cols"], ["xtb_energy_hartree@bohr_v1"])

    def test_xtb_output_collision_rejected(self):
        for name in ("xtb_energy_hartree", "xtb_gradient_norm", "xtb_energy_hartree@bohr_v1"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "conflicts with xTB"):
                self.calculate(name)

    def test_xtb_bundle_excludes_target(self):
        path = Path(__file__).resolve().parents[1] / "qspr_app.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        names = {"qspr_make_xtb_bundle_from_dataframe", "_qspr_descriptor_table_row_positions"}
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        scope = dict(globals(), t=lambda key, **kw: key)
        exec(compile(tree, str(path), "exec"), scope)
        frame, _ = self.calculate("y")
        bundle = scope["qspr_make_xtb_bundle_from_dataframe"](
            frame.rename(columns={"y": "xtb_reference"}), "xtb_reference")
        np.testing.assert_array_equal(bundle["y_all"], [123., 456.])
        self.assertEqual(bundle["desc_names"], ["xtb_energy_hartree@bohr_v1"])

    def test_decimal_quantile_rank(self):
        for alpha, n, rank in [(.18, 149, 123), (.42, 49, 29), (.43, 99, 57), (.44, 24, 14),
                               (.179999, 149, 124)]:
            with self.subTest(alpha=alpha):
                self.assertEqual(uncertainty.uncertainty_conformal_quantile(
                    np.arange(1, n + 1), alpha), rank)

    def test_failed_cv_member_excluded_from_consensus_statistics(self):
        x = np.arange(12.)[:, None]
        y = x.ravel()
        primary = LinearRegression().fit(x, y)
        other = KNeighborsRegressor(n_neighbors=12).fit(x, y)
        result = uncertainty.uncertainty_full_analysis(
            primary, None, x, y, x[:1], cv=3, n_bootstrap=4,
            model_entries={"a": {"model": primary}, "b": {"model": other}})
        self.assertEqual(result["consensus_weights"]["b"], 0.)
        consensus = result["consensus"]
        self.assertEqual(consensus["names"], ["a"])
        self.assertTrue(np.isnan(consensus["std"][0]))
        for key in ["minimum", "maximum", "median"]:
            np.testing.assert_allclose(consensus[key], consensus["mean"])

    def test_leverage_length_checked_before_fit(self):
        x = np.arange(12.)[:, None]
        for leverage in ([.1], [.1, .2, .3], [[.1, .2]]):
            with self.subTest(leverage=leverage), self.assertRaisesRegex(ValueError, "leverage"):
                uncertainty.uncertainty_full_analysis(
                    LinearRegression(), None, x, x.ravel(), x[:2],
                    leverage=leverage, leverage_threshold=.5)

    def test_session_model_launch_without_package_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = f"""
from unittest.mock import patch
from sklearn.linear_model import LinearRegression
from modules import prognostic_model_core as p
if "prog_model" not in p.st.session_state:
    model = LinearRegression().fit([[0.], [1.]], [2., 5.])
    p.qspr_prog_load_saved_package_to_session(dict(
        model=model, scaler=None, model_name="LinearRegression", target_col="y",
        descriptor_source="molecular_calculated", desc_names=["NumHDonors"]))
p.st.session_state.prediction_uncertainty_enabled = False
with patch.object(p.os, "getcwd", return_value={tmp!r}):
    p.qspr_show_prediction_capability_tool()
"""
            app = AppTest.from_string(script, default_timeout=60).run()
            app.text_area[0].set_value("CCO")
            app.button(key="prediction_capability_run").click().run()
            app.button(key="prediction_capability_launch_prediction").click().run()
            self.assertFalse(app.exception or app.error)
            self.assertAlmostEqual(app.dataframe[-1].value["Прогноз_y"].iloc[0], 5.)
