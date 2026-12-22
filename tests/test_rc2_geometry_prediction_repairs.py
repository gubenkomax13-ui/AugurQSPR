import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from modules import dscribe_descriptor_core as dscribe
from modules import morfeus_descriptor_core as morfeus
from modules import prognostic_model_core as prediction
from modules import qspr_core as core


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class GeometryPredictionRepairs(unittest.TestCase):
    def test_adapter_aligns_rows_preserves_successes_and_uses_the_profile(self):
        new = pd.DataFrame({"SMILES": ["C", "CCC"]})
        profiles = {
            "dscribe": {"random_seed": 42, "optimize": False, "max_atoms": 25, "calc_coulomb": True},
            "morfeus": {"random_seed": 42, "optimize": False, "calc_sasa": True,
                        "calc_dispersion": False, "calc_xtb": False},
        }
        for source in profiles:
            name = f"{source}_test"
            generator = f"calculate_{source}_descriptors_for_dataframe"
            state = State(prog_descriptor_schema={"geometry_settings": profiles})
            answers = pd.DataFrame({"row_index": [1, 0], f"{source}_status": ["ok", "ok"], name: [30., 10.]})
            with (patch.object(prediction, "st", SimpleNamespace(session_state=state)),
                  patch.object(prediction, generator, return_value=answers) as compute):
                _, x, _ = prediction.qspr_prog_calculate_descriptors_for_smiles_by_model_source(
                    new, "SMILES", [name], source, "", {},
                )
                self.assertEqual(x[name].tolist(), [10., 30.])
                for key, value in profiles[source].items():
                    self.assertEqual(compute.call_args.kwargs[key], value)
                answers.loc[1, f"{source}_status"] = "error"
                data, x, _ = prediction.qspr_prog_calculate_descriptors_for_smiles_by_model_source(
                    new, "SMILES", [name], source, "", {},
                )
                np.testing.assert_allclose(x[name], [np.nan, 30.], equal_nan=True)
                self.assertEqual(data["prediction_refusal_reason"].tolist(), [f"{source}:error", ""])
                state["prog_descriptor_schema"] = {}
                with self.assertRaisesRegex(ValueError, "no verified"):
                    prediction.qspr_prog_calculate_descriptors_for_smiles_by_model_source(
                        new, "SMILES", [name], source, "", {},
                    )

    def test_prediction_disallows_no_evidence_or_wrong_model_output_shape(self):
        X = np.array([[1., 2.], [2., 5.], [3., 7.], [4., 9.]])
        model = core.qspr_make_model_pipeline(LinearRegression()).fit(X, [1., 2., 3., 4.])
        state = State(prog_model=model, prog_scaler=None, prog_desc_names=["a", "b"], prog_ad_mode="warn")
        with patch.object(prediction, "st", SimpleNamespace(session_state=state)):
            result, _ = prediction.qspr_prog_predict_with_refusals(
                [[np.nan, np.nan]], pd.DataFrame({"SMILES": ["O"]}), "y",
            )
            self.assertEqual(result["prediction_refusal_reason"].tolist(), ["all_required_descriptors_unavailable"])
            state["prog_model"] = SimpleNamespace(n_features_in_=2, predict=lambda X: [[3., 9.]])
            with self.assertRaisesRegex(ValueError, "one scalar prediction"):
                prediction.qspr_prog_predict_with_refusals(
                    [[1., 2.], [2., 3.]], pd.DataFrame({"SMILES": ["C", "CC"]}), "y",
                )

    def test_real_uff_nonconvergence_is_visible_in_both_adapters(self):
        for create in (dscribe.dscribe_smiles_to_rdkit_3d, morfeus.morfeus_smiles_to_rdkit_3d):
            mol, status, _ = create("CCO", max_uff_iters=0)
            self.assertIsNotNone(mol)
            self.assertEqual(status, "uff_not_converged")

    def test_dscribe_rejects_malformed_spectrum_and_empty_system(self):
        for values in ([[1., 2.], [9., 8.]], [3.], [1., np.inf, np.nan]):
            output = dscribe.calculate_dscribe_coulomb_descriptors_for_atoms(
                [8], max_atoms=3, calculator=SimpleNamespace(create=lambda atoms: values),
            )
            self.assertTrue(output["dscribe_coulomb_status"].startswith("error"))
            self.assertTrue(np.isnan(output["dscribe_coulomb_eig_001"]))
        empty = dscribe.calculate_dscribe_coulomb_descriptors_for_atoms([], max_atoms=2)
        self.assertEqual(empty["dscribe_coulomb_status"], "empty_atomic_system")
        valid = dscribe.calculate_dscribe_coulomb_descriptors_for_atoms(
            [8], max_atoms=3, calculator=SimpleNamespace(create=lambda atoms: [3., 0., 0.]),
        )
        self.assertEqual(valid["dscribe_coulomb_status"], "ok")

    def test_feature_discovery_excludes_nonfinite_only_columns(self):
        for source, available in [
            ("dscribe", dscribe.dscribe_get_numeric_descriptor_columns),
            ("morfeus", morfeus.morfeus_get_numeric_descriptor_columns),
        ]:
            columns = pd.DataFrame({f"{source}_feature": [1., 2.],
                                    f"{source}_bad": [np.inf, np.inf]})
            self.assertEqual(available(columns), [f"{source}_feature"])

    def test_feature_discovery_excludes_run_metadata_and_infinity_only(self):
        for source, available in [
            ("dscribe", dscribe.dscribe_get_numeric_descriptor_columns),
            ("morfeus", morfeus.morfeus_get_numeric_descriptor_columns),
        ]:
            columns = pd.DataFrame({f"{source}_feature": [1., 2.],
                                    f"{source}_optimize_3d_setting": [True, False],
                                    f"{source}_bad": [np.inf, np.inf]})
            self.assertEqual(available(columns), [f"{source}_feature"])

    def test_morfeus_reports_partial_calculations_and_never_shifts_targets(self):
        with self.assertRaisesRegex(ValueError, "coordinate per atom"):
            morfeus.morfeus_calculate_basic_geometry_descriptors([6, 8], [[0,0,0], [1,0,0], [100,0,0]])
        stand_in = SimpleNamespace(area=np.nan, volume=np.inf, atom_areas={1: 2., 2: np.nan})
        with patch.dict(sys.modules, {"morfeus": SimpleNamespace(SASA=lambda *args: stand_in)}):
            sasa = morfeus.morfeus_calculate_sasa_descriptors([6, 8], [[0, 0, 0], [1, 0, 0]])
        self.assertEqual(sasa["morfeus_sasa_status"], "partial")
        self.assertTrue(np.isnan(sasa["morfeus_sasa_atom_area_mean"]))
        with patch.object(morfeus, "morfeus_calculate_sasa_descriptors",
                          return_value={"morfeus_sasa_status": "error: controlled"}):
            row = morfeus.calculate_morfeus_descriptors_for_smiles("CCO", optimize=False, calc_dispersion=False)
        self.assertEqual(row["morfeus_status"], "partial")
        frame = pd.DataFrame({"morfeus_geom_radius_gyration": [1., np.nan, 100.]}, index=[44, 91, 92])
        bundle = morfeus.morfeus_make_descriptor_bundle(frame, pd.Series([20., 10., 30.], index=[91, 44, 92]), "y")
        np.testing.assert_array_equal(bundle["y_all"], [10., 20., 30.])
        np.testing.assert_allclose(bundle["X_all"].ravel(), [1., np.nan, 100.], equal_nan=True)
