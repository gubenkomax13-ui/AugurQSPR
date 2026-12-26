import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from modules import prognostic_model_core as prediction
from modules import qspr_core as core
from modules import rc2_prediction_policy as ipc
from modules import spectra_core as spectrum


class Session(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class AssemblySchemaRepairs(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({"SMILES": ["C", "CC", "CCC"], "y": [1., 5., 9.],
                                  "record_id": ["a", "b", "c"]})

    def spectral(self, fields, data=None, **options):
        return core.qspr_build_descriptor_matrix_from_sources(
            self.data if data is None else data, "y",
            use_molecular=options.pop("use_molecular", False),
            use_spectral=True, spectral_desc_df=pd.DataFrame(fields), **options,
        )

    def test_versioned_cohort_projection_and_missing_spectra_excluded(self):
        data = self.spectral({
            "row_position": [0, 1], "IR_GRID_550@closed_v1": [np.nan, .2],
            "IR_SVD_1@closed_v1": [100, 200], "SPEC_Mass_SVD_1": [7, 9],
        })
        self.assertEqual(data["desc_names"], ["SPEC_IR_GRID_550@closed_v1"])
        self.assertEqual(data["valid_indices"], [1])
        self.assertEqual(data["match_info"]["record_id"].tolist(), ["b"])
        np.testing.assert_array_equal(data["y_all"], [5.])

    def test_prefixed_spectral_metadata_remains_outside_feature_matrix(self):
        fields = {
            "row_index": [0, 2], "IR_GRID_550": [.1, .3], "Mass_GRID_1": [.2, .4],
            "IR_row_position": [0, 2], "IR_source_row": [0, 2],
            "Mass_row_position": [0, 2], "Mass_source_row": [0, 2],
            "IR_record_id": ["a", "c"], "Mass_record_id": ["a", "c"],
            "SPEC_IR_source_index": [0, 2], "IR_custom_feature": [7, 8],
            "IR_spectrum_id": ["i1", "i3"], "Mass_spectrum_id": ["m1", "m3"],
        }
        result = self.spectral(fields)
        self.assertEqual(result["desc_names"], ["SPEC_IR_GRID_550", "SPEC_Mass_GRID_1", "SPEC_IR_custom_feature"])
        self.assertEqual(result["valid_indices"], [0, 2])
        np.testing.assert_allclose(result["X_all"], [[.1, .2, 7], [.3, .4, 8]])
        self.assertEqual(result["match_info"]["IR_spectrum_id"].tolist(), ["i1", "i3"])
        self.assertEqual(result["match_info"]["Mass_source_row"].tolist(), [0, 2])

    def test_reject_malformed_rows_and_identity_conflicts(self):
        for positions in ([-1], [1.9], [3], [0, 0]):
            with self.assertRaisesRegex(ValueError, "row"):
                self.spectral({"row_position": positions, "IR_GRID_550": [10] * len(positions)})
        with self.assertRaisesRegex(ValueError, "record_id conflicts"):
            self.spectral({"row_position": [0], "record_id": ["c"], "IR_GRID_550": [10]})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.spectral({"row_index": [0], "source_index": [6], "IR_GRID_550": [10]},
                          data=self.data.set_axis([6, 6, 7]))
        data = self.data.drop(columns="record_id").set_axis([42, 42, 71])
        prepared = spectrum.spectra_prepare_compounds_from_df(data, "SMILES")
        self.assertEqual(prepared["row_position"].tolist(), [0, 1, 2])
        self.assertEqual(len(set(prepared["record_id"])), 3)

    def test_assembly_validates_column_identity_and_preserves_requested_subset(self):
        with self.assertRaisesRegex(ValueError, "Duplicate SPEC"):
            self.spectral({"row_position": [0], "IR_GRID_550": [1], "SPEC_IR_GRID_550": [2]})
        molecular = pd.DataFrame({"MolWt": [16, 30, 44]})
        options = dict(use_molecular=True, molecular_desc_df=molecular, molecular_valid_indices=[0, 1, 2])
        fields = {"row_position": [1, 0], "IR_GRID_550": [9, 2]}
        inner = self.spectral(fields, **options)
        self.assertEqual(inner["valid_indices"], [1, 0])
        outer = self.spectral(fields, restrict_to_spectral_subset=False, **options)
        self.assertEqual(outer["valid_indices"], [0, 1, 2])
        self.assertEqual(outer["match_info"]["record_id"].tolist(), ["a", "b", "c"])
        np.testing.assert_allclose(outer["X_all"], [[2, 16], [9, 30], [np.nan, 44]])
        options["molecular_desc_df"] = molecular.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "row order"):
            self.spectral(fields, **options)

    def test_model_package_checks_fitted_feature_order_before_session_update(self):
        x = pd.DataFrame({"a": [1., 2., 3.], "b": [5., 2., 6.]})
        model = LinearRegression().fit(x, 3 * x["a"] - x["b"])
        session = Session()
        with patch.object(prediction, "st", SimpleNamespace(session_state=session)):
            for names, message in ((["b", "a"], "feature order"), (["a", "a"], "unique"),
                                   (["a"], "feature count")):
                with self.assertRaisesRegex(ValueError, message):
                    prediction.qspr_prog_load_saved_package_to_session(
                        {"model": model, "scaler": None, "desc_names": names},
                    )
                self.assertNotIn("prog_model", session)
            prediction.qspr_prog_load_saved_package_to_session(
                {"model": model, "scaler": None, "desc_names": ["a", "b"]},
            )
        np.testing.assert_allclose(session["prog_model"].predict(x.iloc[:1]), [-2.])

    def test_ipc_pipeline_can_be_used_repeatedly_without_hidden_transformation(self):
        i = np.arange(12.)
        x = np.c_[i, i, i * i]
        columns = ["Ipc@exact_v1", "AvgIpc@exact_v1", "MolWt"]
        shared = core.qspr_make_model_pipeline(LinearRegression())
        first, _ = ipc.fit_ipc_pipeline(shared, x, i, columns, "log1p")
        second, _ = ipc.fit_ipc_pipeline(shared, x, i, columns, "log1p")
        exact, meta = ipc.fit_ipc_pipeline(first, x, i, columns, "exact")
        self.assertNotIn("ipc", shared.named_steps)
        self.assertNotIn("ipc", exact.named_steps)
        self.assertIsNone(meta)
        np.testing.assert_allclose(first.predict(x), second.predict(x))
