import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules import analysis_state as state
from modules import applicability_domain_core as ad
from modules import chemical_diversity_core as diversity
from modules import descriptor_bank_core as bank
from modules import descriptor_importance_core as importance
from modules import descriptor_project as project
from modules import prognostic_model_core as prediction
from modules import rc2_prediction_policy as policy
from modules.report_generator import generate_full_report


class ArtifactRepairs(unittest.TestCase):
    def test_snapshot_roundtrip_and_target_alignment(self):
        data = pd.DataFrame({
            "SMILES": ["C", "CC"], "y": [1., 2.],
            "observed_at": pd.to_datetime(["2020-01-01", None], utc=True),
        })
        bundle = dict(record_ids=project.qspr_descriptor_record_ids(data),
                      valid_indices=[0, 1], df_desc=pd.DataFrame({"MolWt": [16., 30.]}), y_all=[1., 2.])
        options = dict(smiles_col="SMILES", target_col="y")
        encoded = project.save_descriptor_project(data, bundle, **options)
        restored, _, _ = project.load_descriptor_project(encoded)
        pd.testing.assert_series_equal(restored.observed_at, data.observed_at)
        with self.assertRaisesRegex(ValueError, "target differs"):
            project.save_descriptor_project(data, dict(bundle, y_all=[1., 8.]), **options)
        payload = json.loads(encoded)
        payload["target"]["data"][1] = [8.]
        with self.assertRaisesRegex(ValueError, "target differs"):
            project.load_descriptor_project(json.dumps(payload).encode())

    def test_cache_keys_and_bank_missing_inchikey(self):
        left = pd.DataFrame({"nested": [[1]] * 1001})
        right = left.copy()
        right.at[1000, "nested"] = [2]
        self.assertNotEqual(state.dataset_signature(left), state.dataset_signature(right))
        self.assertEqual(
            state.descriptor_matrix_signature(desc_names=np.array(["a", "b"]), valid_indices=np.arange(2)),
            state.descriptor_matrix_signature(desc_names=["a", "b"], valid_indices=[0, 1]),
        )
        with TemporaryDirectory() as directory:
            data = pd.DataFrame({"canonical_smiles": ["O"], "inchikey": [np.nan], "x": [1.]})
            result = bank.descriptor_bank_append(
                data, "quantum", "xtb", bank_file=str(Path(directory) / "bank.csv"),
            )
        self.assertEqual(result["bank_key"].tolist(), ["O"])

    def test_importance_uses_transformed_feature_schema(self):
        x = np.arange(12.)
        names = np.array(["Ipc@exact_v1", "AvgIpc@exact_v1", "mw"])
        X = np.c_[x, x, x*x]
        model, _ = policy.fit_ipc_pipeline(
            make_pipeline(StandardScaler(), LinearRegression()), X, x, names, "avg_only",
        )
        self.assertEqual(set(importance.descriptor_coefficient_importance(model, names)["descriptor"]),
                         {"AvgIpc@exact_v1", "mw"})
        self.assertTrue(importance.descriptor_correlation_groups(X, names))

    def test_applicability_preserves_missing_signals_and_row_order(self):
        x = np.arange(12.).reshape(-1, 1)
        self.assertEqual(ad.qspr_calculate_leverage_ad(x, [[np.nan]])["status"], ["NOT_ASSESSED"])
        table, _ = ad.qspr_make_ad_table(x, None, y=pd.Series(x.ravel(), index=range(100, 112)))
        np.testing.assert_array_equal(table.iloc[:, 4], x.ravel())
        williams = ad.ad_build_williams_plot_df([1], [9], [2], 1)
        self.assertTrue(williams["High Residual"].isna().all())
        self.assertEqual(ad.ad_williams_summary(williams)["residual_unassessed"], 1)
        _, threshold, inside = prediction.qspr_prog_cosine_similarity_ad([[0, 0], [0, 0]], [[99, 99]])
        self.assertTrue(np.isnan(threshold) and np.isnan(inside[0]))
        raw = pd.DataFrame({"AD-статус": ["IN_AD"], "Leverage AD informative": [False]})
        result = prediction.qspr_prog_add_final_ad_status(raw)
        self.assertEqual(result.iloc[0, -2], "не оценено")

    def test_strict_prediction_uses_fresh_ad_and_stores_final_diagnostics(self):
        session = {"prog_ad_mode": "strict"}
        rows = pd.DataFrame({"combined_ad_status": ["IN_AD"]})

        def predict(X, data, target, train):
            self.assertNotIn("combined_ad_status", data)
            data["Прогноз_y"] = 2.
            data["combined_ad_status"] = "OUT_OF_AD"
            session["prediction_uncertainty_result"] = {"table": data.copy()}
            return data, True

        with (patch.object(prediction, "st", SimpleNamespace(session_state=session)),
              patch.object(prediction, "qspr_prog_predict_from_matrix", side_effect=predict)):
            result, _ = prediction.qspr_prog_predict_with_refusals([[1.]], rows, "y")
        self.assertEqual(result["prediction_refusal_reason"].tolist(), ["outside_applicability_domain"])
        pd.testing.assert_frame_equal(session["prediction_uncertainty_result"]["table"], result)

    def test_diversity_validates_edges_and_ranks_before_rounding(self):
        sim = np.array([[1,.80001,.80002],[.80001,1,.80003],[.80002,.80003,1]])
        self.assertEqual(diversity.build_similarity_edges(sim, max_edges=1)[["source", "target"]]
                         .values.tolist(), [[1, 2]])
        with self.assertRaisesRegex(ValueError, "invalid node"):
            diversity.compute_connected_components(pd.DataFrame({"source": [0], "target": [-1]}), 3)
        records = [SimpleNamespace(fingerprint=diversity._morgan_fingerprint(diversity.Chem.MolFromSmiles(smiles)))
                   for smiles in ("C", "CC", "CCC", "CCCC")]
        counts = Counter(diversity._pairwise_sample(records, 1, 1, seed)[1][0][1:] for seed in range(600))
        self.assertEqual(len(counts), 6)
        self.assertTrue(all(70 <= n <= 130 for n in counts.values()), counts)

    def test_reporting_preserves_missing_statistics_and_language(self):
        report = generate_full_report({"target_stats": {"mean": 2., "median": None},
                                       "metrics": {"test": {"r2": .9}}}, "en")
        self.assertIn("high predictive ability", report["sections"]["conclusion"])
        self.assertIn("mean = 2.00", report["sections"]["data"])
        self.assertNotIn("median = 0.00", report["sections"]["data"])
