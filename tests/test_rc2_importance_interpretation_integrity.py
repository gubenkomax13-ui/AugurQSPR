import unittest

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import RobustScaler

from modules import descriptor_importance_core as importance
from modules import descriptor_mechanism_core as mechanism


class ImportanceInterpretationIntegrity(unittest.TestCase):
    def test_refit_preserves_the_supplied_scaler_specification(self):
        x = np.c_[[0, 0, 0, 0, 1000, 1001, 1002, 1003], np.arange(8.)]
        y = np.arange(8.)
        scaler = RobustScaler().fit(x)
        original = KNeighborsRegressor(n_neighbors=1).fit(scaler.transform(x), y)
        refitted = importance.descriptor_refit_for_holdout(original, scaler, x, y)
        query = [[540., 2.7]]
        self.assertIsInstance(refitted.named_steps["scale"], RobustScaler)
        self.assertIsNot(refitted.named_steps["scale"], scaler)
        np.testing.assert_array_equal(refitted.predict(query), original.predict(scaler.transform(query)))

    def test_invalid_importance_cannot_normalize_other_descriptors(self):
        coefficients = pd.DataFrame({"descriptor": ["a", "b"],
                                     "absolute_importance": [1., np.inf],
                                     "coefficient": [1., np.inf]})
        result = importance.descriptor_unified_importance_table(
            coefficient_table=coefficients,
        ).set_index("descriptor")
        self.assertEqual(result.at["a", "combined_score"], 1.)
        self.assertEqual(result.at["b", "methods_available"], 0)
        self.assertTrue(np.isnan(result.at["b", "combined_score"]))

    def test_global_importance_is_not_a_direction_of_effect(self):
        for source in ("permutation_signed", "shap_signed"):
            self.assertEqual(mechanism.mechanism_effect_direction(pd.Series({source: 3.})), "mixed")
        self.assertEqual(mechanism.mechanism_effect_direction(
            pd.Series({"coefficient_signed": -2., "permutation_signed": 3.}),
        ), "negative")

    def test_grouped_permutation_requires_at_least_two_rows(self):
        with self.assertRaisesRegex(ValueError, "at least two objects"):
            importance.descriptor_grouped_permutation_importance(
                None, [[1., 2.]], [3.], ["a", "b"], n_repeats=2,
            )
