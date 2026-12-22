import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules import analysis_state as state
from modules import qspr_core as core


class HoldoutAndCacheIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "qspr_app.py"
        source = ast.parse(path.read_text(encoding="utf-8"))
        node = next(item for item in source.body if isinstance(item, ast.FunctionDef)
                    and item.name == "qspr_repeated_holdout_validation")
        cls.app = {"np": np, "pd": pd, "qspr_core": core, "t": lambda key: key}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), cls.app)

    def test_object_matrix_signature_depends_on_content(self):
        first = np.array([["".join(("C", "C"))]], dtype=object)
        second = np.array([["".join(("CC", ""))]], dtype=object)
        changed = np.array([["CO"]], dtype=object)
        self.assertEqual(state.descriptor_matrix_signature(first), state.descriptor_matrix_signature(second))
        self.assertNotEqual(state.descriptor_matrix_signature(first), state.descriptor_matrix_signature(changed))

    def test_repeated_holdout_has_one_status_per_trial_and_reports_coverage(self):
        y = np.arange(12.)
        for malformed, partial in [(True, False), (False, True), (False, False)]:
            predicted = [np.nan, 1.] if partial else [1., 2.]
            metrics = core.qspr_metrics([1., 2.], predicted)
            table = (pd.DataFrame({"repeated_holdout.repeat": [0, 1]}) if malformed
                     else pd.DataFrame({"predicted": predicted}))
            with patch.object(core, "qspr_holdout_validation", return_value={
                    "metrics_train": metrics, "metrics_test": metrics,
                    "train_table": table, "test_table": table, "y_train": [1., 2.], "y_test": [1., 2.],
            }):
                result = self.app["qspr_repeated_holdout_validation"](
                    y[:, None], y, "Ridge", list(range(len(y))), ["C"] * len(y), "property", n_repeats=1,
                )
            rows = result["repeats_table"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows.at[0, "Test scored n"], 1 if partial else 2)
            self.assertEqual(rows.at[0, "repeated_holdout.status"] == "ok", not (malformed or partial))
            self.assertEqual(len(result["combined_test_table"]), 0 if malformed or partial else 2)
