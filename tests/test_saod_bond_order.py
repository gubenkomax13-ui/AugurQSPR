import unittest

import pandas as pd
from modules.saod_analogs import compare, ORDER_CHANGE
from modules.saod2_core import saod2_prepare_structures


class BondOrder(unittest.TestCase):
    def direct(self, smiles, **fields):
        frame = pd.DataFrame(dict(s=smiles, y=range(len(smiles)), **fields))
        pairs, _ = compare(saod2_prepare_structures(frame, "s", "y"))
        return pairs if pairs.empty else pairs[pairs.change.eq(ORDER_CHANGE)]

    def test_positions_and_stereo(self):
        q = self.direct(["CCCC", "C=CCC", "C/C=C/C", "C/C=C\\C", "CC=CC"])
        self.assertEqual(dict(zip(q.geometry, q.position)), {"-": 1, "E": 2, "Z": 2, "?": 2})
        self.assertEqual(sorted(q.delta), [1, 2, 3, 4])

    def test_branch_and_wrong_skeleton(self):
        q = self.direct(["CCCCCC", "CCC(C)CC", "CC=C(C)CC", "CCC(=C)CC"])
        self.assertEqual(len(q), 2)
        self.assertEqual(set(q.ids_a), {q.ids_a.iloc[0]})
        self.assertEqual(sorted(q.position), [1, 2])
        self.assertEqual(set(q.branches), {1})
        self.assertEqual(sorted(q.delta), [1, 2])

    def test_context_and_ineligible_structures(self):
        q = self.direct(["CCCC", "C=CCC", "C=CC=C", "C1CCC1", "C#CCC", "C=C(C)C"],
                        source=["a","b","a","a","a","a"])
        self.assertTrue(q.empty)

    def test_small_and_replicates(self):
        q = self.direct(["CC","CC","C=C"])
        self.assertEqual(len(q), 1)
        self.assertEqual(q.iloc[0].delta, 1.5)
        self.assertTrue(q.iloc[0].conflict_a)
