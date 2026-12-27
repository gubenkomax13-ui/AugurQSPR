import unittest
import pandas as pd
from rdkit import Chem
from modules.saod_groups import structural_groups


def prepare(smiles):
    return pd.DataFrame([
        dict(record_id=str(i), name=s, experimental_context_id="x", valid_structure=True,
             canonical_smiles=Chem.MolToSmiles(Chem.MolFromSmiles(s)))
        for i, s in enumerate(smiles)
    ])


class StructuralMapTest(unittest.TestCase):
    def test_duplicates_and_context(self):
        data = prepare(["CCO", "OCC", "CCCl"])
        data.loc[2, "experimental_context_id"] = "y"
        groups, nodes = structural_groups(data)
        self.assertTrue(groups.empty)
        self.assertEqual(len(nodes), 2)
        self.assertIn("0, 1", nodes.ids.tolist())

    def test_shared_core_without_property(self):
        data = prepare(["CCO", "CCCl", "CCN", "OCC"])
        groups, nodes = structural_groups(data)
        core = groups[groups.common == "*CC"]
        self.assertEqual(set(core.variation), {"*O", "*Cl", "*N"})
        self.assertEqual(core["size"].tolist(), [3]*3)
        pd.testing.assert_frame_equal(groups, structural_groups(data.iloc[::-1])[0])

    def test_overlap_and_geometry(self):
        groups, nodes = structural_groups(prepare(["CCCC", "C/C=C/C", "C/C=C\\C"]))
        self.assertEqual(set(groups[groups.rule == "Скелет углеводорода"].variation),
                         {"C–C", "C=C 2, E", "C=C 2, Z"})
        self.assertEqual(len(groups[groups.rule == "Без стереометок"]), 2)
        self.assertGreaterEqual(nodes["count"].gt(1).sum(), 2)
