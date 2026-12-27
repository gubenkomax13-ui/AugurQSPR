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

    def test_h_requires_observed_parent_in_same_context(self):
        data = prepare(["c1ccccc1", "Fc1ccccc1"])
        groups, _ = structural_groups(data)
        self.assertEqual(set(groups.variation), {"H", "*F"})
        self.assertEqual(groups.scope.nunique(), 1)
        self.assertTrue(groups.scope.str.startswith("Различаются").all())
        data.loc[0, "experimental_context_id"] = "other"
        self.assertTrue(structural_groups(data)[0].empty)

    def test_focused_groups(self):
        data = prepare([s+"c1ccccc1" for s in ["", "F", "Cl", "C", "CC", "CC(C)", "N"]])
        groups, nodes = structural_groups(data)
        core = groups[groups.common=="*c1ccccc1"]
        self.assertEqual(set(core[core.rule=="Длина н-алкила"].variation), {"*C","*CC"})
        self.assertEqual(set(core[core.rule=="Замена галогена"].variation), {"*F","*Cl"})
        self.assertEqual(nodes.loc[nodes.smiles=="c1ccccc1","focused"].item(), 0)

    def test_no_forced_class_match(self):
        groups, nodes = structural_groups(prepare(["C", "C1CC1"]))
        self.assertTrue(groups.empty)
        self.assertTrue(nodes.reason.str.startswith("Нет допустимого").all())
