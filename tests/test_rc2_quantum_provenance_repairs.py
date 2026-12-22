import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem

from modules import descriptor_bank_core as bank
from modules import qspr_core as core


class QuantumProvenanceRepairs(unittest.TestCase):
    def test_tautomer_cache_requires_canonical_identity_and_success(self):
        first, second = "O=c1cccc[nH]1", "Oc1ccccn1"
        keys = [bank.descriptor_bank_smiles_to_keys(smiles) for smiles in (first, second)]
        self.assertEqual(keys[0][1], keys[1][1])
        self.assertNotEqual(keys[0][0], keys[1][0])
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "bank.csv")
            def entry(index, energy):
                canonical, inchikey, *_ = keys[index]
                return pd.DataFrame([{"canonical_smiles": canonical, "inchikey": inchikey,
                                      "xtb_status": "complete", "x": energy}])
            bank.descriptor_bank_append(entry(0, -21), "quantum", "xtb", bank_file=path)
            queries = pd.DataFrame({"SMILES": [second, first]})
            cached, missing, _ = bank.descriptor_bank_get_cached_and_missing(
                queries, "SMILES", "quantum", "xtb", bank_file=path,
            )
            self.assertEqual(cached["x"].tolist(), [-21])
            self.assertEqual(missing["SMILES"].tolist(), [second])
            bank.descriptor_bank_append(entry(1, -20), "quantum", "xtb", bank_file=path)
            saved = bank.descriptor_bank_load(path)
            self.assertEqual(len(saved), 2)
            saved.loc[saved["canonical_smiles"] == keys[0][0], "xtb_status"] = "failed"
            bank.descriptor_bank_save(saved, path)
            cached, missing, _ = bank.descriptor_bank_get_cached_and_missing(
                queries, "SMILES", "quantum", "xtb", bank_file=path,
            )
            self.assertEqual(cached["x"].tolist(), [-20])
            self.assertEqual(missing["SMILES"].tolist(), [first])

    def test_charge_diagnostics_are_explicit_and_unambiguous(self):
        diagnostic = pd.DataFrame([{"record_id": "a", "blocked_descriptors": {"PEOE_VSA14": "failed"}}])
        reasons = core.qspr_descriptor_refusal_reasons(["a", "b"], ["MOL_PEOE_VSA14"], diagnostic)
        self.assertEqual(reasons, ["MOL_PEOE_VSA14: failed", "rdkit_charge_provenance_unverified"])
        with self.assertRaisesRegex(ValueError, "one valid record"):
            core.qspr_descriptor_refusal_reasons(["a"], ["RDKit::PEOE_VSA14"], pd.concat([diagnostic, diagnostic]))
        with self.assertRaisesRegex(ValueError, "absent"):
            bank.descriptor_bank_attach_target(
                pd.DataFrame({"_original_index": [50, 51]}),
                pd.DataFrame({"row_position": [50], "y": [4.]}), "y",
            )
        data = pd.DataFrame({"SMILES": ["", "O"], "y": [1., 2.]})
        bundle = core.qspr_calculate_molecular_descriptors(
            data, target_col="y", mode="rdkit_fast", allowed_rdkit_names=["MolWt"],
        )
        self.assertEqual(bundle["valid_indices"], [1])

    def test_xTB_rejects_bad_charge_spin_and_bad_orbital_data(self):
        water = Chem.MolFromSmiles("O")
        for case in ((None, 0, 0), (water, .8, .9), (water, 0, 12)):
            self.assertFalse(core.qspr_xtb_validate_charge_uhf(*case)[0])
        self.assertTrue(core.qspr_xtb_validate_charge_uhf(water, 0, 0)[0])
        for occupations, energies, status in (
            ([2., -1.], [-1., .1], "invalid_orbital_data"),
            ([2., 0.], [-1., np.nan], "invalid_orbital_data"),
            ([2., 2.], [-1., -.5], "incomplete_frontier_orbitals"),
        ):
            r = SimpleNamespace(get_orbital_eigenvalues=lambda: energies,
                                get_orbital_occupations=lambda: occupations)
            d = core.qspr_xtb_orbital_diagnostics(r)
            self.assertEqual(d["xtb_frontier_orbital_assignment_status"], status)
            self.assertTrue(np.isnan(d["xtb_gap_hartree"]))
        partial = core.qspr_xtb_update_descriptors_from_result(
            {}, SimpleNamespace(get_charges=lambda: [-.7, np.nan, .35]), expected_atoms=3,
        )
        self.assertEqual(partial["xtb_charge_status"], "invalid_or_incomplete_charges")
        self.assertTrue(np.isnan(partial["xtb_charge_mean"]))

    def test_xTB_conformer_failures_and_settings_are_recorded(self):
        water = Chem.MolFromSmiles("O")
        water.SetProp("_qspr_conformer_energy_table", "0:0;1:1")
        def execute(mode):
            calls = []
            def calculator(*args, **kwargs):
                position = len(calls)
                calls.append(position)
                def accuracy(_):
                    if mode == "settings":
                        raise RuntimeError("accuracy rejected")
                def singlepoint():
                    if mode == "first_failed" and position == 0:
                        raise RuntimeError("conformer rejected")
                    return SimpleNamespace(
                        get_energy=lambda: np.nan if mode == "nonfinite" else -5.,
                        get_charges=lambda: [-.5, .25, .25],
                    )
                return SimpleNamespace(
                    set_verbosity=lambda val: None, set_accuracy=accuracy,
                    set_electronic_temperature=lambda val: None, set_max_iterations=lambda val: None,
                    singlepoint=singlepoint,
                )
            with ExitStack() as stack:
                for name, value in {
                    "xtb_python_available": True, "XTBCalculator": calculator, "get_method": lambda _: None,
                    "VERBOSITY_MUTED": 0,
                    "qspr_xtb_prepare_3d_mol_from_smiles": lambda **kw: (water, "ok"),
                    "qspr_xtb_mol_to_numbers_positions": lambda *a, **k: (np.array([8, 1, 1]), np.zeros((3, 3))),
                }.items():
                    stack.enter_context(patch.object(core, name, value, create=True))
                return core.qspr_calc_xtb_descriptors_single("O", conformer_mode="ensemble", conformer_count=2)
        recovered = execute("first_failed")
        self.assertEqual(recovered["xtb_status"], "partial")
        self.assertEqual(recovered["xtb_energy_hartree"], -5.)
        self.assertEqual(recovered["conformer_count_xtb_evaluated"], 2)
        self.assertIn("conformer rejected", recovered["xtb_error"])
        rejected = execute("settings")
        self.assertEqual(rejected["xtb_status"], "failed")
        self.assertIn("set_accuracy", rejected["xtb_error"])
        self.assertEqual(rejected["conformer_count_xtb_evaluated"], 0)
        unavailable = execute("nonfinite")
        self.assertEqual(unavailable["xtb_status"], "nonfinite_singlepoint_energy")
        self.assertEqual(unavailable["conformer_count_xtb_evaluated"], 2)

    def test_xTB_sampling_is_positional_with_duplicate_index(self):
        rows = pd.DataFrame({"y": [1., 2., 3., 4.], "row_position": [0, 1, 2, 3]}, index=[4, 4, 5, 5])
        sample = core.qspr_select_xtb_work_rows(rows, "y", 2, "property_range")
        self.assertEqual(sample["row_position"].tolist(), [0, 3])
