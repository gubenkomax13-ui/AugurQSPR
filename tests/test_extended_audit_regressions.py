import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from modules import chemical_scope as scope, structural_filter_core as sf
from modules import saod2_core as s, validation_extensions_core as v
from modules import applicability_domain_core as ad, prognostic_model_core as p
from modules import chemical_diversity_core as d, qspr_core as c
from modules import descriptor_bank_core as bank, descriptor_importance_core as imp
from modules import report_generator as report, analysis_state as state, error_analysis_core as err

class ExtendedAuditRegressionTests(unittest.TestCase):
    def test_scaffold_identity_and_ad(self):
        labels=v.murcko_scaffold_labels(["CCO","OCC"])
        self.assertEqual(labels[0],labels[1])
        self.assertEqual(ad.qspr_calculate_leverage_ad(np.c_[np.arange(10),np.arange(10)],[[100,-100]])["status"],["OUT_OF_AD"])
        self.assertEqual(p.qspr_prog_calculate_leverage_ad(np.ones((10,1)),[[100]])["status"].tolist(),["OUT_OF_AD"])
        for cols in [
            {"Distance AD: расстояние":[1],"Distance AD: порог":[0]},
            {"Similarity AD: max Tanimoto":[.51],"Similarity AD: порог":[.5],"Similarity AD: внутри":[True]}]:
            out=p.qspr_prog_add_final_ad_status(pd.DataFrame({"AD-статус":["в AD"],**cols}))
            self.assertNotEqual(out["Итоговый AD-статус"].iloc[0],"в AD")

    def test_chemical_tags(self):
        cases=[("C1CCCCC1","linear_alkane"),("O=S(=O)(O)O","organosulfur"),
               ("FCc1ccccc1","aryl_fluoride"),("CC(=O)OC","ether"),
               ("CC#CC","alkyl_chain"),("CC(C)CC","dimethyl_alkane"),
               ("c1ccccc1CSC","aryl_sulfide")]
        for smiles,tag in cases:
            info=scope.classify_smiles_scope(smiles)
            self.assertNotIn(tag,info["class_tags"]+info["substructure_tags"],smiles)
        self.assertIn("amide",scope.classify_smiles_scope("NC=O")["class_tags"])
        self.assertNotIn("aldehyde",scope.classify_smiles_scope("NC=O")["class_tags"])
        self.assertIn("aldehyde",scope.classify_smiles_scope("C=O")["class_tags"])
        self.assertFalse(scope.classify_smiles_scope("C.C")["valid"])
        self.assertEqual(sf.structural_filter_analyze_mol(Chem.MolFromSmiles("[Na+].[Cl-]"))["charge_class_rdkit"],"salt")
        filtered,_=sf.structural_filter_apply(pd.DataFrame({"s":["C","CC"]}),"s",element_count_symbol="H",element_count_exact=4)
        self.assertEqual(filtered["s"].tolist(),["C"])

    def test_saod_structures_and_context(self):
        for smiles in ["CCCl","CCN","CCO"]:
            self.assertTrue(s.saod2_general_series_passport(Chem.MolFromSmiles(smiles))["series_supported"],smiles)
        self.assertFalse(s.saod2_general_series_passport(Chem.MolFromSmiles("C=Cc1ccccc1"))["series_supported"])
        self.assertNotEqual(s._saod_experimental_context_id({"assay_id":"A","temperature":20}),
                            s._saod_experimental_context_id({"assay_id":"A","temperature":100}))
        prepared=s.saod2_prepare_structures(pd.DataFrame({"s":["CC","CC"],"y":[1,100],"assay_id":["A","B"],"canonical_smiles":["CC","CC"]}),"s","y")
        self.assertTrue(prepared.columns.is_unique)
        self.assertFalse(prepared["duplicate_conflict"].any())
        self.assertTrue(s.saod2_replicate_measurement_report(prepared).empty)
        _,labels=s.saod2_inject_artificial_errors(prepared,"s","y",fraction=0)
        self.assertTrue(labels.empty)
        a=s.saod2_check_exact_pattern_smiles_invariance("CC(C)CC(C)C",15,42)
        b=s.saod2_check_exact_pattern_smiles_invariance("CC(C)CC(C)C",15,42)
        self.assertEqual(a,b)

    def test_saod_comparisons(self):
        a=pd.DataFrame({"series_coordinate":[1,1],"property_value":[1,2],"series_id":["a"]*2,"compound_ids":["a","b"],"names":["a","b"]})
        self.assertIsNone(s.saod3_compare_ordered_series(a,a)[0])
        own=pd.DataFrame({"compound_ids":["a"]*3,"own_series_status":["нарушение"]*3,"own_series_score":[4.]*3,"series_id":["s"]*3})
        result=s.saod3_build_hierarchical_suspicion(own,pd.DataFrame(),pd.DataFrame()).iloc[0]
        self.assertEqual(result["hierarchical_breaks_total"],1)
        with self.assertRaises(ValueError):
            s.saod3_merge_suspicion(pd.DataFrame(),pd.DataFrame(),
                pd.DataFrame({"compound_id":["a","a"],"record_id":["r1","r2"]}),
                pd.DataFrame({"compound_id":["a","a"],"overall_checkability":["high","low"]}))

    def test_reporting_and_misc(self):
        self.assertEqual(state.analysis_config_from_session({"holdout_rs":0}).random_seed,0)
        self.assertEqual(err._monotonic_direction([1,2,3],[1,1,1]),"flat")
        self.assertIn("&lt;b&gt;",report.generate_full_report({"target_col":"<b>","metrics":{"train":{"r2":.8}}})["html"])
        out=report.generate_full_report({"metrics":{"test":{"r2":0.,"rmse":1.,"mae":1.},"cv":{"r2":.95,"rmse":1.,"mae":1.}}})
        self.assertIn("низкой",out["sections"]["conclusion"])
        with tempfile.TemporaryDirectory() as tmp:
            bank.descriptor_bank_save(pd.DataFrame({"a":[1]}),str(Path(tmp)/"bank.csv"))
        records,_=d._build_records(pd.DataFrame({"s":["C","CC"]},index=["a","a"]),"s",None,2,128)
        self.assertEqual([r.row_index for r in records],[0,1])
        self.assertEqual(v.interpret_learning_curve_table(pd.DataFrame({"train_size":[20,10],"train_rmse_mean":[1,1],"cv_rmse_mean":[2,1],"cv_rmse_std":[0,0]}))["cv_rmse"],2)

    def test_symbolic_depth_and_importance(self):
        model=c.QSPRSymbolicRegressor(max_depth=3,population_size=20,generations=3)
        model.fit(np.arange(12).reshape(-1,1),np.arange(12))
        self.assertLessEqual(model._depth(model.expression_),3)
        model.expression_=("log",("var",0))
        self.assertIn("log1p(abs(",model.get_formula())
        with self.assertRaises(ValueError):
            imp.descriptor_unified_importance_table(coefficient_table=pd.DataFrame({"descriptor":["a","a"],"absolute_importance":[1,2]}))

if __name__=="__main__":
    unittest.main()
