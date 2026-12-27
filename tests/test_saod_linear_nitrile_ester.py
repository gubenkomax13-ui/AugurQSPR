import unittest
import pandas as pd
from rdkit import Chem
from modules.saod2_core import saod2_general_series_passport, run_saod2_analysis
from modules.analysis_state import sync_analysis_bundle_from_session

class LinearNitrileEsterTest(unittest.TestCase):
    def test_fixed_class_and_exclusions(self):
        for s, family, carbon in [('CC#N','nitrile',2),('CCCC#N','nitrile',4),
                                  ('CC(=O)OC','methyl_ester',3),('CCCC(=O)OC','methyl_ester',5)]:
            x=saod2_general_series_passport(Chem.MolFromSmiles(s))
            self.assertEqual((x['series_family'],x['series_coordinate'],x['series_supported']),(family,carbon,True))
        for s in ['CC(C)C#N','N#CCCCl','CC#CC#N','CCOC(=O)CC','CC(C)C(=O)OC',
                  '[13CH3]CC#N','COC(=O)c1ccccc1','COC(=O)CCN']:
            x=saod2_general_series_passport(Chem.MolFromSmiles(s))
            self.assertNotIn(x['series_family'],('nitrile','methyl_ester'),s)

    def test_actual_series_and_context(self):
        f='publication_readiness/verification/saod_ester_25c1f0c/inputs.csv'
        data=pd.read_csv(f)
        for name,family in [('ester_bp','methyl_ester'),('nitrile_bp','nitrile')]:
            b=data[data.group.eq(name)].copy()
            z=run_saod2_analysis(b,'smiles','value')
            self.assertEqual(z['status'],'success')
            m=z['series_memberships']
            selected=m[(m.series_source=='graph_profile') & (m.series_domain==family)]
            self.assertEqual(len(selected),5)
            self.assertEqual(selected.series_id.nunique(),1)
            self.assertEqual(z['algorithm_version'],'3.9')
            self.assertTrue(z['own_series_details'].loo_training_score.notna().any())

    def test_experimental_contexts_are_not_mixed(self):
        data = pd.DataFrame([
            {'smiles': 'C' * n + '#N', 'value': float(n), 'source': source}
            for source in ('laboratory A', 'laboratory B') for n in range(2, 7)
        ])
        z = run_saod2_analysis(data, 'smiles', 'value')
        members = z['series_memberships']
        profiles = members[(members.series_source == 'graph_profile') &
                           (members.series_domain == 'nitrile')]
        self.assertEqual(sorted(profiles.groupby('series_id').size().tolist()), [5, 5])
        self.assertEqual(profiles.experimental_context_id.nunique(), 2)

    def test_archived_version_is_not_relabelled(self):
        for result, expected in [
            ({'algorithm_version': '3.7'}, 'saod_3.7'),
            ({'algorithm_version': '3.8'}, 'saod_3.8'),
            ({'algorithm_version': '3.9'}, 'saod_3.9'),
            ({}, 'unknown'),
            ({'grouped': True, 'grouped_results': {
                'a': {'algorithm_version': '3.7'}, 'b': {'algorithm_version': '3.7'}}}, 'saod_3.7'),
            ({'grouped': True, 'grouped_results': {
                'a': {'algorithm_version': '3.7'}, 'b': {'algorithm_version': '3.8'}}}, 'unknown'),
        ]:
            state = {'saod2_result': result}
            self.assertEqual(sync_analysis_bundle_from_session(state)['saod']['algorithm_version'], expected)
