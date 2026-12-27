import unittest
import numpy as np
import pandas as pd
from rdkit import Chem
from modules.saod2_core import run_saod2_analysis, saod2_prepare_structures, saod3_build_transformation_table, saod2_analysis_reason_label
from modules.saod_analogs import compare, labels, trends
from modules.saod_groups import structural_groups
from modules.saod_delta_labels import core_delta_labels
from modules.saod_analog_ui import _value_text, _uncheckable_neighbor_counts


class ExtendedChemistry(unittest.TestCase):
    def test_shared_labels_for_sulfur_phosphorus_and_heterocycles(self):
        samples = [('CCS', 'тиол'), ('CSC', 'сульфид'), ('CSSC', 'дисульфид'),
                   ('COP(=O)(OC)OC', 'фосфорсодержащая группа'),
                   ('c1ccncc1', 'гетероароматический цикл')]
        df = pd.DataFrame({'s': [s for s, _ in samples], 'y': range(len(samples)),
                           'structural_class_labels': ['stale'] * len(samples)})
        prepared = saod2_prepare_structures(df, 's', 'y')
        groups, nodes = structural_groups(prepared)
        index = nodes.set_index('smiles')
        for row, (smiles, expected) in zip(prepared.itertuples(), samples):
            direct = labels(Chem.MolFromSmiles(smiles))
            self.assertIn(expected, direct.split(', '))
            self.assertEqual(row.structural_class_labels, direct)
            self.assertEqual(index.loc[row.canonical_smiles, 'classes'], direct)
            self.assertNotEqual(row.structural_class_labels, 'stale')

    def test_missing_values_have_structural_analogues_but_no_property_delta(self):
        frame = pd.DataFrame({'s': ['CCCO', 'CCCN', 'CCCCO', 'CCCCN'],
                              'y': [5.0, np.nan, 8.0, 3.0]})
        pairs, nodes = compare(saod2_prepare_structures(frame, 's', 'y'))
        self.assertEqual(len(nodes), 4)
        self.assertTrue(nodes.loc[nodes.smiles.eq('CCCN'), 'value'].isna().all())
        missing_pairs = pairs[(pairs.smiles_a.eq('CCCN')) | (pairs.smiles_b.eq('CCCN'))]
        self.assertGreater(len(missing_pairs), 0)
        self.assertTrue(missing_pairs.delta.isna().all())
        table = trends(pairs)
        self.assertTrue(table.empty or np.isfinite(table[['median', 'minimum', 'maximum']].to_numpy()).all())
        # With the missing amine there is only one usable N→O core, so no repeated trend.
        self.assertNotIn('*N → *O', set(table.get('change', [])))

    def test_observed_h_parent_is_an_exact_analogue_in_same_context(self):
        frame = pd.DataFrame({'s': ['BrC(Br)Br', 'BrC(Br)(Br)Br'], 'y': [-1.91, -2.19]})
        pairs, nodes = compare(saod2_prepare_structures(frame, 's', 'y'))
        self.assertEqual(len(pairs), 1)
        row = pairs.iloc[0]
        self.assertEqual(row.core, '*C(Br)(Br)Br')
        self.assertEqual(row.change, '*Br → H')
        self.assertAlmostEqual(row.delta, 0.28)
        frame['pH'] = [6., 7.]
        separated, _ = compare(saod2_prepare_structures(frame, 's', 'y'))
        self.assertTrue(separated.empty)

    def test_h_parent_respects_specified_stereochemistry(self):
        frame = pd.DataFrame({'s': ['C[C@](F)(Cl)Br', 'C[C@H](F)Cl', 'C[C@@H](F)Cl'],
                              'y': [1., 2., 3.]})
        pairs, _ = compare(saod2_prepare_structures(frame, 's', 'y'))
        exact = pairs[pairs.change.eq('*Br → H')]
        self.assertEqual(len(exact), 1)
        self.assertEqual({exact.iloc[0].smiles_a, exact.iloc[0].smiles_b},
                         {'C[C@](F)(Cl)Br', 'C[C@H](F)Cl'})

    def test_nan_and_infinite_values_cannot_create_trends(self):
        frame = pd.DataFrame({'s': ['CCCO', 'CCCN', 'CCCCO', 'CCCCN'],
                              'y': [5., 1., 8., np.inf]})
        pairs, _ = compare(saod2_prepare_structures(frame, 's', 'y'))
        self.assertFalse(np.isinf(pairs.delta.to_numpy()).any())
        self.assertNotIn('*N → *O', set(trends(pairs).get('change', [])))

    def test_all_missing_values_still_allow_only_structural_pairs(self):
        frame = pd.DataFrame({'s': ['CCCO', 'CCCN'], 'y': [np.nan, np.nan]})
        pairs, nodes = compare(saod2_prepare_structures(frame, 's', 'y'))
        self.assertEqual(len(nodes), 2)
        self.assertGreater(len(pairs), 0)
        self.assertTrue(pairs.delta.isna().all())
        self.assertTrue(trends(pairs).empty)

    def test_safety_metadata_preserves_legacy_class_and_status(self):
        result = run_saod2_analysis(pd.DataFrame({'s': ['CSC'], 'y': [1.]}), 's', 'y')
        row = result['processed'].iloc[0]
        self.assertEqual(row.chemical_class, 'unsupported')
        self.assertIn('сульфид', row.structural_class_labels)
        self.assertEqual(result['suspicion'].final_status_code.tolist(), ['UNCHECKABLE'])

    def test_uncheckable_analogue_counts_use_record_and_context_not_ids_text(self):
        frame = pd.DataFrame({'s': ['CCCO', 'CCCN', 'C'], 'y': [1., 2., 3.],
                              'record_id': ['one,1', 'two', 'three'], 'pH': [7., 7., 6.]})
        prepared = saod2_prepare_structures(frame, 's', 'y')
        _, nodes = compare(prepared)
        suspicion = pd.DataFrame({'record_id': ['one,1', 'two', 'three'],
                                  'final_status_code': ['UNCHECKABLE', 'NO_ALERT', 'UNCHECKABLE']})
        self.assertEqual(_uncheckable_neighbor_counts(prepared, nodes, suspicion), (1, 2))
        self.assertIsNone(_uncheckable_neighbor_counts(prepared, nodes, None))

    def test_delta_direction_is_explicit_without_changing_archived_convention(self):
        members = pd.DataFrame([
            dict(series_source='automatic_scaffold', series_id='s', compound_id='a', record_id='a',
                 variable_smiles='*Br', core_smiles='*c1ccccc1', name='Br', property_value=-2.55),
            dict(series_source='automatic_scaffold', series_id='s', compound_id='b', record_id='b',
                 variable_smiles='*Cl', core_smiles='*c1ccccc1', name='Cl', property_value=-2.38),
        ])
        core = saod3_build_transformation_table(members).iloc[0]
        self.assertAlmostEqual(core.delta_a_minus_b, -0.17)
        frame = pd.DataFrame({'s': ['Brc1ccccc1', 'Clc1ccccc1'], 'y': [-2.55, -2.38]})
        pairs, _ = compare(saod2_prepare_structures(frame, 's', 'y'))
        pair = pairs[pairs.change.eq('*Br → *Cl')].iloc[0]
        self.assertAlmostEqual(pair.delta, 0.17)
        self.assertEqual(pair.delta_definition, 'B − A')
        self.assertEqual(core_delta_labels(['transformation_id', 'median_delta'])['median_delta'],
                         'Медианная Δ (A − B)')
        self.assertEqual(core_delta_labels(['series_id', 'median_delta']), {})
        self.assertEqual(_value_text(np.nan, signed=True), 'нет значения')
        self.assertEqual(_value_text(0.17, signed=True), '+0.17')

    def test_actual_app_table_uses_contextual_direction_for_old_results(self):
        import ast
        from pathlib import Path
        source = Path('qspr_app.py').read_text(encoding='utf8')
        tree = ast.parse(source)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'saod2_ru_table')
        program = ast.Module(body=[function], type_ignores=[])
        namespace = {'t': lambda key: key, 'pd': pd}
        exec(compile(program, 'qspr_app.py', 'exec'), namespace)
        table = pd.DataFrame({'transformation_id': ['*Br>>*Cl'], 'median_delta': [-.17]})
        rendered = namespace['saod2_ru_table'](table)
        self.assertEqual(rendered['Медианная Δ (A − B)'].iloc[0], -.17)
        classification = namespace['saod2_ru_table'](pd.DataFrame({
            'chemical_class': ['unsupported'], 'structural_class_labels': ['сульфид']}))
        self.assertEqual(classification['Класс численного ряда'].iloc[0], 'unsupported')
        self.assertEqual(classification['Структурные классы и группы'].iloc[0], 'сульфид')

    def test_unchecked_reason_does_not_claim_no_analogs_for_old_and_new_results(self):
        import ast
        from pathlib import Path
        expected = 'нет подходящей опоры для численной проверки'
        self.assertEqual(saod2_analysis_reason_label('no_structural_analogs'), expected)
        source = Path('qspr_app.py').read_text(encoding='utf8')
        tree = ast.parse(source)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'saod2_ru_table')
        namespace = {'t': lambda key: key, 'pd': pd}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'qspr_app.py', 'exec'), namespace)
        old = pd.DataFrame({'reason_code': ['no_structural_analogs'], 'reason': ['нет структурных аналогов']})
        shown = namespace['saod2_ru_table'](old)
        self.assertEqual(shown['Причина'].iloc[0], expected)
        self.assertEqual(old.reason.iloc[0], 'нет структурных аналогов')

    def test_local_framework_shows_missing_property_and_delta_direction(self):
        from streamlit.testing.v1 import AppTest
        script = '''
import numpy as np
import pandas as pd
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analog_ui import show
frame = pd.DataFrame({"s": ["CCCO", "CCCN"], "y": [1., np.nan], "record_id": ["one", "two"]})
prepared = saod2_prepare_structures(frame, "s", "y")
suspicion = pd.DataFrame({"record_id": prepared.record_id, "final_status_code": ["UNCHECKABLE", "UNCHECKABLE"]})
show({"status": "success", "processed": prepared, "suspicion": suspicion}, "case")
'''
        app = AppTest.from_string(script).run()
        app.checkbox[1].check().run()
        self.assertFalse(app.exception)
        texts = ' '.join(e.value for e in app.caption)
        self.assertIn('Структур без измеренного свойства: 1', texts)
        self.assertIn('Δ = B − A', texts)
        self.assertIn('структурные соседи найдены для 2', texts)
        app.selectbox[0].select('one').run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.dataframe), 2)

    def test_legacy_processed_table_can_still_be_opened(self):
        from streamlit.testing.v1 import AppTest
        script = '''
import io
import pandas as pd
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analog_ui import show
old = saod2_prepare_structures(pd.DataFrame({"s": ["CCCO", "CCCN"], "y": [1., 2.]}), "s", "y").drop(columns=["structural_class_labels"])
restored = pd.read_csv(io.StringIO(old.to_csv(index=False)))
show({"status": "success", "algorithm_version": "3.8", "processed": restored}, "old")
'''
        app = AppTest.from_string(script).run()
        app.checkbox[1].check().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('статусы сохранены из SAOD 3.8' in element.value for element in app.caption))


if __name__ == '__main__':
    unittest.main()
