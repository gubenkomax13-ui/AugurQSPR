import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from modules import saod_diagnostic_ui as ui


class DiagnosticCoverageTest(unittest.TestCase):
    @patch.object(ui, 'st')
    def test_partially_unavailable_scores_are_reported(self, st):
        st.checkbox.side_effect = [True, False]
        st.number_input.return_value = 3.0
        data = pd.DataFrame({'series_id': ['s'] * 4, 'record_ids': ['a', 'b', 'c', 'd'],
                             'loo_training_score': [4., np.nan, np.inf, 1.]})
        ui._show_experimental_loo(data, 'coverage')
        output = ' '.join(str(call.args[0]) for call in st.write.call_args_list + st.info.call_args_list)
        self.assertIn('без оценки: 2', output.lower())
        self.assertIn('оценено: 2', output.lower())
        shown = st.dataframe.call_args.args[0]
        self.assertEqual(shown['ID записей'].tolist(), ['a'])

    @patch.object(ui, 'st')
    def test_all_unavailable_are_not_described_as_zero_alerts(self, st):
        st.checkbox.return_value = True
        ui._show_experimental_loo(pd.DataFrame({'loo_training_score': [np.nan, np.inf]}), 'empty')
        output = ' '.join(str(call.args[0]) for call in st.write.call_args_list + st.info.call_args_list)
        self.assertIn('без оценки: 2', output.lower())
        self.assertFalse(st.dataframe.called)

    def test_framework_renders_coverage(self):
        from streamlit.testing.v1 import AppTest
        script = '''
import numpy as np
import pandas as pd
from modules.saod_diagnostic_ui import _show_experimental_loo
frame = pd.DataFrame({"series_id": ["s", "s"], "record_ids": ["a", "b"],
                      "loo_training_score": [4., np.nan]})
_show_experimental_loo(frame, "case")
'''
        app = AppTest.from_string(script).run()
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('оценено: 1; без оценки: 1' in element.value for element in app.markdown))


if __name__ == '__main__':
    unittest.main()
