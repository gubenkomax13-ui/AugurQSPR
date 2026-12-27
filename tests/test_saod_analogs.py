import unittest

import pandas as pd
from modules.saod_analogs import compare, trends
from modules.saod2_core import run_saod2_analysis, saod2_prepare_structures


class Analogs(unittest.TestCase):
    def test_repeated_change_and_replicates(self):
        data = pd.DataFrame(dict(s=['CCCO','CCCN','CCCCO','CCCCN','OCCC'], y=[5,1,8,3,5]))
        prepared = saod2_prepare_structures(data,'s','y')
        pairs, nodes = compare(prepared)
        self.assertEqual(len(nodes),4)
        result = trends(pairs).set_index('change').loc['*N → *O']
        self.assertEqual((result.cores,result.up,result['median']), (2,2,4.5))
        self.assertTrue(pairs.loc[pairs.change.eq('*N → *O'),'relation'].eq('разные').all())
        self.assertTrue(trends(pairs.assign(conflict_a=True)).empty)

    def test_conditions_and_missing(self):
        data = pd.DataFrame(dict(s=['CCCO','CCCN','CCCF','CCCl'], y=[1,2,None,3],
                                 pH=[6,7,6,6],activity_unit=['a','a','a','b']))
        pairs, nodes = compare(saod2_prepare_structures(data,'s','y'))
        self.assertEqual(len(nodes),4)
        self.assertTrue(pairs.delta.isna().all())
        self.assertTrue(trends(pairs).empty)

    def test_empty_series(self):
        result=run_saod2_analysis(pd.DataFrame(dict(s=['C1CC1'],y=[1])),'s','y')
        self.assertEqual(result['status'],'success_no_series')
        self.assertEqual(result['suspicion'].final_status_code.tolist(),['UNCHECKABLE'])

    def test_supported_no_alert(self):
        data=pd.DataFrame(dict(s=['C'*n+'O' for n in range(2,12)],y=range(10)))
        result=run_saod2_analysis(data,'s','y')
        self.assertEqual(set(result['suspicion'].final_status_code),{'NO_ALERT'})
