import unittest
import numpy as np
import pandas as pd
from modules.saod2_core import run_saod2_analysis, saod3_step_review

class LOODiagnostic(unittest.TestCase):
    def inputs(self):
        return pd.DataFrame({'record_id':[f'r{i}' for i in range(7)], 's':['C'*n+'N' for n in range(2,9)], 'y':[-4.50,-4.39,-4.24,-4.09,-3.95,-3.79,-3.65]})
    def test_multiple_changes_order_and_affine(self):
        frame=self.inputs(); frame.loc[2,'y']+=.89;frame.loc[3,'y']-=.89
        results=[]
        for data in (frame,frame.sample(frac=1,random_state=137),frame.assign(y=2*frame.y+10)):
            r=run_saod2_analysis(data,'s','y');self.assertEqual(r['errors'],[])
            points=r['own_series_details'].set_index('record_ids').sort_index()
            self.assertEqual(len(points),7);self.assertTrue(points.loo_training_score.notna().all())
            results.append((points.loo_training_score,r['suspicion'].set_index('record_id').final_status_code.sort_index()))
        np.testing.assert_allclose(results[0][0],results[1][0]);np.testing.assert_allclose(results[0][0],results[2][0],rtol=1e-9,atol=1e-9)
        pd.testing.assert_series_equal(results[0][1],results[1][1]);pd.testing.assert_series_equal(results[0][1],results[2][1])
        self.assertTrue((results[0][0].loc[['r2','r3']]>=3).all())
    def test_short_series_returns_no_score(self):
        r=run_saod2_analysis(self.inputs().iloc[:4],'s','y');points=r['own_series_details']
        self.assertEqual(r['errors'],[]);self.assertEqual(len(points),4)
        self.assertTrue(points.loo_training_score.isna().all())
    def test_missing_value_not_scored(self):
        frame=self.inputs();frame.loc[2,'y']=np.nan;r=run_saod2_analysis(frame,'s','y')
        self.assertEqual(r['errors'],[]);points=r['own_series_details']
        self.assertNotIn('r2',set(points.record_ids))
    def test_ordinal_coordinate_is_not_given_numeric_score(self):
        details = pd.DataFrame({
            'series_id': ['s'] * 5, 'series_coordinate': range(5),
            'coordinate_metric_role': ['ordinal_category_not_metric_distance'] * 5,
            'property_value': range(5), 'loo_own_series_residual': [1.] * 5,
            'own_series_status': ['согласовано'] * 5,
            '_record_identity': [(str(i),) for i in range(5)],
        })
        suspicion = pd.DataFrame({
            'record_id': [str(i) for i in range(5)],
            'final_status': ['почти непроверяемое'] * 5,
        })
        _, result = saod3_step_review(suspicion, pd.DataFrame(), details, pd.DataFrame())
        self.assertTrue(result.loo_training_score.isna().all())
