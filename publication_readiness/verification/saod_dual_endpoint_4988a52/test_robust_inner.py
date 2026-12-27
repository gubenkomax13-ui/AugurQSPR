import unittest
import numpy as np,pandas as pd
from robust_inner import robust_inner_scores

def frame():
 x=np.arange(7,dtype=float)
 return pd.DataFrame({'series_id':'one','record_ids':[f'r{i}' for i in range(7)],'series_coordinate':x,
                      'property_value':2*x+10,'is_series_endpoint':[True,False,False,False,False,False,True],
                      'coordinate_metric_role':'coarse_numeric_descriptor'})

class RobustInnerTests(unittest.TestCase):
 def test_both_endpoints_excluded_from_prediction(self):
  d=frame();base=robust_inner_scores(d).set_index('record_ids')
  d.loc[0,'property_value']+=10;d.loc[6,'property_value']-=10
  out=robust_inner_scores(d).set_index('record_ids')
  np.testing.assert_allclose(base.predicted,out.predicted,atol=1e-10)
  np.testing.assert_allclose(base.training_scale,out.training_scale,atol=1e-10)
  self.assertGreater(out.loc['r0','score'],3);self.assertGreater(out.loc['r6','score'],3)
 def test_numeric_invariance(self):
  d=frame();d.loc[0,'property_value']+=1
  a=robust_inner_scores(d).sort_values('record_ids').reset_index(drop=True)
  d['property_value']=3*d.property_value+7
  b=robust_inner_scores(d.iloc[::-1]).sort_values('record_ids').reset_index(drop=True)
  np.testing.assert_allclose(a.predicted*3+7,b.predicted,atol=1e-10)
  np.testing.assert_allclose(a.score,b.score,atol=1e-10)
 def test_no_unsupported_or_short_input(self):
  d=frame().iloc[:6].copy();self.assertTrue(robust_inner_scores(d).empty)
  d=frame();d.loc[1,'series_coordinate']=0;self.assertTrue(robust_inner_scores(d).empty)
  d=frame();d['coordinate_metric_role']='ordinal_category_not_metric_distance';self.assertTrue(robust_inner_scores(d).empty)
  d=frame();d.loc[3,'property_value']=np.nan;self.assertTrue(robust_inner_scores(d).empty)
if __name__=='__main__':unittest.main()
