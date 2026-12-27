import unittest
import numpy as np
import pandas as pd
from pair_hypotheses import pair_hypotheses

def rows():
 x=np.arange(7,dtype=float)
 return pd.DataFrame(dict(record_ids=[f'r{i}' for i in range(7)],series_coordinate=x,
                          property_value=3*x+2,loo_training_score=np.arange(7,dtype=float),
                          coordinate_metric_role=['coarse_numeric_descriptor']*7))
class PairResearchTests(unittest.TestCase):
 def test_pair_error_ignores_omitted_values(self):
  d=rows();base=pair_hypotheses(d).set_index(['first','second'])
  d.loc[0,'property_value']+=100;d.loc[6,'property_value']-=100
  after=pair_hypotheses(d).set_index(['first','second'])
  self.assertAlmostEqual(base.loc[('r0','r6'),'cross_validation_error'],after.loc[('r0','r6'),'cross_validation_error'])
 def test_line_has_all_pairs_tied(self):
  h=pair_hypotheses(rows());self.assertEqual(len(h),21)
  self.assertTrue((h.hypothesis_rank==1).all())
  self.assertTrue((h.hypothesis_tie_size==21).all())
 def test_order_and_affine_invariance(self):
  d=rows();a=pair_hypotheses(d).sort_values(['first','second']).reset_index(drop=True)
  d.property_value=3*d.property_value+10
  b=pair_hypotheses(d.iloc[::-1]).sort_values(['first','second']).reset_index(drop=True)
  np.testing.assert_array_equal(a.hypothesis_rank,b.hypothesis_rank)
  np.testing.assert_array_equal(a.baseline_rank,b.baseline_rank)
 def test_missing_duplicate_short_or_ordinal_refused(self):
  d=rows();self.assertTrue(pair_hypotheses(d.iloc[:4]).empty)
  d=rows();d.loc[1,'series_coordinate']=0;self.assertTrue(pair_hypotheses(d).empty)
  d=rows();d.loc[1,'loo_training_score']=np.nan;self.assertTrue(pair_hypotheses(d).empty)
  d=rows();d['coordinate_metric_role']='ordinal_category_not_metric_distance';self.assertTrue(pair_hypotheses(d).empty)
if __name__=='__main__':unittest.main()
