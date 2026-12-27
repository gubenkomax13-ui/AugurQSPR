import unittest
import numpy as np
import pandas as pd
from modules.saod_endpoint_diagnostic import endpoint_comparisons

def make(points):
    x=np.arange(5,dtype=float)
    rows=[]
    for i in range(5):
        m=x!=x[i]
        linear=np.polyfit(x[m],np.array(points)[m],1)
        rows.append(dict(series_id='one',record_ids=f'r{i}',names=f'n{i}',series_coordinate=x[i],
                         property_value=points[i],loo_expected_from_own_series=np.polyval(linear,x[i]),
                         loo_training_scale=1.0,is_series_endpoint=i in (0,4),
                         coordinate_metric_role='coarse_numeric_descriptor'))
    return pd.DataFrame(rows)

class EndpointComparisons(unittest.TestCase):
    def test_quadratic_and_single_endpoint_error(self):
        clean=make([0.,1.,4.,9.,16.])
        result=endpoint_comparisons(clean).set_index('record_ids')
        self.assertAlmostEqual(result.loc['r0','quadratic_prediction'],0)
        self.assertAlmostEqual(result.loc['r0','interval_score'],0)
        changed=clean.copy()
        changed.loc[0,'property_value']=10
        out=endpoint_comparisons(changed).set_index('record_ids')
        self.assertAlmostEqual(out.loc['r0','linear_prediction'],result.loc['r0','linear_prediction'])
        self.assertAlmostEqual(out.loc['r0','quadratic_prediction'],result.loc['r0','quadratic_prediction'])
        self.assertAlmostEqual(out.loc['r0','interval_score'],10)

    def test_affine_scaling_and_order(self):
        data=make([1.,2.,3.1,4.4,6.])
        a=endpoint_comparisons(data).sort_values('record_ids').reset_index(drop=True)
        data['property_value']=2*data.property_value+10
        data['loo_expected_from_own_series']=2*data.loo_expected_from_own_series+10
        data['loo_training_scale']*=2
        b=endpoint_comparisons(data.iloc[::-1]).sort_values('record_ids').reset_index(drop=True)
        np.testing.assert_allclose(a.interval_score,b.interval_score,rtol=1e-10,atol=1e-10)

    def test_refuses_ordinal_duplicate_and_invalid(self):
        data=make([1.,2.,3.,4.,5.])
        data['coordinate_metric_role']='ordinal_category_not_metric_distance'
        self.assertTrue(endpoint_comparisons(data).empty)
        data=make([1.,2.,3.,4.,5.]);data.loc[2,'series_coordinate']=1
        self.assertTrue(endpoint_comparisons(data).empty)
        data=make([1.,2.,3.,4.,5.]);data.loc[0,'loo_training_scale']=float('nan')
        self.assertEqual(len(endpoint_comparisons(data)),1)
        self.assertTrue(endpoint_comparisons(pd.DataFrame()).empty)

    def test_restored_endpoint_flags_are_not_assumed_true(self):
        data=make([1.,2.,3.,4.,5.])
        data['is_series_endpoint']=data['is_series_endpoint'].astype(object)
        data.loc[0,'is_series_endpoint']='False'
        data.loc[4,'is_series_endpoint']='True'
        self.assertEqual(endpoint_comparisons(data).record_ids.tolist(), ['r4'])
        data.loc[0,'is_series_endpoint']=pd.NA
        self.assertEqual(endpoint_comparisons(data).record_ids.tolist(), ['r4'])
