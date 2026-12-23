import numpy as np
from sklearn.dummy import DummyRegressor
from modules import qspr_core as c
x=np.arange(5.)[:,None];y=x.ravel()
for factor in [1.,1e-170,1e160]:
 r=c.qspr_metrics(y*factor,(y+1)*factor)
 print('metrics',factor,r['R2'],r['RMSE'])
models={k:(DummyRegressor(strategy='constant',constant=v).fit(x,y),None) for k,v in [('a',1.),('b',7.)]}
for names in [['a','b'],['a','b','a'],['a']]:
 try:print('consensus',names,c.qspr_consensus_predictions(models,x[:1],model_names=names).iloc[0,:4].to_dict())
 except ValueError as e:
  assert names==['a','b','a'] and 'unique' in str(e)
  print('duplicate rejected',e)
from modules.validation_extensions_core import prediction_interval_holdout_coverage
for n in [8,24]:
 z=np.arange(n,dtype=float)
 r=prediction_interval_holdout_coverage(z[:,None],z**2,'Ridge',confidence=.90)
 print('interval',n,r['calibration_status'],r['radius'],r['coverage'],r['coverage_gap'])
