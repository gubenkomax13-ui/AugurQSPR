import numpy as np,pandas as pd,io
from modules import qspr_core as c
for cols in [['A','A','A_2'],['A','A_2','A'],['a','a','a__2']]:
 print('rename',cols,str(c.qspr_rename_duplicate_columns(pd.DataFrame([[1,2,3]],columns=cols)))[:150])
for vals in [['1,25','-0,1','1e-2','1.5'],['001','-2','0','3']]:
 print('numeric',vals,c.qspr_to_numeric(pd.Series(vals,index=[1,1,2,2])).tolist())
for x in [np.arange(4).reshape(2,2),np.arange(4).reshape(4,1)]:
 try:
  r=c.qspr_prediction_table(x,np.arange(4))
  print('table',x.shape,pd.read_csv(io.BytesIO(c.qspr_csv_download_bytes(r))).shape)
 except Exception as e:print(e)
for n in range(2,102):
 rng=np.random.default_rng(n)
 x,y=rng.normal(size=(2,n))
 r=c.qspr_metrics(x,y)
 np.testing.assert_allclose([r['MAE'],r['RMSE'],r['R2']],[sum(abs(x-y))/n,np.linalg.norm(x-y)/np.sqrt(n),1-sum((x-y)**2)/sum((x-x.mean())**2)],atol=1e-12)
print('100 passed')
