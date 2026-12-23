import numpy as np,pandas as pd,traceback
from modules import qspr_core as c,prediction_uncertainty as u
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import KNeighborsRegressor
df=pd.DataFrame({'SMILES':['CCO','CC'],'xtb_reference':[123.,456.]})
for name in ['xtb_reference','xtb_energy_hartree','y']:
 try:
  t,r=c.qspr_calc_xtb_descriptors_dataframe(df.rename(columns={'xtb_reference':name}),'SMILES',target_col=name)
  print('target',name,'present',name in t,'features',[(k,t[k].tolist()) for k in r['descriptor_cols'] if 'energy_hartree' in k or 'reference' in k],r['status_counts'])
 except Exception:traceback.print_exc()
x=np.repeat(np.arange(6.),4)[:,None];y=x.ravel()
smiles=['C'*(int(a)+1) for a in y]
model=KNeighborsRegressor(n_neighbors=1).fit(x,y)
result=u.uncertainty_full_analysis(model,None,x,y,x[:1],train_smiles=smiles,query_smiles=['C'],cv=4,n_bootstrap=3)
print('calibration',result['table'].filter(regex='conformal|prediction').to_dict(), 'grouped errors',np.abs(u.uncertainty_oof_predictions(model,None,x,y,cv=4,groups=smiles)-y))
for w in [None,0]:
 entries={'a':{'model':DummyRegressor(strategy='constant',constant=1.).fit(x,y)}}
 if w==0:entries['b']={'model':DummyRegressor(strategy='constant',constant=101.).fit(x,y)}
 print('weight',w,u.uncertainty_model_consensus(entries,x[:1],weights={'a':1.,'b':0.}))
for m in ['GFN1-xTB','GFN2-xTB']:
 t,r=c.qspr_calc_xtb_descriptors_dataframe(df,'SMILES',method=m)
 print('methods',m,t['xtb_energy_hartree@bohr_v1'].tolist(),r['descriptor_cols'][:3])
