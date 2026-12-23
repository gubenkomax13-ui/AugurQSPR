from modules import qspr_core as c,validation_extensions_core as v,spectra_core as s
import numpy as np,pandas as pd,time,io,joblib,traceback
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold,cross_val_predict,LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(42)
X=rng.normal(size=(30,4)); y=X[:,0]*2+X[:,1]**2
p=dict(gep_population_size=20,gep_generations=2,gp_population_size=20,gp_generations=2,random_seed=42)
for k,fn,cv in [('k',c.qspr_kfold_validation,KFold(5,shuffle=True,random_state=42)),('loo',c.qspr_loo_validation,LeaveOneOut()),('repeat',v.repeated_kfold_validation,None),('hold',c.qspr_holdout_validation,None)]:
 try:
  r=fn(X,y,'Ridge')
  print(k,list(r)[:25] if isinstance(r,dict) else str(r)[:120])
  if cv is not None:
   a=cross_val_predict(make_pipeline(StandardScaler(),Ridge()),X,y,cv=cv)
   for key,val in r.items():
    if isinstance(val,np.ndarray) and val.size==30:print(k,key,np.max(abs(val.ravel()-a)))
 except Exception:traceback.print_exc(limit=2)
print('perm',str(v.fixed_holdout_permutation_test(Ridge(),{'alpha':[1.]},X[:24],y[:24],np.arange(24)//3,X[24:],y[24:],n_permutations=5))[:220])
for step in [1,2,3,0.1,0.3]:
 g,z=s.spectral_interpolate_to_grid(pd.DataFrame(dict(wavenumber=[20,0],intensity=[40,0])),0,10,step)
 print('grid',step,g[-1],max(abs(z-2*g)))
for name in sum(c.qspr_available_model_options().values(),[]):
 t=time.perf_counter()
 try:
  model=c.qspr_create_regression_model(name,30,4,p)
  pipe=c.qspr_make_model_pipeline(model,scale=True)
  pipe.fit(X,y)
  a=pipe.predict(X).ravel()
  f=io.BytesIO();joblib.dump(pipe,f);f.seek(0)
  b=joblib.load(f).predict(X[::-1]).ravel()[::-1]
  print('model',name,len(a),np.isfinite(a).all(),np.max(abs(a-b)),round(time.perf_counter()-t,3))
 except Exception as e:print('FAIL',name,repr(e)[:250])
