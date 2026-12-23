import time,joblib,numpy as np,pandas as pd
from modules import prognostic_model_core as m,qspr_core as c
p=joblib.load('prognostic_models/model_prognostic_latest.pkl')
m.qspr_prog_load_saved_package_to_session(p)
start=time.perf_counter()
original=c.QSPRSymbolicRegressor.fit
calls=0
def timed(self,*args,**kwargs):
 global calls
 r=original(self,*args,**kwargs)
 calls+=1
 if calls%10==0 or calls==1:print('fit',calls,time.perf_counter()-start)
 return r
c.QSPRSymbolicRegressor.fit=timed
full=m.uncertainty_full_analysis
def checked(**kw):
 result=full(**kw)
 print('bootstrap',result['bootstrap']['successful'],result['bootstrap']['failed'])
 print(result['table'].to_string())
 return result
m.uncertainty_full_analysis=checked
out=m.qspr_prog_predict_from_matrix(p['X_train_raw'][:2],pd.DataFrame({'id':[0,1]}),p['target_col'])[0]
print('total',calls,time.perf_counter()-start,out.iloc[:,:4].to_dict(),m.st.session_state.prediction_uncertainty_result.get('error'))
