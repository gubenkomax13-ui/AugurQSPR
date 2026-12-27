import hashlib,json,platform,warnings
from pathlib import Path
import numpy as np,pandas as pd,rdkit,scipy
from scipy.stats import theilslopes
from sklearn.linear_model import TheilSenRegressor
from sklearn.exceptions import ConvergenceWarning
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent;f=P/'ester_independent.csv';s=pd.read_csv(f,dtype={'cas':str});alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
print('revision 74ab0a1 plus SAOD 3.8',platform.python_version(),rdkit.__version__,'scipy',scipy.__version__,'sha input',hashlib.sha256(f.read_bytes()).hexdigest(),'sha protocol',hashlib.sha256((P/'ESTER_PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
rows=[];details=[]
for group,b in s.groupby('group'):
 b=b.sort_values('carbon').copy(); b['record_id']=[group+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);targets=[ids[1],ids[2]];q=float(np.subtract(*np.percentile(b.value,[75,25])));cases=[('control',{})]
 for i,t in enumerate(targets):
  for mag in [.25,.5,1]:
   for sign in [-1,1]:cases.append((f'one_{i}_{sign*mag:+g}',{t:sign*mag*q}))
 cases.extend([('opposite',{targets[0]:q,targets[1]:-q}),('same',{targets[0]:q,targets[1]:q}),('swap',None)])
 for case,changes in cases:
  d=b.copy()
  if changes is None:d.loc[targets[0],'value'],d.loc[targets[1],'value']=d.loc[targets[1],'value'],d.loc[targets[0],'value'];target=set(targets)
  else:
   for k,v in changes.items():d.loc[k,'value']+=v
   target=set(changes)
  z=run_saod2_analysis(d.reset_index(drop=True),'smiles','value');assert z['status'] in ('success','success_no_series') and not z['errors'],(z['status'],z['errors'])
  statuses=z['suspicion'].set_index('record_id').final_status_code;standard=set(statuses[statuses.isin(alert)].index);own=z['own_series_details'];loo=set();loo_available=set()
  if not own.empty and 'loo_training_score' in own:
   for r in own.itertuples():
    if pd.notna(r.loo_training_score):
     loo_available.update(str(r.record_ids).split(', '))
     if r.loo_training_score>=3:loo.update(str(r.record_ids).split(', '))
  x=d.carbon.to_numpy(float);y=d.value.to_numpy(float);scores={'sklearn':{},'scipy':{}};warnings_count=0
  for j,k in enumerate(ids):
   keep=np.arange(len(ids))!=j; xx=x[keep];yy=y[keep]
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always',ConvergenceWarning);mod=TheilSenRegressor(random_state=42,max_iter=3000).fit(xx[:,None],yy)
   failed=any(isinstance(w.message,ConvergenceWarning) for w in ws);warnings_count+=int(failed)
   if not failed:
    res=yy-mod.predict(xx[:,None]);scale=max(1.4826*np.median(abs(res-np.median(res))),.02*np.ptp(yy),.05);scores['sklearn'][k]=abs(y[j]-mod.predict([[x[j]]])[0])/scale
   slope,intercept,_,_=theilslopes(yy,xx,method='separate');res=yy-(intercept+slope*xx);scale=max(1.4826*np.median(abs(res-np.median(res))),.02*np.ptp(yy),.05);scores['scipy'][k]=abs(y[j]-(intercept+slope*x[j]))/scale
  row=dict(group=group,case=case,targets=len(target),saod_target=len(standard&target),saod_other=len(standard-target),loo_target=len(loo&target),loo_other=len(loo-target),loo_target_available=len(loo_available&target),sklearn_unconverged=warnings_count)
  for method,values in scores.items():
   marked={k for k,v in values.items() if v>=3};row[method+'_target']=len(target&marked);row[method+'_other']=len(marked-target);row[method+'_target_available']=len(target&values.keys())
  rows.append(row);print(json.dumps(row),flush=True)
  for k in ids:details.append({'group':group,'case':case,'record_id':k,'target':k in target,'saod_status':statuses.get(k,''),'loo_available':k in loo_available,'loo_flag':k in loo,'sklearn_score':scores['sklearn'].get(k,np.nan),'scipy_score':scores['scipy'][k]})
pd.DataFrame(rows).to_csv(P/'ester_independent_results.csv',index=False);pd.DataFrame(details).to_csv(P/'ester_independent_details.csv',index=False);print('PASS',flush=True)
