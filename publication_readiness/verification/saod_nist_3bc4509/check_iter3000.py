import hashlib,json,platform
from pathlib import Path
import numpy as np,pandas as pd,rdkit
from sklearn.linear_model import TheilSenRegressor
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent
f=P/'nist_inputs.csv';s=pd.read_csv(f,dtype={'cas':str}); alerts={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
print('revision 3bc4509',platform.python_version(),rdkit.__version__,'input_sha256',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol_sha256',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
out=[];detail=[]
for name,b in s.groupby('group',sort=True):
 b=b.sort_values('carbon').copy()
 if len(b)<5:print('SKIP',name,len(b),flush=True);continue
 b['record_id']=[name+'_'+str(v) for v in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);targets=[ids[len(ids)//2-1],ids[len(ids)//2]];q=float(np.subtract(*np.percentile(b.value,[75,25])))
 cases=[('control',{})]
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
  z=run_saod2_analysis(d.reset_index(drop=True),'smiles','value');assert z['status']=='success' and not z['errors'],(z['status'],z['errors'])
  status=z['suspicion'].set_index('record_id').final_status_code; standard=set(status[status.isin(alerts)].index)
  own=z['own_series_details'];loo=set()
  if not own.empty and 'loo_training_score' in own:
   for r in own.itertuples():
    if pd.notna(r.loo_training_score) and r.loo_training_score>=3:loo.update(str(r.record_ids).split(', '))
  x=d.carbon.to_numpy(float);y=d.value.to_numpy(float);score={}
  for j,k in enumerate(ids):
   keep=np.arange(len(ids))!=j;xx=x[keep].reshape(-1,1);yy=y[keep];model=TheilSenRegressor(random_state=42, max_iter=3000).fit(xx,yy);res=yy-model.predict(xx);scale=max(1.4826*np.median(np.abs(res-np.median(res))),.02*np.ptp(yy),.05);score[k]=abs(y[j]-model.predict([[x[j]]])[0])/scale
  robust={k for k,v in score.items() if v>=3}
  row=dict(group=name,case=case,targets=len(target),robust_target=len(robust&target),robust_other=len(robust-target),saod_target=len(standard&target),saod_other=len(standard-target),loo_target=len(loo&target),loo_other=len(loo-target));out.append(row);print(json.dumps(row),flush=True)
  for k in ids:detail.append(dict(group=name,case=case,record_id=k,target=k in target,score=score[k],status=status.get(k,''),loo_flag=k in loo))
pd.DataFrame(out).to_csv(P/'results_iter3000.csv',index=False);pd.DataFrame(detail).to_csv(P/'details_iter3000.csv',index=False);print('PASS',flush=True)
