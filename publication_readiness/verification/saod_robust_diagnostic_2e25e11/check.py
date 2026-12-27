import json,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,rdkit
from sklearn.linear_model import TheilSenRegressor
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent; R=P.parents[2];I=R/'publication_readiness/benchmark_rc1/inputs'; cfg=json.loads((P.parent/'saod_multi_loo_88552fd/manifest.json').read_text(encoding='utf8'))['panels'];out=[];details=[];alerts={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
print('revision 2e25e11',platform.python_version(),rdkit.__version__,'protocol',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
for name in ['ketone_FreeSolv','ketone_ESOL']:
 c=cfg[name]; path=I/(c['source']+'.csv');assert hashlib.sha256(path.read_bytes()).hexdigest()==c['sha256'];prop={'FreeSolv':'expt','ESOL':'measured log solubility in mols per litre'}[c['source']];src=pd.read_csv(path).iloc[c['positions']].copy();src['record_id']=[f"{c['source']}_{i:05}" for i in c['positions']];src['compound_id']=src.record_id;src=src.set_index('record_id',drop=False);targets=c['targets'];q=c['iqr'];cases=[('control',{}),('first_up',{targets[0]:q}),('first_down',{targets[0]:-q}),('second_up',{targets[1]:q}),('second_down',{targets[1]:-q}),('opposite',{targets[0]:2*q,targets[1]:-2*q}),('swap',None)]
 for case,changes in cases:
  d=src.copy()
  if changes is None:d.loc[targets[0],prop],d.loc[targets[1],prop]=d.loc[targets[1],prop],d.loc[targets[0],prop]; target=set(targets)
  else:
   for k,v in changes.items():d.loc[k,prop]+=v
   target=set(changes)
  z=run_saod2_analysis(d.reset_index(drop=True),'smiles',prop);assert z['status']=='success' and not z['errors'];status=z['suspicion'].set_index('record_id').final_status_code;std=set(status[status.isin(alerts)].index);frame=z['own_series_details'];series=frame[frame.series_id.eq(c['series'])].sort_values('series_coordinate');loo=set();scores={}
  for r in series.itertuples():
   if pd.notna(r.loo_training_score) and r.loo_training_score>=3:loo.update(str(r.record_ids).split(', '))
  x=series.series_coordinate.to_numpy(float); y=series.property_value.to_numpy(float); ids=series.record_ids.astype(str).tolist()
  if len(ids)>=4 and len(set(x))==len(x):
   for j,k in enumerate(ids):
    mask=np.arange(len(ids))!=j; model=TheilSenRegressor(random_state=42).fit(x[mask].reshape(-1,1),y[mask]);res=y[mask]-model.predict(x[mask].reshape(-1,1));scale=max(1.4826*np.median(np.abs(res-np.median(res))),.02*np.ptp(y[mask]),.05);scores[k]=abs(y[j]-model.predict([[x[j]]])[0])/scale
  robust={k for k,v in scores.items() if v>=3}; row={'panel':name,'case':case,'targets':len(target),'available_targets':len(target&scores.keys()),'robust_target':len(target&robust),'robust_other':len(robust-target),'saod_target':len(target&std),'saod_other':len(std-target),'loo_target':len(target&loo),'loo_other':len(loo-target)};out.append(row);print(json.dumps(row),flush=True)
  for k in d.index:details.append({'panel':name,'case':case,'record_id':k,'target':k in target,'score':scores.get(k,np.nan),'saod_code':status.get(k,''),'loo_flag':k in loo})
pd.DataFrame(out).to_csv(P/'results.csv',index=False);pd.DataFrame(details).to_csv(P/'details.csv',index=False);print('PASS',flush=True)
