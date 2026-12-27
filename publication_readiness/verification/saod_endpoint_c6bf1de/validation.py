from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd,rdkit,scipy,sklearn
from modules.saod2_core import run_saod2_analysis
from modules.saod_endpoint_diagnostic import endpoint_comparisons
P=Path(__file__).resolve().parent;f=P/'validation.csv';d=pd.read_csv(f,dtype={'cas':str});alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
print('revision c6bf1de plus endpoint comparison',platform.python_version(),rdkit.__version__,scipy.__version__,sklearn.__version__,'input_sha256',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol_sha256',hashlib.sha256((P/'VALIDATION_PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
rows=[];details=[]
for name,b in d.groupby('group',sort=True):
 b=b.sort_values('carbon').copy();b['record_id']=[name+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);targets=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(b.value,[75,25])))
 cases=[('control',{})]
 for i,t in enumerate(targets):
  for mag in [.25,.5,1]:
   for sign in [-1,1]:cases.append((f'one_{i}_{sign*mag:+g}',{t:sign*mag*iqr}))
 cases.extend([('opposite',{targets[0]:iqr,targets[1]:-iqr}),('same',{targets[0]:iqr,targets[1]:iqr}),('swap',None)])
 for case,changes in cases:
  x=b.copy()
  if changes is None:x.loc[targets[0],'value'],x.loc[targets[1],'value']=x.loc[targets[1],'value'],x.loc[targets[0],'value'];target=set(targets)
  else:
   for k,v in changes.items():x.loc[k,'value']+=v
   target=set(changes)
  z=run_saod2_analysis(x.reset_index(drop=True),'smiles','value');assert z['status']=='success' and not z['errors'];status=z['suspicion'].set_index('record_id').final_status_code; flags=set(status[status.isin(alert)].index)
  own=z['own_series_details'];profiles=own[own.series_id.astype(str).str.startswith('profile::')];comp=endpoint_comparisons(profiles);assert len(comp)==2,(name,case,len(comp))
  prof=profiles[profiles.is_series_endpoint];standard=set()
  for r in prof.itertuples():
   if pd.notna(r.loo_training_score) and r.loo_training_score>=3:standard.add(str(r.record_ids))
  interval=set(comp.loc[comp.interval_score>=3,'record_ids'].astype(str))
  rec={'group':name,'case':case,'targets':len(target),'status_target':len(flags&target),'status_other':len(flags-target),'loo_target':len(standard&target),'loo_other':len(standard-target),'interval_target':len(interval&target),'interval_other':len(interval-target)}
  rows.append(rec);print(json.dumps(rec),flush=True)
  for item in comp.to_dict('records'):
   item.update(group=name,case=case,target=item['record_ids'] in target,status=status.get(item['record_ids'],''));details.append(item)
pd.DataFrame(rows).to_csv(P/'validation_results.csv',index=False);pd.DataFrame(details).to_csv(P/'validation_details.csv',index=False);print('PASS',flush=True)
