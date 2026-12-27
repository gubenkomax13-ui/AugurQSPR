from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from modules.saod2_core import run_saod2_analysis
from modules.saod_endpoint_diagnostic import endpoint_comparisons
from robust_inner import robust_inner_scores
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;f=P/'external.csv';b=pd.read_csv(f).sort_values('carbon').copy();b['record_id']=['NIST_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);ends=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(b.value,[75,25])));alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
print('input',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol',hashlib.sha256((P/'EXTERNAL_PROTOCOL.md').read_bytes()).hexdigest(),'iqr',iqr,flush=True)
cases=[('control',{})]
for i,t in enumerate(ends):
 for mag in [.25,.5,1]:
  for sign in [-1,1]:cases.append((f'end_{i}_{sign*mag:+g}',{t:sign*mag*iqr}))
cases.extend([('opposite',{ends[0]:iqr,ends[1]:-iqr}),('same',{ends[0]:iqr,ends[1]:iqr}),('swap',None)])
for j,k in enumerate(ids[1:-1]):
 for sign in [-1,1]:cases.append((f'inside_{j}_{sign:+g}',{k:sign*iqr}))
rows=[];details=[]
for case,changes in cases:
 d=b.copy()
 if changes is None:d.loc[ends[0],'value'],d.loc[ends[1],'value']=d.loc[ends[1],'value'],d.loc[ends[0],'value'];target=set(ends)
 else:
  for k,v in changes.items():d.loc[k,'value']+=v
  target=set(changes)
 z=run_saod2_analysis(d.reset_index(drop=True),'smiles','value');assert z['status']=='success' and not z['errors'],(case,z['status'],z['errors']);status=z['suspicion'].set_index('record_id').final_status_code;flags=set(status[status.isin(alert)].index)
 own=z['own_series_details'];prof=own[own.series_id.astype(str).str.startswith('profile::')]; assert len(prof)==len(ids)
 methods={'dual':dual_endpoint_scores(prof),'robust':robust_inner_scores(prof),'interval':endpoint_comparisons(prof)};assert all(len(x)==2 for x in methods.values())
 loo=set(prof.loc[prof.is_series_endpoint & prof.loo_training_score.ge(3),'record_ids'].astype(str));r={'case':case,'target_endpoints':len(target&set(ends)),'saod_target':len(flags&target&set(ends)),'saod_other':len((flags&set(ends))-target),'loo_target':len(loo&target),'loo_other':len(loo-target),'interior_loo_conflict':bool(prof.loc[~prof.is_series_endpoint,'loo_training_score'].ge(3).any())}
 for k,t in methods.items():
  column='interval_score' if k=='interval' else 'score';found=set(t.loc[t[column].ge(3),'record_ids'].astype(str));r[k+'_target']=len(found&target);r[k+'_other']=len(found-target)
  if k=='robust':
   a,bb=t.iloc[0],t.iloc[1];r['robust_opposite_pair']=bool(a.score>=3 and bb.score>=3 and a.signed_residual*bb.signed_residual<0);r['robust_unopposed_pair']=r['robust_opposite_pair'] and not r['interior_loo_conflict']
 rows.append(r);print(json.dumps(r),flush=True)
 for rr in prof.itertuples():details.append(dict(case=case,record_id=rr.record_ids,target=rr.record_ids in target,loo_score=rr.loo_training_score,endpoint=rr.is_series_endpoint,status=status.get(rr.record_ids,'')))
pd.DataFrame(rows).to_csv(P/'external_results.csv',index=False);pd.DataFrame(details).to_csv(P/'external_details.csv',index=False);print('PASS',flush=True)
