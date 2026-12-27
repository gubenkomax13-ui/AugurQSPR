from pathlib import Path
import hashlib,json,platform,sys
import numpy as np,pandas as pd,rdkit,scipy,sklearn
from modules.saod2_core import run_saod2_analysis
from modules.saod_endpoint_diagnostic import endpoint_comparisons
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;D=P.parent
files=[D/'saod_ester_25c1f0c/inputs.csv',D/'saod_simple_series_74ab0a1/independent.csv',D/'saod_simple_series_74ab0a1/ester_independent.csv',D/'saod_endpoint_c6bf1de/validation.csv']
for f in files:print('INPUT',str(f),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
print('CODE 4988a52 + exploratory',platform.python_version(),rdkit.__version__,scipy.__version__,sklearn.__version__,'protocol',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
all_data=pd.concat([pd.read_csv(f,dtype={'cas':str}) for f in files],ignore_index=True)
rows=[];details=[];alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
for name,b in all_data.groupby('group',sort=True):
 b=b.sort_values('carbon').copy();b['record_id']=[name+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);ends=[ids[0],ids[-1]];mid=ids[len(ids)//2];iqr=float(np.subtract(*np.percentile(b.value,[75,25])));cases=[('control',{})]
 for i,t in enumerate(ends):
  for mag in [.25,.5,1]:
   for sign in [-1,1]:cases.append((f'endpoint_{i}_{sign*mag:+g}',{t:sign*mag*iqr}))
 cases.extend([('opposite',{ends[0]:iqr,ends[1]:-iqr}),('same',{ends[0]:iqr,ends[1]:iqr}),('swap',None),('interior_up',{mid:iqr}),('interior_down',{mid:-iqr}),('endpoint_and_interior',{ends[0]:iqr,mid:iqr})])
 for case,changes in cases:
  x=b.copy()
  if changes is None:x.loc[ends[0],'value'],x.loc[ends[1],'value']=x.loc[ends[1],'value'],x.loc[ends[0],'value'];target=set(ends)
  else:
   for k,v in changes.items():x.loc[k,'value']+=v
   target=set(changes)
  z=run_saod2_analysis(x.reset_index(drop=True),'smiles','value');assert z['status']=='success' and not z['errors'],(name,case,z['status'],z['errors'])
  st=z['suspicion'].set_index('record_id').final_status_code;flags=set(st[st.isin(alert)].index)
  own=z['own_series_details'];profile=own[own.series_id.astype(str).str.startswith('profile::')]
  a=endpoint_comparisons(profile);s=dual_endpoint_scores(profile);assert len(a)==2 and len(s)==2,(name,case,len(a),len(s))
  baseline=set(profile.loc[profile.is_series_endpoint & profile.loo_training_score.ge(3),'record_ids'].astype(str))
  interval=set(a.loc[a.interval_score.ge(3),'record_ids'].astype(str));dual=set(s.loc[s.score.ge(3),'record_ids'].astype(str));end_targets=target & set(ends)
  r={'panel':name,'case':case,'targets_all':len(target),'endpoint_targets':len(end_targets),'status_target':len(flags&end_targets),'status_other_end':len((flags & set(ends))-target),'loo_target':len(baseline&end_targets),'loo_other_end':len(baseline-target),'interval_target':len(interval&end_targets),'interval_other_end':len(interval-target),'dual_target':len(dual&end_targets),'dual_other_end':len(dual-target)}
  rows.append(r);print(json.dumps(r),flush=True)
  for v in s.to_dict('records'):
   match=profile[profile.record_ids.astype(str)==v['record_ids']].iloc[0];v.update(panel=name,case=case,target=v['record_ids'] in target,loo_score=match['loo_training_score'],status=st.get(v['record_ids'],''));details.append(v)
pd.DataFrame(rows).to_csv(P/'results.csv',index=False);pd.DataFrame(details).to_csv(P/'details.csv',index=False);print('PASS',flush=True)
