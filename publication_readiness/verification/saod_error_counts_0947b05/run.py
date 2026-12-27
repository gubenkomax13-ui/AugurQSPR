from pathlib import Path
from itertools import combinations
import hashlib, json, platform, sys
import numpy as np, pandas as pd, rdkit, scipy, sklearn
from modules.saod2_core import run_saod2_analysis

P=Path(__file__).resolve().parent
mode=sys.argv[2] if len(sys.argv)>2 else ''
files=[P/'sensitivity_inputs.csv'] if mode=='sensitivity' else [P/'local_inputs.csv'] if mode=='local' else [P/'inputs.csv',P/'followup_inputs.csv']
print('base 0947b05',platform.python_version(),rdkit.__version__,scipy.__version__,sklearn.__version__,flush=True)
for f in files+[P/'PROTOCOL.md',P/'FOLLOWUP_PROTOCOL.md']+([P/'SENSITIVITY_PROTOCOL.md'] if mode=='sensitivity' else [P/'LOCAL_PROPERTY_PROTOCOL.md'] if mode=='local' else []):
 print('SHA256',f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
rows=[]; details=[]

def loss(x,y,excluded):
 keep=~np.isin(np.arange(len(x)),list(excluded)); xx=x[keep]; yy=y[keep]; errors=[]
 for i in range(len(xx)):
  mask=np.arange(len(xx))!=i
  fit=np.polyfit(xx[mask],yy[mask],1); errors.append(abs(yy[i]-np.polyval(fit,xx[i])))
 return float(np.median(errors))

for name,b in data.groupby('group',sort=True):
 b=b.sort_values('carbon').copy(); n=len(b)
 if n<5:
  rows.append(dict(panel=name,case='unavailable',n=n,reason='fewer than five verified values'));print('SKIP',name,n,flush=True);continue
 b['record_id']=[f'{name}_{v}' for v in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False)
 ids=list(b.index);q=float(np.subtract(*np.percentile(b.value,[75,25])))
 if q<=0: rows.append(dict(panel=name,case='unavailable',n=n,reason='zero IQR'));continue
 mid=ids[n//2];cases=[('control',{}),('single_end',{ids[0]:q}),('single_inner',{mid:q}),('opposite',{ids[0]:q,ids[-1]:-q}),('same',{ids[0]:q,ids[-1]:q}),('inner_pair',{ids[1]:q,ids[-2]:-q}),('end_and_inner',{ids[0]:q,mid:-q}),('swap',None)]
 for case,changes in cases:
  d=b.copy()
  if changes is None:
   if d.loc[ids[0],'value']==d.loc[ids[-1],'value']:
    rows.append(dict(panel=name,case=case,n=n,reason='equal swapped values'));continue
   d.loc[ids[0],'value'],d.loc[ids[-1],'value']=d.loc[ids[-1],'value'],d.loc[ids[0],'value']; target={ids[0],ids[-1]}
  else:
   for k,v in changes.items():d.loc[k,'value']+=v
   target=set(changes)
  z=run_saod2_analysis(d.reset_index(drop=True),'smiles','value')
  if z['status']!='success' or z['errors']:
   rows.append(dict(panel=name,case=case,n=n,reason=str(z['errors'])));continue
  statuses=z['suspicion'].set_index('record_id').final_status_code; flags=set(statuses[statuses.isin(alert)].index.astype(str))
  own=z['own_series_details']; profiles=own[own.series_id.astype(str).str.startswith('profile::')]
  groups=[g for _,g in profiles.groupby('series_id') if len(g)==n and set(g.record_ids.astype(str))==set(ids)]
  if len(groups)!=1:
   rows.append(dict(panel=name,case=case,n=n,reason=f'complete profiles: {len(groups)}',status_count=len(flags),status_target=len(flags&target),status_other=len(flags-target)));continue
  p=groups[0].sort_values('series_coordinate');x=p.series_coordinate.to_numpy(float);y=p.property_value.to_numpy(float);record=p.record_ids.astype(str).to_numpy()
  if len(set(x))!=n or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(p.loo_training_score.to_numpy(float)).all():
   rows.append(dict(panel=name,case=case,n=n,reason='nonfinite or duplicate profile'));continue
  loo=set(p.loc[p.loo_training_score.ge(3),'record_ids'].astype(str)); floor=max(.02*float(np.ptp(y)),1e-6); whole=loss(x,y,[])
  choices={k:[(comb,loss(x,y,comb)) for comb in combinations(range(n),k)] for k in (1,2)}
  best={k:min(v for _,v in choices[k]) for k in (1,2)}; winners={k:[tuple(record[i] for i in c) for c,v in choices[k] if np.isclose(v,best[k],rtol=1e-8,atol=1e-10)] for k in (1,2)}
  gain={k:(whole+floor)/(best[k]+floor) for k in (1,2)}; single=gain[1]>=3; pair=gain[2]>=3
  decision='ambiguous' if single and pair else 'one' if single else 'two' if pair else 'none'
  r=dict(panel=name,case=case,n=n,reason='',truth_count=len(target),status_count=len(flags),status_target=len(flags&target),status_other=len(flags-target),loo_count=len(loo),loo_target=len(loo&target),loo_other=len(loo-target),gain_single=gain[1],gain_pair=gain[2],decision=decision,single_ties=len(winners[1]),pair_ties=len(winners[2]),single_exact=any(set(w)==target for w in winners[1]),pair_exact=any(set(w)==target for w in winners[2]))
  rows.append(r)
  for rec in ids:details.append(dict(panel=name,case=case,record_id=rec,injected=rec in target,status=str(statuses.get(rec,'')),loo_flag=rec in loo))
  print(json.dumps(r),flush=True)
suffix=sys.argv[1] if len(sys.argv)>1 else 'first'
pd.DataFrame(rows).to_csv(P/f'results_{suffix}.csv',index=False);pd.DataFrame(details).to_csv(P/f'details_{suffix}.csv',index=False)
print('PASS',len(rows),flush=True)
