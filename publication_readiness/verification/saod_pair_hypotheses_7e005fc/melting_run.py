from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd
from modules.saod2_core import run_saod2_analysis
from pair_hypotheses import pair_hypotheses
P=Path(__file__).resolve().parent;f=P/'melting_inputs.csv';b=pd.read_csv(f).sort_values('carbon').copy();print('input',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol',hashlib.sha256((P/'MELTING_PROTOCOL.md').read_bytes()).hexdigest(),'python',platform.python_version(),flush=True)
if len(b)<5:
 print('SKIP insufficient structures',len(b));raise SystemExit(0)
b['record_id']=['MELT_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;b=b.set_index('record_id',drop=False);ids=list(b.index);n=len(ids);mid=ids[n//2];inner=[ids[1],ids[-2]];q=float(np.subtract(*np.percentile(b.value,[75,25])));assert q>0
cases=[('control',{}),('opposite',{ids[0]:q,ids[-1]:-q}),('same',{ids[0]:q,ids[-1]:q}),('swap',None),('inner_pair',{inner[0]:q,inner[1]:-q}),('end_and_inner',{ids[0]:q,mid:-q}),('single_end',{ids[0]:q}),('single_inner',{mid:q})];rows=[]
for case,changes in cases:
 d=b.copy()
 if changes is None:d.loc[ids[0],'value'],d.loc[ids[-1],'value']=d.loc[ids[-1],'value'],d.loc[ids[0],'value'];target={ids[0],ids[-1]}
 else:
  for k,v in changes.items():d.loc[k,'value']+=v
  target=set(changes)
 z=run_saod2_analysis(d.reset_index(drop=True),'smiles','value');assert z['status']=='success' and not z['errors']
 p=z['own_series_details'];p=p[p.series_id.astype(str).str.startswith('profile::')];assert len(p)==n,(case,len(p),n)
 h=pair_hypotheses(p);assert not h.empty
 r={'case':case,'n':n,'targets':len(target),'total_pairs':len(h)}
 for prefix in ['hypothesis','baseline']:
  top=h[h[prefix+'_rank']==1];r[prefix+'_top_pairs']=len(top);r[prefix+'_top_involves_target']=any(bool({a,b}&target) for a,b in zip(top['first'],top['second']))
  if len(target)==2:
   hit=h[[{a,bb}==target for a,bb in zip(h['first'],h['second'])]];assert len(hit)==1
   one=hit.iloc[0];r[prefix+'_true_pair_rank']=int(one[prefix+'_rank']);r[prefix+'_true_pair_ties']=int(one[prefix+'_tie_size'])
 rows.append(r);print(json.dumps(r),flush=True)
pd.DataFrame(rows).to_csv(P/'melting_results.csv',index=False);print('PASS',len(rows),flush=True)
