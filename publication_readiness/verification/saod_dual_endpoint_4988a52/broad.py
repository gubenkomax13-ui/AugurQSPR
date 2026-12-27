from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
from modules.saod2_core import run_saod2_analysis
from modules.saod_endpoint_diagnostic import endpoint_comparisons
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;R=P.parents[2];I=R/'publication_readiness/benchmark_rc1/inputs'; cfg=json.loads((P/'broad_manifest.json').read_text(encoding='utf8'))[int(sys.argv[1])];f=I/(cfg['dataset']+'.csv');assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['source_sha256'];data=pd.read_csv(f).iloc[cfg['positions']].copy();data['record_id']=cfg['ids'];data['compound_id']=data.record_id;data=data.set_index('record_id',drop=False);ids=cfg['ids'];ends=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(data[cfg['property']],[75,25])));assert iqr>0
print('panel',sys.argv[1],cfg['dataset'],cfg['family'],cfg['pattern'],'n',len(ids),'iqr',iqr,'manifest',hashlib.sha256((P/'broad_manifest.json').read_bytes()).hexdigest(),'protocol',hashlib.sha256((P/'BROAD_PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
cases=[('control',{})]
for i,t in enumerate(ends):
 for mag in [.25,.5,1]:
  for sign in [-1,1]:cases.append((f'end_{i}_{sign*mag:+g}',{t:sign*mag*iqr}))
cases.extend([('opposite',{ends[0]:iqr,ends[1]:-iqr}),('same',{ends[0]:iqr,ends[1]:iqr}),('swap',None)])
for n,k in enumerate(ids[1:-1]):
 for sign in [-1,1]:cases.append((f'inside_{n}_{sign:+g}',{k:sign*iqr}))
rows=[];details=[];alert={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'};sid='profile::'+cfg['context']+'::'+cfg['pattern']
for case,changes in cases:
 x=data.copy()
 if changes is None:x.loc[ends[0],cfg['property']],x.loc[ends[1],cfg['property']]=x.loc[ends[1],cfg['property']],x.loc[ends[0],cfg['property']];target=set(ends)
 else:
  for k,v in changes.items():x.loc[k,cfg['property']]+=v
  target=set(changes)
 z=run_saod2_analysis(x.reset_index(drop=True),'smiles',cfg['property']);assert z['status']=='success' and not z['errors'],(case,z['status'],z['errors']);st=z['suspicion'].set_index('record_id').final_status_code;flag=set(st[st.isin(alert)].index)
 d=z['own_series_details'];p=d[d.series_id.eq(sid)];c=endpoint_comparisons(p);t=dual_endpoint_scores(p);assert len(t)==2 and len(c)==2,(case,len(t),len(c),sid)
 a=set(p.loc[p.is_series_endpoint & p.loo_training_score.ge(3),'record_ids'].astype(str));b=set(c.loc[c.interval_score.ge(3),'record_ids'].astype(str));e=set(t.loc[t.score.ge(3),'record_ids'].astype(str));r1,r2=t.iloc[0],t.iloc[1];pair=bool(r1.score>=3 and r2.score>=3 and r1.signed_residual*r2.signed_residual<0)
 r=dict(dataset=cfg['dataset'],family=cfg['family'],pattern=cfg['pattern'],case=case,endpoint_targets=len(target & set(ends)),saod_target=len(flag&target&set(ends)),saod_other_end=len((flag&set(ends))-target),loo_target=len(a&target),loo_other_end=len(a-target),interval_target=len(b&target),interval_other_end=len(b-target),dual_target=len(e&target),dual_other_end=len(e-target),opposite_pair=pair)
 rows.append(r);print(json.dumps(r),flush=True)
 for v in t.to_dict('records'):v.update(case=case,target=v['record_ids'] in target,status=st.get(v['record_ids'],''));details.append(v)
 pd.DataFrame(rows).to_csv(P/f'broad_{sys.argv[1]}_results.csv',index=False);pd.DataFrame(details).to_csv(P/f'broad_{sys.argv[1]}_details.csv',index=False)
print('PASS',flush=True)
