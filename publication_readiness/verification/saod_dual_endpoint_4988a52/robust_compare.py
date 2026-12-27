import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
from robust_inner import robust_inner_scores
P=Path(__file__).resolve().parent; R=P.parents[2];I=R/'publication_readiness/benchmark_rc1/inputs'; manifest=json.loads((P/'broad_manifest.json').read_text(encoding='utf8'));res=[]
print('protocol',hashlib.sha256((P/'ROBUST_PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
for idx,cfg in enumerate(manifest):
 prev=P/f'broad_{idx}_results.csv'
 if not prev.exists():print('MISSING',idx);continue
 if 'PASS' not in (P/f'broad_{idx}.log').read_text(encoding='utf8'):print('INCOMPLETE',idx);continue
 p=I/(cfg['dataset']+'.csv');assert hashlib.sha256(p.read_bytes()).hexdigest()==cfg['source_sha256'];data=pd.read_csv(p).iloc[cfg['positions']].copy();data['record_id']=cfg['ids'];data=data.set_index('record_id',drop=False);ids=cfg['ids'];ends=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(data[cfg['property']],[75,25])));prior=pd.read_csv(prev)
 for r in prior.itertuples():
  case=r.case;frame=data.copy();target=set()
  if case=='swap':frame.loc[ends[0],cfg['property']],frame.loc[ends[1],cfg['property']]=frame.loc[ends[1],cfg['property']],frame.loc[ends[0],cfg['property']];target=set(ends)
  elif case in ['opposite','same']:
   frame.loc[ends[0],cfg['property']]+=iqr;frame.loc[ends[1],cfg['property']]+=(-1 if case=='opposite' else 1)*iqr;target=set(ends)
  elif case.startswith('end_'):
   _,pos,mag=case.split('_');k=ends[int(pos)];frame.loc[k,cfg['property']]+=float(mag)*iqr;target={k}
  elif case.startswith('inside_'):
   _,pos,mag=case.split('_');k=ids[1:-1][int(pos)];frame.loc[k,cfg['property']]+=float(mag)*iqr;target={k}
  elif case!='control':raise ValueError(case)
  d=pd.DataFrame({'series_id':'one','record_ids':ids,'series_coordinate':cfg['coordinates'],'property_value':frame[cfg['property']].to_numpy(),'is_series_endpoint':[True]+[False]*(len(ids)-2)+[True]})
  x=robust_inner_scores(d);assert len(x)==2;flag=set(x.loc[x.score.ge(3),'record_ids'].astype(str));a,b=x.iloc[0],x.iloc[1]
  row=dict(panel=idx,dataset=cfg['dataset'],family=cfg['family'],case=case,endpoint_targets=len(target&set(ends)),robust_target=len(flag&target),robust_other_end=len(flag-target),robust_opposite_pair=bool(a.score>=3 and b.score>=3 and a.signed_residual*b.signed_residual<0),**{k:getattr(r,k) for k in ['saod_target','saod_other_end','loo_target','loo_other_end','interval_target','interval_other_end','dual_target','dual_other_end','opposite_pair']});res.append(row);print(json.dumps(row),flush=True)
out=pd.DataFrame(res);out.to_csv(P/'broad_robust_results.csv',index=False);print('PASS',len(out),flush=True)
