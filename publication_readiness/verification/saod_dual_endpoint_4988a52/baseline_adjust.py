from pathlib import Path
import json
import numpy as np,pandas as pd
from robust_inner import robust_inner_scores
P=Path(__file__).resolve().parent;I=P.parents[2]/'publication_readiness/benchmark_rc1/inputs';m=json.loads((P/'broad_manifest.json').read_text(encoding='utf8'));prior=pd.read_csv(P/'broad_robust_results.csv');results=[]
for idx,c in enumerate(m):
 d=pd.read_csv(I/(c['dataset']+'.csv')).iloc[c['positions']].copy();ids=c['ids'];d['record_id']=ids;d=d.set_index('record_id');ends=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(d[c['property']],[75,25])))
 def evaluate(frame):
  x=pd.DataFrame({'series_id':'one','record_ids':ids,'series_coordinate':c['coordinates'],'property_value':frame[c['property']].to_numpy(),'is_series_endpoint':[True]+[False]*(len(ids)-2)+[True]});z=robust_inner_scores(x);return set(z.loc[z.score.ge(3),'record_ids'].astype(str))
 base=evaluate(d)
 for r in prior[prior.panel.eq(idx)].itertuples():
  if not r.case.startswith('inside_'):continue
  _,pos,mag=r.case.split('_');z=d.copy();z.loc[ids[1:-1][int(pos)],c['property']]+=float(mag)*iqr;flag=evaluate(z);new=flag-base
  results.append({'panel':idx,'case':r.case,'control_flags':len(base),'scenario_flags':len(flag),'new_end_flags':len(new),'new_end_case':bool(new)})
out=pd.DataFrame(results);out.to_csv(P/'broad_new_flags.csv',index=False);print('inside scenarios',len(out),'with newly marked ends',int(out.new_end_case.sum()),'new endpoint warnings',int(out.new_end_flags.sum()));print(out.groupby('panel')[['new_end_case','new_end_flags']].sum().to_string())
control=pd.read_csv(P/'details.csv');c=control[control.case.eq('control')];basepair={}
for panel,b in c.groupby('panel'):
 assert len(b)==2
 basepair[panel]=bool((b.score>=3).all() and b.signed_residual.iloc[0]*b.signed_residual.iloc[1]<0)
cases=pd.read_csv(P/'interior_results.csv');cases['new_opposite_pair']=cases.apply(lambda r:bool(r.opposite_pair and not basepair[r.panel]),axis=1);cases.to_csv(P/'interior_new_flags.csv',index=False)
print('short scenarios',len(cases),'raw opposite pairs',int(cases.opposite_pair.sum()),'new versus control',int(cases.new_opposite_pair.sum()))
print('PASS')
