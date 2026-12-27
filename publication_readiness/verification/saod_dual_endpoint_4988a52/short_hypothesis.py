from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from modules.saod2_core import run_saod2_analysis,saod3_linear_fit_values,saod3_leave_one_out_expected,saod2_robust_sigma
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;D=P.parent
files=[D/'saod_ester_25c1f0c/inputs.csv',D/'saod_simple_series_74ab0a1/independent.csv',D/'saod_simple_series_74ab0a1/ester_independent.csv',D/'saod_endpoint_c6bf1de/validation.csv'];data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);cases=pd.read_csv(P/'interior_results.csv');rows=[]
print('protocol',hashlib.sha256((P/'SHORT_HYPOTHESIS_PROTOCOL.md').read_bytes()).hexdigest())
for name,b in data.groupby('group',sort=True):
 b=b.sort_values('carbon').copy();n=len(b);ids=[f'{name}_{v}' for v in b.carbon];b['record_id']=ids;b['compound_id']=ids;x=b.carbon.to_numpy(float);base=b.value.to_numpy(float);iqr=float(np.subtract(*np.percentile(base,[75,25])))
 def calc(y):
  scores=[]
  for j in range(n):
   m=np.arange(n)!=j;fit,_,_=saod3_linear_fit_values(x[m],y[m]);scale=max(saod2_robust_sigma(y[m]-fit),float(np.ptp(y[m]))*.02,1e-6);expected,_=saod3_leave_one_out_expected(x,y,j);scores.append(abs(y[j]-expected)/scale)
  q=pd.DataFrame({'series_id':'one','record_ids':ids,'series_coordinate':x,'property_value':y,'is_series_endpoint':[True]+[False]*(n-2)+[True]});du=dual_endpoint_scores(q);a,bb=du.iloc[0],du.iloc[1];raw=bool(a.score>=3 and bb.score>=3 and a.signed_residual*bb.signed_residual<0);conf=max(scores[1:-1])>=3
  return scores,raw,conf,bool(raw and not conf)
 scores,base_raw,base_conf,base_final=calc(base)
 z=run_saod2_analysis(b,'smiles','value');assert z['status']=='success' and not z['errors'];p=z['own_series_details'];p=p[p.series_id.astype(str).str.startswith('profile::')].sort_values('series_coordinate');np.testing.assert_allclose(p.loo_training_score.to_numpy(float),scores,rtol=1e-9,atol=1e-9)
 for r in cases[cases.panel.eq(name)].itertuples():
  y=base.copy();j=int(np.where(x==r.modified_carbon)[0][0]);y[j]+=r.shift_iqr*iqr
  _,raw,conf,final=calc(y);rows.append({'panel':name,'modified_carbon':r.modified_carbon,'shift_iqr':r.shift_iqr,'raw_pair':raw,'interior_conflict':conf,'unopposed_pair':final,'control_unopposed':base_final,'new_unopposed':bool(final and not base_final)})
out=pd.DataFrame(rows);out.to_csv(P/'short_hypothesis_results.csv',index=False);print('cases',len(out),'raw',int(out.raw_pair.sum()),'conflicts',int(out.interior_conflict.sum()),'unopposed',int(out.unopposed_pair.sum()),'new vs control',int(out.new_unopposed.sum()));print('PASS')
