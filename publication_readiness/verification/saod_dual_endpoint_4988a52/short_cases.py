from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from modules.saod2_core import saod3_linear_fit_values,saod3_leave_one_out_expected,saod2_robust_sigma
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;D=P.parent
files=[D/'saod_ester_25c1f0c/inputs.csv',D/'saod_simple_series_74ab0a1/independent.csv',D/'saod_simple_series_74ab0a1/ester_independent.csv',D/'saod_endpoint_c6bf1de/validation.csv'];data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);prior=pd.read_csv(P/'results.csv');rows=[]
print('protocol',hashlib.sha256((P/'SHORT_CASES_PROTOCOL.md').read_bytes()).hexdigest())
for name,b in data.groupby('group',sort=True):
 b=b.sort_values('carbon');x=b.carbon.to_numpy(float);base=b.value.to_numpy(float);n=len(x);ids=[f'{name}_{v}' for v in b.carbon];iqr=float(np.subtract(*np.percentile(base,[75,25])))
 for r in prior[prior.panel.eq(name)].itertuples():
  case=r.case;y=base.copy()
  if case=='swap':y[0],y[-1]=y[-1],y[0]
  elif case=='opposite':y[0]+=iqr;y[-1]-=iqr
  elif case=='same':y[0]+=iqr;y[-1]+=iqr
  elif case=='interior_up':y[n//2]+=iqr
  elif case=='interior_down':y[n//2]-=iqr
  elif case=='endpoint_and_interior':y[0]+=iqr;y[n//2]+=iqr
  elif case.startswith('endpoint_'):
   _,pos,mag=case.split('_');j=0 if pos=='0' else n-1;y[j]+=float(mag)*iqr
  elif case!='control':raise ValueError(case)
  scores=[]
  for j in range(n):
   m=np.arange(n)!=j;fit,_,_=saod3_linear_fit_values(x[m],y[m]);scale=max(saod2_robust_sigma(y[m]-fit),float(np.ptp(y[m]))*.02,1e-6);expected,_=saod3_leave_one_out_expected(x,y,j);scores.append(abs(y[j]-expected)/scale)
  d=pd.DataFrame({'series_id':'one','record_ids':ids,'series_coordinate':x,'property_value':y,'is_series_endpoint':[True]+[False]*(n-2)+[True]});z=dual_endpoint_scores(d);a,bb=z.iloc[0],z.iloc[1];raw=bool(a.score>=3 and bb.score>=3 and a.signed_residual*bb.signed_residual<0);conf=bool(max(scores[1:-1])>=3);rows.append({'panel':name,'case':case,'raw_pair':raw,'interior_conflict':conf,'unopposed_pair':bool(raw and not conf)})
out=pd.DataFrame(rows);out.to_csv(P/'short_case_hypothesis.csv',index=False);out['type']=out.case.map(lambda x:'single_end' if x.startswith('endpoint_') and x!='endpoint_and_interior' else x)
print(out.groupby('type').agg(cases=('case','size'),raw=('raw_pair','sum'),interior_conflict=('interior_conflict','sum'),unopposed=('unopposed_pair','sum')).to_string());print('PASS',len(out))
