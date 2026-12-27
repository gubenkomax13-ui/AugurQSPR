from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from dual_method import dual_endpoint_scores
P=Path(__file__).resolve().parent;D=P.parent
files=[D/'saod_ester_25c1f0c/inputs.csv',D/'saod_simple_series_74ab0a1/independent.csv',D/'saod_simple_series_74ab0a1/ester_independent.csv',D/'saod_endpoint_c6bf1de/validation.csv']
all_data=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);rows=[]
print('protocol',hashlib.sha256((P/'INTERIOR_PROTOCOL.md').read_bytes()).hexdigest())
for name,b in all_data.groupby('group',sort=True):
 b=b.sort_values('carbon').copy();n=len(b);assert n==5;vals=b.value.to_numpy(float);iqr=np.subtract(*np.percentile(vals,[75,25]))
 for j in [1,2,3]:
  for mag in [.25,.5,1]:
   for sign in [-1,1]:
    frame=pd.DataFrame({'series_id':'one','record_ids':[f'{name}_{c}' for c in b.carbon],'series_coordinate':b.carbon.to_numpy(float),'property_value':vals.copy(),'is_series_endpoint':[True,False,False,False,True]});frame.loc[j,'property_value']+=sign*mag*iqr
    scores=dual_endpoint_scores(frame);assert len(scores)==2
    x=scores.iloc[0];y=scores.iloc[1];case={'panel':name,'modified_carbon':int(b.iloc[j].carbon),'shift_iqr':sign*mag,'endpoint_flags':int((scores.score>=3).sum()),'opposite_pair':bool(x.score>=3 and y.score>=3 and x.signed_residual*y.signed_residual<0),'left_score':x.score,'right_score':y.score,'left_residual':x.signed_residual,'right_residual':y.signed_residual};rows.append(case);print(json.dumps(case),flush=True)
pd.DataFrame(rows).to_csv(P/'interior_results.csv',index=False);print('PASS')
