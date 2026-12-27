from pathlib import Path
import pandas as pd
from modules.saod_endpoint_diagnostic import endpoint_comparisons
P=Path(__file__).resolve().parent;results=[]
for f in sorted(P.glob('*_control_details.csv')):
 frame=pd.read_csv(f);comp=endpoint_comparisons(frame)
 if comp.empty:continue
 old=frame[['series_id','record_ids','loo_training_score']]
 comp=comp.merge(old,on=['series_id','record_ids'],validate='one_to_one')
 comp.insert(0,'source',f.name);results.append(comp)
if results:
 out=pd.concat(results,ignore_index=True);out.to_csv(P/'control_models.csv',index=False);print(out[['source','record_ids','property_value','linear_prediction','quadratic_prediction','loo_training_score','interval_score']].to_string(index=False))
print('PASS')
