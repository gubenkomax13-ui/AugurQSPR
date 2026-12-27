from pathlib import Path
import pandas as pd
from modules.saod2_core import run_saod2_analysis
from modules.saod_endpoint_diagnostic import endpoint_comparisons
P=Path(__file__).resolve().parent
cases=[('nitrile_hvap',P.parent/'saod_simple_series_74ab0a1/independent.csv',8,56.8),
       ('ester_hvap',P.parent/'saod_simple_series_74ab0a1/ester_independent.csv',8,51.8)]
allrows=[]
for name,file,carbon,alt in cases:
 b=pd.read_csv(file).sort_values('carbon').copy();b['record_id']=[name+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id
 for mode in ('first_source','alternative_source'):
  d=b.copy()
  if mode=='alternative_source':d.loc[d.carbon.eq(carbon),'value']=alt
  z=run_saod2_analysis(d,'smiles','value');assert z['status']=='success' and not z['errors'];status=z['suspicion'].set_index('record_id').final_status_code;own=z['own_series_details']; own=own[own.series_id.astype(str).str.startswith('profile::')]
  comp=endpoint_comparisons(own).set_index('record_ids')
  for r in own.itertuples():
   allrows.append(dict(group=name,source=mode,record_id=r.record_ids,value=r.property_value,status=status.get(r.record_ids,''),local_status=r.own_series_status,loo_score=r.loo_training_score,endpoint_score=comp.loc[r.record_ids,'interval_score'] if r.record_ids in comp.index else None))
out=pd.DataFrame(allrows);out.to_csv(P/'source_comparison.csv',index=False);print(out.to_string(index=False));print('PASS')
