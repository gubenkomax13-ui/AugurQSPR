from pathlib import Path
import json,hashlib,sys
import pandas as pd
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent; root=P.parents[2]
files=[P.parent/'saod_ester_25c1f0c/inputs.csv',P.parent/'saod_simple_series_74ab0a1/independent.csv',P.parent/'saod_simple_series_74ab0a1/ester_independent.csv']
for f in files:
 d=pd.read_csv(f,dtype={'cas':str});print('file',f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 for group,b in d.groupby('group'):
  b=b.sort_values('carbon').copy();b['record_id']=[group+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id
  z=run_saod2_analysis(b,'smiles','value');assert z['status']=='success' and not z['errors'];print('\nGROUP',group,'version',z['algorithm_version'])
  print(z['suspicion'][['record_id','final_status_code','final_status_source']].to_string(index=False))
  det=z['own_series_details']; cols=[c for c in ['series_id','record_ids','series_coordinate','property_value','prediction_method','expected_from_own_series','loo_expected_from_own_series','loo_training_scale','loo_training_score','is_series_endpoint','own_series_status'] if c in det]
  print(det[cols].to_string(index=False))
  det.to_csv(P/(group+'_control_details.csv'),index=False)
print('PASS')
