from pathlib import Path
import pandas as pd,numpy as np
r=Path(__file__).resolve().parent
for k in ('processed','suspicion','analysis_inclusion_table','checkability'):
 a=pd.read_csv(r/('baseline_'+k+'.csv'));b=pd.read_csv(r/('permuted_'+k+'.csv'))
 if 'record_id' not in a.columns:print(k,'no_record_id');continue
 a=a.set_index('record_id').sort_index();b=b.set_index('record_id').sort_index();print(k,'same_ids',a.index.equals(b.index),'duplicate',a.index.duplicated().sum(),flush=True)
 columns=['canonical_smiles','property_value','final_status_code','overall_checkability','final_checkability_code','checkability_score','own_series_breaks','reference_breaks','transformation_breaks','max_hierarchical_score','analysis_status_code','analysis_reason_code','is_included']
 for col in columns:
  if col not in a or col not in b:continue
  x=a[col];y=b[col]; both=x.notna()&y.notna();nx=pd.to_numeric(x,errors='coerce');ny=pd.to_numeric(y,errors='coerce');num=(both&nx.notna()&ny.notna());neq=(x.isna()!=y.isna())|(both&~num&(x.astype(str)!=y.astype(str)))|(num&~np.isclose(nx,ny,rtol=1e-8,atol=1e-8,equal_nan=True));
  if neq.any():print('DIFF',k,col,int(neq.sum()),[(str(i),str(x.loc[i]),str(y.loc[i])) for i in x.index[neq][:6]],flush=True)
