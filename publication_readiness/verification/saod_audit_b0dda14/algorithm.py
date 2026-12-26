from pathlib import Path
import json,time,hashlib
import pandas as pd,numpy as np
from modules.saod2_core import run_saod2_analysis
r=Path(__file__).resolve().parent;data=pd.read_excel('файлы для проб/153.xlsx');data['record_id']=['real_%04d'%i for i in range(len(data))];data['compound_id']=data.record_id
for name,d in [('baseline',data),('permuted',data.sample(frac=1,random_state=42).reset_index(drop=True))]:
 t=time.monotonic();result=run_saod2_analysis(d,'SMILES','Bp exp');print(name,'seconds',round(time.monotonic()-t,2),'status',result.get('status'),'failure',result.get('failure_stage'),'errors',result.get('errors'),'warnings',result.get('warnings'),flush=True)
 for key,v in result.items():
  if isinstance(v,pd.DataFrame):
   print(name,key,'shape',v.shape,'columns',list(v.columns)[:45],flush=True)
   if key in ('processed','suspicion','analysis_inclusion_table','checkability','own_series_details','series_memberships'):
    v.to_csv(r/(name+'_'+key+'.csv'),index=False,encoding='utf-8-sig')
