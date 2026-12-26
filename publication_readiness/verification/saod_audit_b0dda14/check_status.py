from pathlib import Path
import pandas as pd
from modules.saod2_core import saod_status_code
r=Path(__file__).resolve().parent;d=pd.read_csv(r/'baseline_suspicion.csv',keep_default_na=False);actual=d.final_status.map(saod_status_code);bad=d.loc[actual.ne(d.final_status_code),['record_id','canonical_smiles','final_status','final_status_code']].copy();bad['expected_code']=actual[actual.ne(d.final_status_code)];print('rows',len(d),'mismatches',len(bad));print(bad.to_string(index=False));bad.to_csv(r/'status_mismatches.csv',index=False,encoding='utf-8-sig')
