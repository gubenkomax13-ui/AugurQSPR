from pathlib import Path
import pandas as pd
from modules.saod2_core import run_saod2_analysis
r=Path(__file__).resolve().parent;df=pd.read_excel(r/'input_first10.xlsx');result=run_saod2_analysis(df,'SMILES','Bp exp');print('original_columns',df.columns.tolist());print('status',result.get('status'),'rows',len(result.get('processed',[])),'series_memberships',len(result.get('series_memberships',[])),'errors',result.get('errors'));print('series_ids',result.get('series_memberships',pd.DataFrame()).get('series_id',pd.Series(dtype=str)).nunique())
