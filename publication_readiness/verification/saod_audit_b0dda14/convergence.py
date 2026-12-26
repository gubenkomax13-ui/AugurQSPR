from pathlib import Path
import warnings,json
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from modules.saod2_core import run_saod2_analysis
r=Path(__file__).resolve().parent;d=pd.read_excel('файлы для проб/153.xlsx');d['record_id']=['real_%04d'%i for i in range(len(d))];d['compound_id']=d.record_id
with warnings.catch_warnings(record=True) as caught:
 warnings.simplefilter('always',ConvergenceWarning)
 result=run_saod2_analysis(d,'SMILES','Bp exp')
nonconv=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
own=result['own_series_details'];rows=own[own.prediction_method.eq('theil_sen_endpoint_extrapolation')]
print('status',result.get('status'),'result_warnings',result.get('warnings'),'result_errors',result.get('errors'))
print('convergence_warnings',len(nonconv),'unique',sorted(set(nonconv)))
print('theil_sen_endpoint_rows',len(rows),'example_series',rows[['series_id','series_coordinate','property_value','prediction_method']].head(5).to_dict('records'))
