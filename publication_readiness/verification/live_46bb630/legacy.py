from pathlib import Path
import joblib,pandas as pd
from modules import prognostic_model_core as m
p=joblib.load(next(Path('prognostic_models').glob('*Stacking*')))
m.qspr_prog_load_saved_package_to_session(p)
print('OFFER',m.qspr_prog_smiles_runnable_for_card(p))
try:
 r=m.qspr_prog_predict_from_smiles_by_model_source(pd.DataFrame({'SMILES':['CCO']}),'SMILES',p['desc_names'],p['target_col'])
 print(str(r)[:200])
except Exception as e:print('ACTUAL',type(e).__name__,e)
