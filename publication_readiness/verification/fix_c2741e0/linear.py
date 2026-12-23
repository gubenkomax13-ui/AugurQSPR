from pathlib import Path
import shutil
import joblib,numpy as np,pandas as pd
from modules import prognostic_model_core as m,qspr_core as c
p=joblib.load("model_analysis_package.pkl")
m.qspr_prog_load_saved_package_to_session(p)
m.st.session_state.prediction_uncertainty_enabled=False
smiles=['CCO','CCCC','CCCCC']
names=p['desc_names']
x=np.array([[c.qspr_calc_rdkit_descriptors_filtered(c.Chem.MolFromSmiles(s),allowed_names=names,ipc_version=c.qspr_ipc_version_for_schema(names) or c.IPC_LEGACY_VERSION)[n] for n in names] for s in smiles])
print('fragments',x[:,list(names).index('fr_unbrch_alkane')],x.shape,np.isfinite(x).all())
y=p['model'].predict(p['scaler'].transform(x))
print('direct',y)
print('mode',m.st.session_state.get('prog_descriptor_mode'))
r=m.qspr_prog_predict_from_smiles_by_model_source(pd.DataFrame({'SMILES':smiles}),'SMILES',names,p['target_col'])
print(type(r),str(r)[:480])
print(r[0].filter(regex='Прогноз|prediction_status').to_dict())
np.testing.assert_allclose(r[0]['Прогноз_'+p['target_col']],y)

for i,s in enumerate(smiles):
 contributions=p['scaler'].transform(x)[i]*np.ravel(p['model'].coef_)
 print('terms',s,sorted(zip(names,contributions),key=lambda t:abs(t[1]),reverse=True)[:4])
