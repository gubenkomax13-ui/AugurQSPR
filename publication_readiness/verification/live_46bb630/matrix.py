from pathlib import Path
import joblib,numpy as np,pandas as pd,traceback
from modules import prognostic_model_core as m,qspr_core as c
for f in [*Path().glob('*.pkl'),*Path("prognostic_models").glob("*.pkl")]:
 try:
  print('START',f)
  p=joblib.load(f)
  if 'atom_types' in p:
   print('RIDGE',p['atom_types'],p['model'].n_features_in_,p['model'].predict(np.eye(len(p['atom_types']))[:2]))
   continue
  x=p.get("X_train_raw")
  if x is None:
   x=np.array([[c.qspr_calc_rdkit_descriptors_filtered(c.Chem.MolFromSmiles(s),ipc_version=c.qspr_ipc_version_for_schema(p["desc_names"])).get(k,np.nan) for k in p['desc_names']] for s in ['CCO','CC']])
   print('RDKit missing',np.isnan(x).sum(),x.shape)
  x=np.asarray(x[:2])
  print('DIRECT',p['model'].predict(p['scaler'].transform(x)))
  m.st.session_state.clear(); m.st.session_state.prediction_uncertainty_enabled=False
  m.qspr_prog_load_saved_package_to_session(p)
  print('LOADED',p['descriptor_source'])
  r=m.qspr_prog_predict_from_matrix(x,pd.DataFrame({'id':[0,1]}),p['target_col'])
  print('APP',str(r[0].iloc[:,:4].to_dict())[:400])
 except Exception: traceback.print_exc(limit=4)

