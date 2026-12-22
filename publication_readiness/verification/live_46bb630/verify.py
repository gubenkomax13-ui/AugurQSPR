import joblib,numpy as np,pandas as pd,traceback
from pathlib import Path
from modules import prognostic_model_core as m,qspr_core as c
for f in Path('prognostic_models').glob('*Bp*.pkl'):
 p=joblib.load(f)
 x=np.array(p['X_train_scaled'])
 u,s,v=np.linalg.svd(np.column_stack([np.ones(len(x)),x]),full_matrices=False)
 rank=int(sum(s>max(x.shape)*s[0]*np.finfo(float).eps))
 h=(u[:,:rank]**2).sum(axis=1)
 r=m.qspr_prog_calculate_leverage_ad(x)
 print('AD',f.name,x.shape,rank,h[:2],h.max(),r['leverage'][:2],np.sum(r['leverage']>1.00001),r['threshold'],3*rank/len(x))
 m.st.session_state.clear()
 m.qspr_prog_load_saved_package_to_session(p)
 m.st.session_state.prediction_uncertainty_enabled=False
 z=p['X_train_raw'][:2]
 out=m.qspr_prog_predict_from_matrix(z,pd.DataFrame({'id':[0,1]}),p['target_col'])[0]
 print('prediction',out.iloc[:,1].tolist(),'difference',np.max(abs(out.iloc[:,1].values-p['model'].predict(p['scaler'].transform(z)))))
p=joblib.load('model_analysis_package.pkl')
print('schema',p['descriptor_source'])
for s in ['CC','CCO','c1ccccc1']:
 v=c.qspr_calc_rdkit_descriptors_filtered(c.Chem.MolFromSmiles(s),ipc_version=c.qspr_ipc_version_for_schema(p['desc_names']))
 print('missing',s,[k for k in p['desc_names'] if not np.isfinite(v.get(k,np.nan))])
for idx in [['cmp1','cmp2'],[7,7]]:
 try:
  r=c.qspr_calc_xtb_descriptors_dataframe(pd.DataFrame({'s':['CCO','CC']},index=idx),'s')[0]
  print('INDEX',r[['SMILES','row_position','source_index','xtb_status']].to_dict('records'))
 except Exception:traceback.print_exc(limit=2)
