import ast
from pathlib import Path
import pandas as pd,numpy as np
from modules import qspr_core,data_quality_core
def t(key,**kw):return key
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions','qspr_append_xtb_to_bundle')]
exec(compile(tree,'qspr_app.py','exec'))
data=pd.DataFrame({'SMILES':['CCO','CC','CCC','CCCC'],'y':[11.,22.,33.,44.],'record_id':['aa','bb','cc','dd']},index=[10,20,30,40])
base=qspr_core.qspr_calculate_molecular_descriptors(data,'SMILES','y',mode='rdkit_fast',allowed_rdkit_names=['MolWt','MaxPartialCharge'])
print('diag entries',len(base['rdkit_charge_diagnostics']))
print('base',base['valid_indices'],base['record_ids'],base['source_indices'],base['desc_names'])
xtb,r=qspr_core.qspr_calc_xtb_descriptors_dataframe(data,'SMILES','y')
col='xtb_energy_hartree@bohr_v1'
print('energy',xtb[col].tolist(),xtb.xtb_status.tolist())
for name,frame,how in [('ok',xtb,'inner'),('subset',xtb.iloc[[0,2]],'left'),('other',xtb.iloc[[0,3]],'left'),('bad_y',xtb.assign(y=[111.,222.,333.,444.]),'inner'),('shuffle',qspr_core.qspr_calc_xtb_descriptors_dataframe(data.iloc[::-1],'SMILES','y')[0],'inner'),('disjoint',xtb.assign(row_position=[4,5,6,7],_original_index=[4,5,6,7],source_index=[50,60,70,80]),'left')]:
 try:
  b=qspr_append_xtb_to_bundle(base,frame,'y',how)
  print(name,'y',b['y_all'],'energies',b['df_desc'][col].tolist(),'ids',b.get('record_ids'),'src',b.get('source_indices'),'diagnostics',len(b.get('rdkit_charge_diagnostics',[])), 'rows_inner', b['report']['rows_after_xtb_inner_join'])
 except Exception as e:print(name,type(e).__name__,e)

assert xtb.xtb_status.tolist()==['complete']*4
from sklearn.impute import SimpleImputer
for idx in [[0,2],[0,3],[]]:
 frame=xtb.iloc[idx] if idx else xtb.assign(source_index=[50,60,70,80])
 b=qspr_append_xtb_to_bundle(base,frame,'y','left')
 vals=b['df_desc'][col].to_numpy()
 assert np.isfinite(vals).sum()==len(idx)==b['report']['rows_after_xtb_inner_join']
 assert np.isnan(vals[1])
 if idx:
  train=SimpleImputer(strategy='median').fit_transform(vals[:2,None])
  assert train[1,0]==xtb[col].iloc[0]
  print('training after imputation',train.ravel())
assert len(base['rdkit_charge_diagnostics'])==4
for order in [data,data.iloc[::-1]]:
 f=qspr_core.qspr_calc_xtb_descriptors_dataframe(order,'SMILES','y')[0]
 b=qspr_append_xtb_to_bundle(dict(base,y_all=np.ones(4)),f.assign(y=1.),'y','inner')
 np.testing.assert_allclose(b['df_desc'][col],xtb[col])
 assert b['record_ids']==b['rdkit_charge_diagnostics'].record_id.tolist()==['aa','bb','cc','dd']
 assert b['source_indices']==[10,20,30,40]
 print('equal y',f.source_index.tolist(),b['df_desc'][col].tolist())
try:qspr_append_xtb_to_bundle(base,xtb.assign(y=0.),'y')
except ValueError as e:assert 'target values disagree' in str(e)
else:raise AssertionError('conflicting targets accepted')
print('PASS')
