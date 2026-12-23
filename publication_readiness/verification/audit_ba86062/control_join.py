import ast
from pathlib import Path
import pandas as pd,numpy as np
from modules import qspr_core,data_quality_core
def t(key,**kw):return key
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions','qspr_append_xtb_to_bundle')]
exec(compile(tree,'qspr_app.py','exec'))
data=pd.DataFrame({'SMILES':['CCO','CC','CCC','CCCC'],'y':[11.,22.,33.,44.],'record_id':['aa','bb','cc','dd']},index=[10,20,30,40])
base=qspr_core.qspr_calculate_molecular_descriptors(data,'SMILES','y',mode='rdkit_fast',allowed_rdkit_names=['MolWt','NumHDonors'])
print('base',base['valid_indices'],base['record_ids'],base['source_indices'],base['desc_names'])
xtb,r=qspr_core.qspr_calc_xtb_descriptors_dataframe(data,'SMILES','y')
col='xtb_energy_hartree@bohr_v1'
print('energy',xtb[col].tolist(),xtb.xtb_status.tolist())

print('diagnostics',len(base['rdkit_charge_diagnostics']))
from sklearn.impute import SimpleImputer
for idx in [[0,2],[0,3]]:
 b=qspr_append_xtb_to_bundle(base,xtb.iloc[idx],'y','left')
 vals=b['df_desc'][col].to_numpy()
 print('training rows 0,1',idx,vals[:2], 'fold-only',SimpleImputer(strategy='median').fit_transform([[xtb[col].iloc[0]],[np.nan]]).ravel())
for order in [data,data.iloc[::-1]]:
 f=qspr_core.qspr_calc_xtb_descriptors_dataframe(order,'SMILES','y')[0]
 base['y_all']=np.ones(4)
 b=qspr_append_xtb_to_bundle(base,f.assign(y=1.),'y','inner')
 print('equal y',f.source_index.tolist(),b['df_desc'][col].tolist())
