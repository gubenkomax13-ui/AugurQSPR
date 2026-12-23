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
print(xtb.xtb_status.tolist(),xtb[col].tolist())
assert xtb.xtb_status.tolist()==['complete']*4
for target in ['y','RDKit::MolWt','_original_index',col]:
 try:
  a=data.rename(columns={'y':target})
  b=qspr_core.qspr_calculate_molecular_descriptors(a,'SMILES',target,mode='rdkit_fast',allowed_rdkit_names=['MolWt','MaxPartialCharge'])
  f,_=qspr_core.qspr_calc_xtb_descriptors_dataframe(a,'SMILES',target)
  print('input',target,b['desc_names'],b['y_all'],f[target].tolist())
  z=qspr_append_xtb_to_bundle(b,f,target)
  print('joined',target,z['y_all'],z['df_desc']['RDKit::MolWt'].tolist())
 except Exception as e:print(target,type(e).__name__,str(e)[:150])
from sklearn.dummy import DummyRegressor
for a,b in [(1.,3.),(1e-180,3e-180),(1e160,3e160),(1e308,1e308)]:
 models={k:(DummyRegressor(strategy='constant',constant=v).fit([[0],[1]],[0,1]),None) for k,v in [('a',a),('b',b)]}
 result=qspr_core.qspr_consensus_predictions(models,[[1]])
 print('consensus',a,b,'expected',a/2+b/2,abs(a-b)/np.sqrt(2),'actual',result.Consensus_mean[0],result.Consensus_std[0])
for ids in [['01','02','03','04'],[10,20,30,40]]:
 a=data.assign(source_index=ids)
 b=qspr_core.qspr_calculate_molecular_descriptors(a,'SMILES','y',mode='rdkit_fast',allowed_rdkit_names=['MolWt'])
 f,_=qspr_core.qspr_calc_xtb_descriptors_dataframe(a,'SMILES','y')
 print('source',ids,b['source_indices'],f.source_index.tolist())
 try:print(qspr_append_xtb_to_bundle(b,f,'y')['y_all'])
 except Exception as e:print(e)
