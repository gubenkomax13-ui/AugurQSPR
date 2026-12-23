import ast, numpy as np,pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import inchi
from modules import qspr_core as c,data_quality_core
D=pd.DataFrame({'SMILES':['CC','CCO','CCC','CCCC'],'y':[1.,2.,3.,4.],'record_id':['a','b','c','d']})
base=c.qspr_calculate_molecular_descriptors(D,'SMILES','y',mode='rdkit_fast',allowed_rdkit_names=['MolWt','MaxPartialCharge'])
xtb,_=c.qspr_calc_xtb_descriptors_dataframe(D,'SMILES','y')
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions','qspr_append_xtb_to_bundle')]
scope={'pd':pd,'np':np,'qspr_core':c,'data_quality_core':data_quality_core,'t':lambda k,**kw:k};exec(compile(tree,'qspr_app.py','exec'),scope)
joined=scope['qspr_append_xtb_to_bundle'](base,xtb,'y')
rows=[]
for pos,s in enumerate(D.SMILES):
 key=inchi.MolToInchiKey(Chem.MolFromSmiles(s)); file=Path('spectral_descriptor_shards/IR')/(key[:2]+'.csv');frame=pd.read_csv(file,low_memory=False); sel=frame[frame.inchikey==key]
 if not sel.empty:
  row=sel.iloc[0]; nums=pd.to_numeric(row.filter(regex='^IR_GRID_'),errors='coerce').dropna()
  if len(nums): rows.append({'row_position':pos,'record_id':D.record_id[pos],'IR_GRID_real':nums.iloc[0]});print('spectrum',s,'value',nums.iloc[0])
print('real xtb',xtb.xtb_status.tolist(),'charge diagnostics before',len(joined['rdkit_charge_diagnostics']),'spectra',len(rows))
assert rows and (xtb.xtb_status=='complete').all()
result=c.qspr_build_descriptor_matrix_from_sources(D,'y',use_molecular=True,molecular_desc_df=joined['df_desc'],molecular_valid_indices=joined['valid_indices'],use_spectral=True,spectral_desc_df=pd.DataFrame(rows),smiles_col='SMILES',restrict_to_spectral_subset=True)
print('assembled',result['valid_indices'],result['y_all'].tolist(),'charge diagnostics after',result['rdkit_charge_diagnostics'],'shape',result['df_desc'].shape)
assert result['rdkit_charge_diagnostics'] is None
