import ast,numpy as np,pandas as pd
from pathlib import Path
from modules import qspr_core as c,data_quality_core
D=pd.DataFrame({'SMILES':['CC','CCO','CCC','CCCC'],'y':[1.,2.,3.,4.],'record_id':['a','b','c','d'],'source_index':['orig-A','orig-B','orig-C','orig-D']},index=[100,101,102,103])
base=c.qspr_calculate_molecular_descriptors(D,'SMILES','y',mode='rdkit_fast',allowed_rdkit_names=['MolWt'])
xtb,_=c.qspr_calc_xtb_descriptors_dataframe(D,'SMILES','y')
assert (xtb.xtb_status=='complete').all()
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'));tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions','qspr_append_xtb_to_bundle')]
space={'pd':pd,'np':np,'qspr_core':c,'data_quality_core':data_quality_core,'t':lambda k,**kw:k};exec(compile(tree,'qspr_app.py','exec'),space)
base=space['qspr_append_xtb_to_bundle'](base,xtb,'y')
spectral=pd.DataFrame({'row_position':[0,2],'record_id':['a','c'],'IR_GRID_550':[0.1,0.3]})
b=c.qspr_build_descriptor_matrix_from_sources(D,'y',use_molecular=True,molecular_desc_df=base['df_desc'],molecular_valid_indices=base['valid_indices'],use_spectral=True,spectral_desc_df=spectral)
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'));tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_build_descriptor_coverage_table','qspr_descriptor_coverage_summary','qspr_filter_bundle_to_required_descriptor_rows')]
def t(k,**v):return k+(':'+str(v['source']) if 'source' in v else '')
scope={'pd':pd,'np':np,'t':t};exec(compile(tree,'qspr_app.py','exec'),scope)
sel={'RDKit':True,'xTB':True,'spectral':True}; sets={'RDKit':{0,1,2,3},'xTB':{0,1,2,3},'spectral':{0,2}}
b=scope['qspr_filter_bundle_to_required_descriptor_rows'](b,sel,sets)
table=scope['qspr_build_descriptor_coverage_table'](D,'y','SMILES',sel,sets,b['valid_indices'])
print('has_xtb',any('xtb_energy' in n for n in b['desc_names']));assert any('xtb_energy' in n for n in b['desc_names'])
print('xtb',xtb.xtb_status.tolist(),'indices',b['valid_indices'],'y',b['y_all'].tolist(),'shape',b['X_all'].shape)
print(table.to_string(index=False));print('summary',scope['qspr_descriptor_coverage_summary'](table).to_dict('records'))
print('expected source_index',D.source_index.tolist(),'reported',table.source_index.tolist())
assert b['valid_indices']==[0,2] and b['y_all'].tolist()==[1.,3.]
assert table.source_index.tolist()==['orig-A','orig-B','orig-C','orig-D']
try:
 scope['qspr_filter_bundle_to_required_descriptor_rows'](b,sel,dict(sets,spectral=set()))
except ValueError as e:print('empty intersection',str(e))
