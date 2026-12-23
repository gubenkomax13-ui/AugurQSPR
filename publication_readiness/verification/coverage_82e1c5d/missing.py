import ast,numpy as np,pandas as pd
from pathlib import Path
from modules import qspr_core as c
D=pd.DataFrame({'SMILES':['CC','CCC'],'y':[1.,2.],'record_id':['a','b']})
spec=pd.DataFrame({'row_position':[0,1],'record_id':['a','b'],'IR_GRID_550':[0.1,np.nan]})
b=c.qspr_build_descriptor_matrix_from_sources(D,'y',use_molecular=False,use_spectral=True,spectral_desc_df=spec)
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'));names={'_qspr_descriptor_table_row_positions','qspr_descriptor_row_set','qspr_build_descriptor_coverage_table'};tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
def t(k,**v):return k+(':'+v['source'] if 'source' in v else '')
scope={'pd':pd,'np':np,'t':t};exec(compile(tree,'qspr_app.py','exec'),scope)
rows=scope['qspr_descriptor_row_set'](spec,'spectral');tab=scope['qspr_build_descriptor_coverage_table'](D,'y','SMILES',{'spectral':True},{'spectral':rows},b['valid_indices'])
print('row_set',sorted(rows),'actual',b['valid_indices']);print(tab.to_string(index=False));assert rows=={0,1} and b['valid_indices']==[0] and tab.iloc[1]['spectral']=='descriptor_coverage.status_ok'
