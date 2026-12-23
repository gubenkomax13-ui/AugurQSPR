import ast
from pathlib import Path
import pandas as pd,numpy as np
from modules import qspr_core,data_quality_core,prediction_uncertainty as u
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
def t(key,**kw):return key
tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions')]
exec(compile(tree,'qspr_app.py','exec'))
data=pd.DataFrame({'s':['CCO','CC','O'],'y':[123.,456.,789.]})
frame,rep=qspr_core.qspr_calc_xtb_descriptors_dataframe(data,'s','y')
for name in ['y','xtb_reference','xtb_energy_hartree','xtb_gradient_norm','xtb_energy_hartree@bohr_v1']:
 try:
  table=frame.rename(columns={'y':name}) if name=='xtb_reference' else qspr_core.qspr_calc_xtb_descriptors_dataframe(data.rename(columns={'y':name}),'s',name)[0]
  bundle=qspr_make_xtb_bundle_from_dataframe(table,name)
  print('bundle',name,bundle['y_all'],name in bundle['desc_names'],[col for col in bundle['desc_names'] if np.array_equal(bundle['df_desc'][col],bundle['y_all'])])
 except Exception as e:print(name,type(e).__name__,str(e)[:120])
for col,vals in [('charge',[np.nan,0]),('mult',[np.nan,1])]:
 df=pd.DataFrame({'s':['[NH4+]','CC'],col:vals})
 for kw in [{},{'charge_col':'charge'} if col=='charge' else {'multiplicity_col':'mult'}]:
  r=qspr_core.qspr_calc_xtb_descriptors_dataframe(df,'s',**kw)[0]
  print(col,kw,r.xtb_status.tolist())
x=np.arange(12.)[:,None];y=x.ravel()
a=LinearRegression().fit(x,y)
b=KNeighborsRegressor(n_neighbors=12).fit(x,y)
for entries in [{'a':{'model':a}},{'a':{'model':a},'b':{'model':b}}]:
 r=u.uncertainty_full_analysis(a,None,x,y,x[:1],model_entries=entries,cv=3,n_bootstrap=4)
 print('cv weights',r['consensus_weights'],'spread',r['table'].consensus_std.tolist(),r['consensus']['maximum'])
for z in [np.array([[1.],[2.]]),np.array([[1.],[2.],[3.]])]:
 try:
  q=u.uncertainty_full_analysis(a,None,x,y,z,leverage=[0.1],leverage_threshold=.5,n_bootstrap=3)
  print('lev',q['table'].filter(regex='lever'))
 except Exception as e:print('lev',type(e).__name__,e)
