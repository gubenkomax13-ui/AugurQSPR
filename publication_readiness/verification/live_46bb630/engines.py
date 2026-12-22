import pandas as pd,traceback,shutil
from modules import qspr_core as c,dscribe_descriptor_core as d,morfeus_descriptor_core as m
df=pd.DataFrame({'SMILES':['CCO','CC'],'y':[5.,8.],'row_position':[17,29]},index=['t','t'])
print(shutil.which('java'))
for fn in [d.calculate_dscribe_descriptors_for_dataframe,m.calculate_morfeus_descriptors_for_dataframe,c.qspr_calc_xtb_descriptors_dataframe]:
 try:
  r=fn(df,'SMILES')
  if isinstance(r,tuple):r=r[0]
  print(fn.__name__,r.shape,str(r.filter(regex='status|error|SMILES|position|index|energy_hartree').to_dict('records'))[:970])
 except Exception:traceback.print_exc(limit=4)
for mult in [0,1,1.5,'bogus']:
 try:
  r=c.qspr_calc_xtb_descriptors_dataframe(df.iloc[:1].assign(mult=mult),'SMILES',multiplicity_col='mult')[0]
  print('mult',mult,r.filter(regex='xtb_status|xtb_error|energy_hartree').to_dict('records'))
 except Exception:traceback.print_exc(limit=2)
print('PADEL',str(c.qspr_calc_padel_descriptors_filtered("CCO",return_diagnostics=True))[:300])
