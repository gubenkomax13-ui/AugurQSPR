import pandas as pd
from modules import qspr_core as c
real=c.qspr_calc_xtb_descriptors_single
calls=[]
def interrupted(*args,**kwargs):
 if calls: raise KeyboardInterrupt('injected interruption on second molecule')
 result=real(*args,**kwargs); calls.append((kwargs['smiles'],result['xtb_status'],result['xtb_energy_hartree'])); return result
c.qspr_calc_xtb_descriptors_single=interrupted
try:
 result=c.qspr_calc_xtb_descriptors_dataframe(pd.DataFrame({'SMILES':['CCO','CC']}),'SMILES')
 print('returned',result)
except KeyboardInterrupt as exc: print('INTERRUPTED',calls,repr(exc),'no result returned')
