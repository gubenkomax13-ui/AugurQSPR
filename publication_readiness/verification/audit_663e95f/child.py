import sys,time
from pathlib import Path
import pandas as pd
from modules import qspr_core as c,descriptor_bank_core as b
p=Path(__file__).parent
bank=p/('bank_'+sys.argv[1]+'.csv')
df=pd.DataFrame({'SMILES':['CCO','CC'],'y':[10.,20.]})
real=c.qspr_calc_xtb_descriptors_single
calls=[]
def wrapped(*args,**kw):
 if calls:
  print('SECOND_WAIT',flush=True)
  while True: time.sleep(1)
 x=real(*args,**kw);calls.append(x);print('FIRST_DONE',x['xtb_status'],x['xtb_energy_hartree'],flush=True);return x
c.qspr_calc_xtb_descriptors_single=wrapped
out,rep=c.qspr_calc_xtb_descriptors_dataframe(df,'SMILES','y')
b.descriptor_bank_append(out,'quantum','xtb',target_col='y',bank_file=bank)
