import os,subprocess,sys,time
from pathlib import Path
import pandas as pd
from modules import qspr_core as c,descriptor_bank_core as b
p=Path(__file__).parent
for n in (1,2):
 bank=p/f'bank_{n}.csv'
 proc=subprocess.Popen([sys.executable,'-B','-u',str(p/'child.py'),str(n)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
 for line in proc.stdout:
  print(n,line.strip(),flush=True)
  if 'SECOND_WAIT' in line:proc.kill();proc.wait(timeout=15);break
 print('killed',proc.returncode,'bank_exists',bank.exists(),flush=True)
 df=pd.DataFrame({'SMILES':['CCO','CC'],'y':[10.,20.]})
 cached,missing,rep=b.descriptor_bank_get_cached_and_missing(df,'SMILES','quantum','xtb',bank_file=bank)
 print('after_crash cached',len(cached),'missing',len(missing),flush=True)
 out,_=c.qspr_calc_xtb_descriptors_dataframe(missing,'SMILES','y')
 b.descriptor_bank_append(out,'quantum','xtb',target_col='y',bank_file=bank)
 cached,missing,rep=b.descriptor_bank_get_cached_and_missing(df,'SMILES','quantum','xtb',bank_file=bank)
 print('after_restart',out.xtb_status.tolist(),'cached',len(cached),'missing',len(missing),flush=True)
