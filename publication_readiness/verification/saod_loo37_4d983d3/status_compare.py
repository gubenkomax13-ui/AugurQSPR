from pathlib import Path
import sys, subprocess, types,json,pandas as pd
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent;ROOT=P.parents[2];MAN=ROOT/'publication_readiness/verification/saod_multi_loo_88552fd/manifest.json';I=ROOT/'publication_readiness/benchmark_rc1/inputs';COL={'amine':'expt','acid':'expt','ketone_ESOL':'measured log solubility in mols per litre','ketone_FreeSolv':'expt'}
def job():
 source=subprocess.check_output(['git','show','4d983d3:modules/saod2_core.py'],cwd=ROOT).decode('utf8');mod=types.ModuleType('saod36_reference');sys.modules[mod.__name__]=mod;exec(compile(source,'git:4d983d3/modules/saod2_core.py','exec'),mod.__dict__)
 manifest=json.loads(MAN.read_text(encoding='utf8'))
 for panel,col in COL.items():
  m=manifest['panels'][panel];d=pd.read_csv(I/(m['source']+'.csv')).iloc[m['positions']].copy();d['record_id']=[f"{m['source']}_{i:05}" for i in m['positions']];d['compound_id']=d.record_id;d=d.set_index('record_id',drop=False);i,j=m['targets'];q=m['iqr']
  for name,f1,f2 in [('control',0,0),('single_up',2,0),('single_down',-2,0),('double_same',2,2),('double_opposite',2,-2),('swap',0,0)]:
   w=d.copy();w.loc[i,col]+=f1*q;w.loc[j,col]+=f2*q
   if name=='swap':w.loc[i,col],w.loc[j,col]=d.loc[j,col],d.loc[i,col]
   data=w.reset_index(drop=True);a=mod.run_saod2_analysis(data,'smiles',col);b=run_saod2_analysis(data,'smiles',col);assert a['status']==b['status'] and a['errors']==b['errors'];sa=a['suspicion'].set_index('record_id').sort_index();sb=b['suspicion'].set_index('record_id').sort_index();pd.testing.assert_series_equal(sa.final_status_code,sb.final_status_code);print(panel,name,'statuses identical',len(sa),flush=True)
 print('24 CASES PASS',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (P/'status_compare_worker.log').open('w',encoding='utf8') as f:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120);print('exit_code',r.returncode);sys.exit(r.returncode)
   except subprocess.TimeoutExpired:print('TIMEOUT');sys.exit(124)
