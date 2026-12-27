from pathlib import Path
import subprocess,sys,json,time
P=Path(__file__).resolve().parent;t=time.time()
with (P/'full_child.log').open('w',encoding='utf8') as log:
 try:
  p=subprocess.run([sys.executable,str(P/'full_calc.py')],stdout=log,stderr=subprocess.STDOUT,timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  result={'returncode':p.returncode,'timeout':False,'seconds':round(time.time()-t,3)}
 except subprocess.TimeoutExpired:
  result={'returncode':None,'timeout':True,'seconds':round(time.time()-t,3)}
(P/'full_process.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result,flush=True)
