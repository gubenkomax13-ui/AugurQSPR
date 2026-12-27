import subprocess,sys,time
from pathlib import Path
P=Path(__file__).resolve().parent
for i in range(4):
 with (P/f'broad_{i}.log').open('w',encoding='utf8') as out:
  try:
   p=subprocess.run([sys.executable,str(P/'broad.py'),str(i)],stdout=out,stderr=subprocess.STDOUT,timeout=120)
   print('PANEL',i,'exit',p.returncode,flush=True)
  except subprocess.TimeoutExpired:
   print('PANEL',i,'TIMEOUT after 120s',flush=True)
