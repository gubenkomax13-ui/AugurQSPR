from pathlib import Path
import ctypes,hashlib,json,platform,time
import pandas as pd,rdkit,scipy,sklearn
ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent;R=P.parents[2];f=R/'publication_readiness/benchmark_rc1/inputs/ESOL.csv';t=time.time()
print('base e8d1e7e with 3.9 changes',platform.python_version(),rdkit.__version__,pd.__version__,scipy.__version__,sklearn.__version__,'input',hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
data=pd.read_csv(f);data['record_id']=[f'ESOL_{i:05d}' for i in range(len(data))];data['name']=data['Compound ID']
print('START FULL',len(data),'seconds',round(time.time()-t,1),flush=True)
z=run_saod2_analysis(data,'smiles','measured log solubility in mols per litre')
print('DONE FULL',z['status'],'errors',z['errors'],'warnings',z.get('warnings'),'seconds',round(time.time()-t,1),flush=True)
manifest={'status':z['status'],'errors':z['errors'],'warnings':z.get('warnings',[]),'algorithm_version':z.get('algorithm_version'),'config':z.get('saod_config'),'seconds':round(time.time()-t,3),'tables':{}}
for key,value in z.items():
 if isinstance(value,pd.DataFrame):
  manifest['tables'][key]={'rows':len(value),'columns':list(value.columns)}
  value.to_csv(P/f'full_{key}.csv',index=False)
(P/'full_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,default=str),encoding='utf8')
print('SAVED FULL',flush=True)
