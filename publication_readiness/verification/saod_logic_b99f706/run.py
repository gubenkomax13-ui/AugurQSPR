from pathlib import Path
import os, sys, json, hashlib, time, subprocess, platform
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
DATA={'ESOL':('ESOL.csv','measured log solubility in mols per litre'), 'FreeSolv':('FreeSolv.csv','expt'), 'Lipophilicity':('Lipophilicity.csv','exp')}

def worker(dataset, case):
 from modules.saod2_core import run_saod2_analysis
 import sklearn, rdkit
 p=ROOT/'publication_readiness'/'benchmark_rc1'/'inputs'/DATA[dataset][0]
 prop=DATA[dataset][1]; df=pd.read_csv(p); df['source_position']=np.arange(len(df))
 df=df[df.smiles.notna() & np.isfinite(pd.to_numeric(df[prop],errors='coerce'))].sample(n=60,random_state=42).copy().reset_index(drop=True)
 df['record_id']=[f'{dataset}_{i:05}' for i in df.source_position]; df['compound_id']=df.record_id
 selected=np.random.default_rng(43).choice(len(df),size=3,replace=False)
 original=df[prop].copy(); iqr=float(original.quantile(.75)-original.quantile(.25))
 if case=='injected': df.loc[selected,prop]=df.loc[selected,prop]+2*iqr
 if case=='permuted': df=df.sample(frac=1,random_state=137).reset_index(drop=True)
 if case=='affine': df[prop]=2*df[prop]+10
 t=time.perf_counter(); result=run_saod2_analysis(df,'smiles',prop); elapsed=time.perf_counter()-t
 dest=OUT/dataset/case; dest.mkdir(parents=True,exist_ok=True)
 meta={'dataset':dataset,'case':case,'input':str(p.relative_to(ROOT)),'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'python':platform.python_version(),'rdkit':rdkit.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'revision':'b99f706','elapsed_s':elapsed,'selected_source_positions':df.source_position.sort_values().tolist(),'injected_source_positions':sorted(int(x) for x in pd.read_csv(p).iloc[[]].index.tolist()) if False else sorted(int(x) for x in (df.set_index('record_id').loc[[f'{dataset}_{int(v):05}' for v in []], 'source_position'] if False else pd.read_csv(p).iloc[[]].index)), 'status':result.get('status'),'failed_stage':result.get('failed_stage'),'errors':result.get('errors',[]),'warnings':result.get('warnings',[]),'membership_rows':len(result.get('series_memberships',[])),'series':len(result.get('own_series_summary',[]))}
 # IDs come from the fixed pre-permutation draw.
 source=pd.read_csv(p); source['source_position']=np.arange(len(source)); source=source[source.smiles.notna() & np.isfinite(pd.to_numeric(source[prop],errors='coerce'))].sample(n=60,random_state=42).reset_index(drop=True)
 meta['injected_source_positions']=sorted(source.loc[selected,'source_position'].astype(int).tolist()); meta['injection_offset']=2*iqr
 for key in ('suspicion','checkability','analysis_inclusion_table','own_series_summary','own_series_details','series_memberships','reference_comparison_details','transformation_details'):
  table=result.get(key)
  if isinstance(table,pd.DataFrame): table.to_csv(dest/(key+'.csv'),index=False,encoding='utf-8-sig')
 (dest/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({'dataset':dataset,'case':case,'status':meta['status'],'elapsed_s':round(elapsed,2),'series':meta['series'],'errors':meta['errors']},ensure_ascii=False),flush=True)

def main():
 print('PROTOCOL',hashlib.sha256((OUT/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONPATH=str(ROOT))
 env['PATH']=str(Path(sys.executable).parent)+os.pathsep+str(Path(sys.executable).parent/'Library'/'bin')+os.pathsep+env['PATH']
 for dataset in DATA:
  cases=['baseline','permuted','injected']+(['affine'] if dataset=='ESOL' else [])
  for case in cases:
   dest=OUT/dataset/case;dest.mkdir(parents=True,exist_ok=True)
   with (dest/'worker.log').open('w',encoding='utf8') as log:
    try:
     p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker',dataset,case],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
     result={'returncode':p.returncode,'timeout':False}
    except subprocess.TimeoutExpired:result={'returncode':None,'timeout':True}
   (dest/'execution.json').write_text(json.dumps(result,indent=2),encoding='utf8')
   print(dataset,case,result,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1: worker(sys.argv[2],sys.argv[3])
 else:main()
