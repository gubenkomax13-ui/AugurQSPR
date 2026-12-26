from pathlib import Path
import os,sys,json,time,re,hashlib,subprocess
import numpy as np,pandas as pd
from rdkit import Chem
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent
DATA={'ESOL':('ESOL.csv','measured log solubility in mols per litre'),'FreeSolv':('FreeSolv.csv','expt')}
def worker(dataset,case):
 from modules.saod2_core import run_saod2_analysis
 p=ROOT/'publication_readiness/benchmark_rc1/inputs'/DATA[dataset][0]; prop=DATA[dataset][1]
 df=pd.read_csv(p);df['source_position']=np.arange(len(df)); can=[]
 for smiles in df.smiles:
  mol=Chem.MolFromSmiles(str(smiles));can.append(Chem.MolToSmiles(mol) if mol else '')
 df['_canonical']=can;df=df[df._canonical.str.fullmatch(r'C{2,12}O') & np.isfinite(pd.to_numeric(df[prop],errors='coerce'))].copy()
 df=df.sort_values(['_canonical','source_position'],key=lambda x:x.str.len() if x.name=='_canonical' else x).reset_index(drop=True)
 df['record_id']=[f'{dataset}_{i:05}' for i in df.source_position];df['compound_id']=df.record_id
 i=len(df)//2; selected=df.loc[i,'record_id'];offset=2*float(df[prop].quantile(.75)-df[prop].quantile(.25))
 if case=='injected':df.loc[i,prop]+=offset
 t=time.perf_counter();res=run_saod2_analysis(df,'smiles',prop);elapsed=time.perf_counter()-t
 d=OUT/'alcohols'/dataset/case;d.mkdir(parents=True,exist_ok=True)
 meta={'dataset':dataset,'case':case,'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'selected_source_positions':df.source_position.astype(int).tolist(),'injected_record_id':selected,'injection_offset':offset,'status':res.get('status'),'errors':res.get('errors',[]),'warnings':res.get('warnings',[]),'elapsed_s':elapsed,'membership_rows':len(res.get('series_memberships',[])),'series':len(res.get('own_series_summary',[]))}
 for key in ('suspicion','analysis_inclusion_table','own_series_summary','own_series_details','series_memberships','reference_comparison_details','transformation_details'):
  if isinstance(res.get(key),pd.DataFrame):res[key].to_csv(d/(key+'.csv'),index=False,encoding='utf-8-sig')
 (d/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(meta,ensure_ascii=False),flush=True)
def main():
 print('PROTOCOL_ALCOHOLS',hashlib.sha256((OUT/'PROTOCOL_ALCOHOLS.md').read_bytes()).hexdigest(),flush=True)
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONPATH=str(ROOT))
 for dataset in DATA:
  for case in ('baseline','injected'):
   dest=OUT/'alcohols'/dataset/case;dest.mkdir(parents=True,exist_ok=True)
   with (dest/'worker.log').open('w',encoding='utf8') as log:
    try:r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker',dataset,case],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120);status={'returncode':r.returncode,'timeout':False}
    except subprocess.TimeoutExpired:status={'returncode':None,'timeout':True}
   (dest/'execution.json').write_text(json.dumps(status),encoding='utf8');print(dataset,case,status,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:worker(sys.argv[2],sys.argv[3])
 else:main()
