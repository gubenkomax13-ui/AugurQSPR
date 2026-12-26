from pathlib import Path
import sys, json, hashlib, platform, subprocess, os
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import run_saod2_analysis
from modules.saod_analogs import compare,trends
P=Path(__file__).resolve().parent;ROOT=P.parents[2]
CONFIG={'ESOL':'measured log solubility in mols per litre','FreeSolv':'expt'}
TARGET=['*C → *O','*C → *N','*C → *F','*C → *Cl','*C → *CC']
def job(name):
 f=ROOT/'publication_readiness/benchmark_rc1/inputs'/(name+'.csv');col=CONFIG[name]; df=pd.read_csv(f);df['source_position']=np.arange(len(df));df=df[df.smiles.notna() & np.isfinite(pd.to_numeric(df[col],errors='coerce'))].sample(n=180,random_state=79).copy();df['record_id']=[f'{name}_{i:05}' for i in df.source_position];df['compound_id']=df.record_id
 r=run_saod2_analysis(df,'smiles',col);print('status',r['status'],'errors',r['errors'],'warnings',r['warnings'],flush=True);assert r['status'] in ['success','success_no_series'] and not r['errors'];d=r['processed'];pairs,nodes=compare(d);rev,_=compare(d.sample(frac=1,random_state=137));cols=['context','smiles_a','smiles_b','core','change','delta'];a=pairs[cols].sort_values(cols[:3]).reset_index(drop=True);b=rev[cols].sort_values(cols[:3]).reset_index(drop=True);pd.testing.assert_frame_equal(a,b);pairs.to_csv(P/(name+'_pairs_local.csv'),index=False,encoding='utf-8-sig');t=trends(pairs);t=t[t.change.isin(TARGET)];print('TARGET_TRENDS',t.to_string(index=False),flush=True)
 for target in TARGET:
  z=pairs[pairs.change.eq(target) & ~pairs.conflict_a & ~pairs.conflict_b];print('EXAMPLES',target, z[['smiles_a','smiles_b','groups_a','groups_b','value_a','value_b','delta','core']].head(3).to_dict('records'),flush=True)
 meta={'revision':'5cb7d19','dataset':name,'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),'positions':sorted(df.source_position.astype(int).tolist()),'python':platform.python_version(),'rdkit':rdkit.__version__,'pandas':pd.__version__,'seed':79,'permutation_seed':137,'status':r['status'],'warnings':r['warnings'],'pairs':len(pairs),'nodes':len(nodes),'selected_trends':t.to_dict('records')};(P/(name+'_summary.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8');print('PASS',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job(sys.argv[1])
 else:
  for name in CONFIG:
   with (P/(name+'.log')).open('w',encoding='utf8') as f:
    try:r=subprocess.run([sys.executable,__file__,name],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120);print(name,'exit',r.returncode,flush=True)
    except subprocess.TimeoutExpired:print(name,'TIMEOUT',flush=True)
