from pathlib import Path
import sys,json,hashlib,platform,subprocess,os
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import run_saod2_analysis
from modules.saod_analogs import compare,trends
P=Path(__file__).resolve().parent;root=P.parents[2];source=root/'publication_readiness/benchmark_rc1/inputs/Lipophilicity.csv';previous=root/'publication_readiness/verification/saod_analog_b601eff/Lipophilicity200/candidate_meta.json';targets=['*C → *O','*C → *N','*C → *F','*C → *Cl','*C → *CC']
def job():
 df=pd.read_csv(source);df['source_position']=np.arange(len(df));old=set(json.loads(previous.read_text(encoding='utf8'))['source_positions']);df=df[~df.source_position.isin(old)&df.smiles.notna()&np.isfinite(pd.to_numeric(df.exp,errors='coerce'))].sample(n=400,random_state=113).copy();assert not set(df.source_position)&old;df['record_id']=['L_%05d'%i for i in df.source_position];df['compound_id']=df.record_id
 meta=dict(revision='81e0cdc',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),positions=sorted(df.source_position.astype(int).tolist()),python=platform.python_version(),pandas=pd.__version__,rdkit=rdkit.__version__);(P/'input_meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
 r=run_saod2_analysis(df,'smiles','exp');print('STATUS',r['status'],'errors',r['errors'],'warnings',r['warnings'],flush=True);assert not r['errors'] and r['status'] in ('success','success_no_series');d=r['processed'];pairs,nodes=compare(d);rev,_=compare(d.sample(frac=1,random_state=137));cols=['context','smiles_a','smiles_b','core','change','delta'];pd.testing.assert_frame_equal(pairs[cols].sort_values(cols[:3]).reset_index(drop=True),rev[cols].sort_values(cols[:3]).reset_index(drop=True));pairs.to_csv(P/'pairs_local.csv',index=False,encoding='utf-8-sig');print('records',len(df),'nodes',len(nodes),'pairs',len(pairs),'permutation PASS',flush=True)
 for target in targets:
  x=pairs[pairs.change.eq(target)&~pairs.conflict_a&~pairs.conflict_b];v=x.groupby('core').delta.median();print('TARGET',target,'pairs',len(x),'cores',len(v),'negative',int((v<0).sum()),'positive',int((v>0).sum()),'zero',int((v==0).sum()),'median',v.median(),'range',v.min(),v.max(),flush=True);print('EXAMPLES',x[['smiles_a','smiles_b','groups_a','groups_b','value_a','value_b','delta','core']].head(3).to_dict('records'),flush=True)
 print('PASS',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (P/'result.log').open('w',encoding='utf8') as log:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=120);print('returncode',r.returncode,flush=True)
   except subprocess.TimeoutExpired:print('TIMEOUT',flush=True)
