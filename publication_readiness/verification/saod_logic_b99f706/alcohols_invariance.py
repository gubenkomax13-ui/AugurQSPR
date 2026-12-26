from pathlib import Path
import numpy as np,pandas as pd,re,json,time
from rdkit import Chem
from modules.saod2_core import run_saod2_analysis
P=Path('publication_readiness/verification/saod_logic_b99f706'); inp=Path('publication_readiness/benchmark_rc1/inputs')
for name,col in [('ESOL','measured log solubility in mols per litre'),('FreeSolv','expt')]:
 df=pd.read_csv(inp/(name+'.csv'));df['source_position']=np.arange(len(df));cs=[]
 for s in df.smiles:
  m=Chem.MolFromSmiles(str(s));cs.append(Chem.MolToSmiles(m) if m else '')
 df['_canonical']=cs;df=df[df._canonical.str.fullmatch(r'C{2,12}O') & np.isfinite(pd.to_numeric(df[col],errors='coerce'))].copy();df=df.sort_values(['_canonical','source_position'],key=lambda x:x.str.len() if x.name=='_canonical' else x).reset_index(drop=True);df['record_id']=[f'{name}_{i:05}' for i in df.source_position];df['compound_id']=df.record_id
 base=pd.read_csv(P/'alcohols'/name/'baseline'/'suspicion.csv').set_index('record_id')
 for case in ('permuted','affine'):
  d=df.sample(frac=1,random_state=137).reset_index(drop=True) if case=='permuted' else df.copy()
  if case=='affine':d[col]=2*d[col]+10
  t=time.perf_counter();r=run_saod2_analysis(d,'smiles',col);out=P/'alcohols'/name/case;out.mkdir(parents=True,exist_ok=True)
  x=r['suspicion'];x.to_csv(out/'suspicion.csv',index=False,encoding='utf-8-sig'); joined=base[['final_status_code']].join(x.set_index('record_id')[['final_status_code']],lsuffix='_before',rsuffix='_after');change=joined[joined.final_status_code_before!=joined.final_status_code_after]
  meta={'dataset':name,'case':case,'status':r['status'],'warnings':r['warnings'],'errors':r['errors'],'elapsed_s':time.perf_counter()-t,'changed_status':change.to_dict('index')};(out/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(meta,ensure_ascii=False),flush=True)
