from pathlib import Path
import hashlib,json,platform
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import run_saod2_analysis
P=Path('publication_readiness/verification/saod_step_fix_b9af6eb');old=Path('publication_readiness/verification/saod_multi_loo_88552fd/manifest.json');m=json.loads(old.read_text(encoding='utf8'))['panels']['amine'];src=Path('publication_readiness/benchmark_rc1/inputs')/(m['source']+'.csv');assert hashlib.sha256(src.read_bytes()).hexdigest()==m['sha256'];d=pd.read_csv(src).iloc[m['positions']].copy();d['record_id']=[f"{m['source']}_{i:05}" for i in m['positions']];d['compound_id']=d.record_id;d=d.set_index('record_id',drop=False);i,j=m['targets'];print('revision base b9af6eb python',platform.python_version(),'rdkit',rdkit.__version__,'input sha',m['sha256'],'protocol sha',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest())
for case in ('control','double','double_permuted'):
 x=d.copy()
 if case!='control':x.loc[[i,j],'expt']+=2*m['iqr']
 x=x.reset_index(drop=True)
 if case=='double_permuted':x=x.sample(frac=1,random_state=137).reset_index(drop=True)
 r=run_saod2_analysis(x,'smiles','expt');assert r['status']=='success' and not r['errors'],r['errors'];s=r['suspicion'].set_index('record_id').sort_index();details=r['own_series_details'];edges=r['own_series_edges'];print(case,'statuses',s.final_status_code.value_counts().to_dict(),'edges',edges.edge_status.value_counts().to_dict(),'warnings',r['warnings'],flush=True)
 if case=='control':assert not s.adjacent_broken_steps.gt(0).any() and s.final_status_code.eq('NO_ALERT').all()
 else:
  assert len(s)==7 and edges.edge_status.eq('нарушение шага ряда').sum()==2
  assert s.adjacent_broken_steps.gt(0).sum()==4 and s.final_status_code.eq('SERIES_STEP_REVIEW').sum()==4
  assert set(s.loc[s.adjacent_broken_steps.gt(0)].index)>={i,j}
  assert not s.loc[s.adjacent_broken_steps.gt(0),'final_status_code'].isin(['NO_ALERT','CONSISTENT']).any()
  assert details.loc[details.record_ids.isin([i,j]),'loo_rank_in_series'].notna().all()
  if case=='double':before=s[['final_status_code','adjacent_broken_steps']]
  else:pd.testing.assert_frame_equal(before,s[['final_status_code','adjacent_broken_steps']])
print('REAL DATA PASS')
