from pathlib import Path
import hashlib,json,platform,sys
import numpy as np,pandas as pd,rdkit,scipy,sklearn
from modules.saod2_core import run_saod2_analysis
from pair_hypotheses import pair_hypotheses
P=Path(__file__).resolve().parent;D=P.parent;R=P.parents[2];old=D/'saod_dual_endpoint_4988a52'; I=R/'publication_readiness/benchmark_rc1/inputs'
files=[D/'saod_ester_25c1f0c/inputs.csv',D/'saod_simple_series_74ab0a1/independent.csv',D/'saod_simple_series_74ab0a1/ester_independent.csv',D/'saod_endpoint_c6bf1de/validation.csv']
print('baseline 7e005fc',platform.python_version(),rdkit.__version__,scipy.__version__,sklearn.__version__,'protocol',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
groups=[]
for f in files:
 print('INPUT',f.name,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 for group,b in pd.read_csv(f).groupby('group'):
  b=b.sort_values('carbon').copy();b['record_id']=[f'{group}_{c}' for c in b.carbon];b['compound_id']=b.record_id;groups.append((group,b,'smiles','value'))
mf=old/'broad_manifest.json';print('MANIFEST',hashlib.sha256(mf.read_bytes()).hexdigest(),flush=True)
for cfg in json.loads(mf.read_text(encoding='utf8')):
 f=I/(cfg['dataset']+'.csv');assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['source_sha256'];b=pd.read_csv(f).iloc[cfg['positions']].copy();b['record_id']=cfg['ids'];b['compound_id']=b.record_id;groups.append(('long_'+cfg['dataset']+'_'+cfg['family'],b,'smiles',cfg['property']))
f=old/'external.csv';b=pd.read_csv(f).sort_values('carbon').copy();b['record_id']=['NIST_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;groups.append(('NIST_alkane_formation',b,'smiles','value'));print('INPUT external',hashlib.sha256(f.read_bytes()).hexdigest(),'groups',len(groups),flush=True)
assert len(groups)==12,len(groups)
rows=[]
for name,b,smi,prop in groups:
 b=b.set_index('record_id',drop=False);ids=list(b.index);n=len(ids);mid=ids[n//2];inner=[ids[1],ids[-2]];q=float(np.subtract(*np.percentile(b[prop],[75,25])));assert q>0
 cases=[('control',{}),('opposite',{ids[0]:q,ids[-1]:-q}),('same',{ids[0]:q,ids[-1]:q}),('swap',None),('inner_pair',{inner[0]:q,inner[1]:-q}),('end_and_inner',{ids[0]:q,mid:-q}),('single_end',{ids[0]:q}),('single_inner',{mid:q})]
 for case,changes in cases:
  d=b.copy()
  if changes is None:d.loc[ids[0],prop],d.loc[ids[-1],prop]=d.loc[ids[-1],prop],d.loc[ids[0],prop];target={ids[0],ids[-1]}
  else:
   for k,v in changes.items():d.loc[k,prop]+=v
   target=set(changes)
  z=run_saod2_analysis(d.reset_index(drop=True),smi,prop)
  if z['status']!='success' or z['errors']:
   print('SKIP',name,case,z['status'],str(z['errors']),flush=True);rows.append(dict(panel=name,case=case,n=n,available=False,reason=str(z['errors'])));continue
  p=z['own_series_details'];p=p[p.series_id.astype(str).str.startswith('profile::')]
  if len(p)!=n:
   print('SKIP',name,case,'profile rows',len(p),'expected',n,flush=True);rows.append(dict(panel=name,case=case,n=n,available=False,reason=f'profile points {len(p)}'));continue
  h=pair_hypotheses(p)
  if h.empty:rows.append(dict(panel=name,case=case,n=n,available=False,reason='no complete LOO'));continue
  r={'panel':name,'case':case,'n':n,'available':True,'targets':len(target),'total_pairs':len(h)}
  for prefix in ['hypothesis','baseline']:
   top=h[h[prefix+'_rank']==1];r[prefix+'_top_pairs']=len(top);r[prefix+'_top_involves_target']=any(bool({a,b}&target) for a,b in zip(top['first'],top['second']))
   if len(target)==2:
    hit=h[[{a,b}==target for a,b in zip(h['first'],h['second'])]];assert len(hit)==1
    one=hit.iloc[0];r[prefix+'_true_pair_rank']=int(one[prefix+'_rank']);r[prefix+'_true_pair_ties']=int(one[prefix+'_tie_size'])
  rows.append(r);print(json.dumps(r),flush=True)
  pd.DataFrame(rows).to_csv(P/'results.csv',index=False)
pd.DataFrame(rows).to_csv(P/'results.csv',index=False);print('PASS',len(rows),flush=True)
