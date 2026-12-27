from pathlib import Path
from itertools import combinations
import hashlib, json, platform, sys
import numpy as np, pandas as pd, rdkit
from modules.saod2_core import saod2_prepare_structures
from modules.saod_groups import structural_groups
P=Path(__file__).resolve().parent; root=P.parents[2]
name=sys.argv[1]; prop={'FreeSolv':'expt','ESOL':'measured log solubility in mols per litre'}[name]
f=root/'publication_readiness/benchmark_rc1/inputs'/f'{name}.csv'
print('revision 904d48f',name,'input sha256',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol sha256',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),'python',platform.python_version(),'rdkit',rdkit.__version__,flush=True)
d=saod2_prepare_structures(pd.read_csv(f),'smiles',prop)
d=d[d.valid_structure & d.property_value.notna() & ~d.duplicate_conflict]
vals=d.groupby(['experimental_context_id','canonical_smiles']).property_value.median()
g,_=structural_groups(d); g=g[g.scope.eq('Один тип замены')]
edges=[]
for (ctx,rule,core), b in g.groupby(['context','rule','common']):
 for a,z in combinations(list(b.itertuples()),2):
  if ' | ' in a.variation or ' | ' in z.variation or a.variation==z.variation: continue
  if a.variation>z.variation:a,z=z,a
  edges.append((ctx,rule,core,a.variation,z.variation,a.smiles,z.smiles))
e=pd.DataFrame(edges,columns=['ctx','rule','core','a','b','s1','s2']).drop_duplicates().reset_index(drop=True)
e['v1']=[vals.loc[c,s] for c,s in zip(e.ctx,e.s1)];e['v2']=[vals.loc[c,s] for c,s in zip(e.ctx,e.s2)]
refs=[]
for row in e.itertuples():
 b=e[(e.ctx==row.ctx)&(e.rule==row.rule)&(e.a==row.a)&(e.b==row.b)&(e.core!=row.core)&~e.s1.isin([row.s1,row.s2])&~e.s2.isin([row.s1,row.s2])]
 if b.core.nunique()>=3: refs.append((row.Index,[z.index.to_numpy() for _,z in b.groupby('core')]))
print('edges',len(e),'eligible edges',len(refs),'eligible molecules',len(set(e.loc[[i for i,_ in refs],'s1'])|set(e.loc[[i for i,_ in refs],'s2'])),flush=True)
v1=e.v1.to_numpy();v2=e.v2.to_numpy();s1=e.s1.to_numpy();s2=e.s2.to_numpy();cores=e.core.to_numpy()
def scores(target=None,shift=0):
 delta=(v2+shift*(s2==target))-(v1+shift*(s1==target)); out={}; signed=[]
 for i,idx in refs:
  frame=np.array([np.median(delta[j]) for j in idx]); med=np.median(frame); scale=max(1.4826*np.median(np.abs(frame-med)),.25); score=abs(delta[i]-med)/scale
  for sm in (s1[i],s2[i]):out[sm]=max(out.get(sm,0),score)
  signed.append((delta[i],med,scale,score))
 return out,signed
base,details=scores(); print('clean flags',sum(v>=3 for v in base.values()),'of',len(base),'sign agreement',sum(x*y>0 for x,y,_,_ in details),'of',len(details),flush=True)
# bounded reproducible sample across all eligible structures
rng=np.random.default_rng(42); targets=sorted(base); targets=sorted(rng.choice(targets,size=min(5,len(targets)),replace=False))
res=[]
for t in targets:
 for shift in [2,-2]:
  ss,_=scores(t,shift); top=max(ss.values()); res.append(dict(target=t,shift=shift,flag=ss[t]>=3,rank=1+sum(v>ss[t] for v in ss.values()),ties=sum(v==top for v in ss.values()),other=sum(v>=3 for k,v in ss.items() if k!=t)))
r=pd.DataFrame(res);r.to_csv(P/(name+'_injections.csv'),index=False)
print('injections',len(r),'detected',int(r.flag.sum()),'top1_including_ties',int((r['rank']==1).sum()),'median other flags',float(r.other.median()),flush=True)
print('PASS',flush=True)
