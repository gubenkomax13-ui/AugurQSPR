from pathlib import Path
import importlib.util,json,hashlib,time,collections
import pandas as pd
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('analogs_initial',P/'run.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
print('PROTOCOL_REPRESENTATION_SHA256',hashlib.sha256((P/'PROTOCOL_REPRESENTATION.md').read_bytes()).hexdigest(),flush=True)

def graph(items,gen,kind):
 rows=[]
 for r in items:
  mol=Chem.MolFromSmiles(r['canonical']);r['fp']=gen.GetCountFingerprint(mol) if kind=='count_stereo' else gen.GetFingerprint(mol)
 for i,a in enumerate(items):
  for b in items[i+1:]:
   if a['canonical']==b['canonical'] or a['features']!=b['features']:continue
   sim=DataStructs.TanimotoSimilarity(a['fp'],b['fp'])
   if sim>=.5:rows.append((min(a['id'],b['id']),max(a['id'],b['id']),float(sim)))
 return sorted(rows)

for name in base.CONFIG:
 d,path,smiles,prop=base.load(name);d['input_smiles']=d[smiles];d['input_property']=d[prop]
 _,orig,_=base.cand(d);_,perm,_=base.cand(d.sample(frac=1,random_state=137).reset_index(drop=True))
 can={x['id']:x['canonical'] for x in orig}
 previous=pd.read_csv(P/name/'candidate_pairs.csv');prev={(r.id_a,r.id_b) for r in previous.itertuples()}
 for kind in ('bit_stereo','count_stereo'):
  start=time.perf_counter();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
  rows=graph(orig,gen,kind);rev=graph(perm,gen,kind)
  keys=lambda a:{(x,y,round(v,12)) for x,y,v in a};assert keys(rows)==keys(rev)
  neighbors=collections.defaultdict(set)
  for x,y,v in rows:neighbors[x].add(can[y]);neighbors[y].add(can[x])
  pairs={(x,y) for x,y,v in rows}
  summary={'dataset':name,'kind':kind,'pairs':len(rows),'records_ge1':sum(len(v)>=1 for v in neighbors.values()),'records_ge2_distinct':sum(len(v)>=2 for v in neighbors.values()),'overlap_original':len(prev&pairs),'new_pairs':len(pairs-prev),'lost_pairs':len(prev-pairs),'permutation_difference':len(keys(rows)^keys(rev)),'elapsed_s':time.perf_counter()-start}
  (P/name/(kind+'_meta.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');pd.DataFrame(rows,columns=['id_a','id_b','similarity']).to_csv(P/name/(kind+'_pairs_local.csv'),index=False);print(json.dumps(summary,ensure_ascii=False),flush=True)
examples=[('E_Z','C/C=C/CC','C/C=C\\CC'),('alcohol_C8_C9','CCCCCCCCO','CCCCCCCCCO')]
for label,a,b in examples:
 print('example',label,end=' ')
 for name,gen,count in [('bit',rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048),False),('bit_stereo',rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),False),('count_stereo',rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),True)]:
  ma,mb=Chem.MolFromSmiles(a),Chem.MolFromSmiles(b);f=gen.GetCountFingerprint if count else gen.GetFingerprint;print(name,round(DataStructs.TanimotoSimilarity(f(ma),f(mb)),6),end=' ')
 print(flush=True)
