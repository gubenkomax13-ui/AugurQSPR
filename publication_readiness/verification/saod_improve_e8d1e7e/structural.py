from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib, json, platform, sys, time
import numpy as np, pandas as pd, rdkit, scipy, sklearn
from rdkit import Chem
from modules.saod2_core import saod2_prepare_structures
from modules.saod_groups import structural_groups
from modules.saod_analogs import compare, trends
P=Path(__file__).resolve().parent; R=P.parents[2]; f=R/'publication_readiness/benchmark_rc1/inputs/ESOL.csv'; started=time.time()
print('base e8d1e7e with 3.9 changes',platform.python_version(),rdkit.__version__,pd.__version__,scipy.__version__,sklearn.__version__,flush=True)
for path in [f,P/'PROTOCOL.md',P/'RULES.md',R/'modules/saod2_core.py',R/'modules/saod_groups.py',R/'modules/saod_analogs.py']:
 print('SHA256',path.name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
raw=pd.read_csv(f); raw['record_id']=[f'ESOL_{i:05d}' for i in range(len(raw))];raw['name']=raw['Compound ID'];prop='measured log solubility in mols per litre'
assert len(raw)>1000
data=saod2_prepare_structures(raw,'smiles',prop)
print('prepare',len(data),'valid',int(data.valid_structure.sum()),'value',int(pd.to_numeric(data.property_value,errors='coerce').notna().sum()),'secs',round(time.time()-started,1),flush=True)
pd.DataFrame(data.drop(columns=[c for c in data if data[c].map(lambda x: isinstance(x,(dict,list,tuple,set))).any()],errors='ignore')).to_csv(P/'prepared.csv',index=False)
groups,nodes=structural_groups(data);groups.to_csv(P/'groups.csv',index=False);nodes.to_csv(P/'nodes.csv',index=False)
print('groups',len(groups),'nodes',len(nodes),'secs',round(time.time()-started,1),flush=True)
pairs,inventory=compare(data);pairs.to_csv(P/'pairs.csv',index=False);inventory.to_csv(P/'analog_inventory.csv',index=False);trend=trends(pairs);trend.to_csv(P/'trends.csv',index=False)
print('pairs',len(pairs),'trend rows',len(trend),'secs',round(time.time()-started,1),flush=True)

def canonical(s):return Chem.MolToSmiles(Chem.MolFromSmiles(s),isomericSmiles=True)
templates=[]
for n in range(1,21):
 t=[('alkane','C'*n,'alkane','алкан'),('alcohol','C'*n+'O','alcohol','спирт'),('amine','C'*n+'N','amine','амин')]
 for atom in ('F','Cl','Br'):t.append(('halo_'+atom,'C'*n+atom,'haloalkane','галоген'))
 if n>=2:t += [('acid','C'*(n-1)+'C(=O)O','carboxylic_acid','карбоксил'),('aldehyde','C'*(n-1)+'C=O','aldehyde','альдегид'),('nitrile','C'*(n-1)+'C#N','nitrile','нитрил')]
 if n>=3:t.append(('methyl_ester','C'*(n-2)+'C(=O)OC','methyl_ester','сложный эфир'))
 for family,smi,cls,label in t:templates.append(dict(family=family,n=n,smiles=canonical(smi),expected_class=cls,expected_label=label))
lookup=defaultdict(list)
for row in data[data.valid_structure].itertuples(index=False):lookup[row.canonical_smiles].append(row)
node_lookup=nodes.set_index('smiles').to_dict('index') if not nodes.empty and nodes.smiles.is_unique else {}
oracle=[]
for t in templates:
 found=lookup.get(t['smiles'],[])
 if not found:continue
 classes=sorted({str(getattr(r,'chemical_class','')) for r in found});labels=node_lookup.get(t['smiles'],{}).get('classes','')
 oracle.append({**t,'record_ids':'|'.join(str(r.record_id) for r in found),'names':'|'.join(str(r.name) for r in found),'saod_classes':'|'.join(classes),'expected_class_match':classes==[t['expected_class']],'labels':labels,'expected_label_present':t['expected_label'] in str(labels).split(', ')})
o=pd.DataFrame(oracle);o.to_csv(P/'oracle_structures.csv',index=False)
group_keys=defaultdict(lambda:defaultdict(set))
for r in groups.itertuples(index=False):group_keys[r.smiles][r.rule].add((r.context,r.rule,r.common))
def common(a,b,rule=None):
 x=group_keys[a];y=group_keys[b];return sorted(set().union(*(x[k]&y[k] for k in x.keys()&y.keys() if rule is None or k==rule)))
hom=[]
for a,b in combinations(oracle,2):
 if a['family']!=b['family'] or abs(a['n']-b['n'])!=1:continue
 a,b=sorted([a,b],key=lambda z:z['n']);g=common(a['smiles'],b['smiles']);pr=common(a['smiles'],b['smiles'],'Профиль ряда')
 hom.append(dict(family=a['family'],n_a=a['n'],n_b=b['n'],smiles_a=a['smiles'],smiles_b=b['smiles'],names_a=a['names'],names_b=b['names'],profile=bool(pr),any_group=bool(g),rules='|'.join(sorted({z[1] for z in g}))))
h=pd.DataFrame(hom);h.to_csv(P/'oracle_homologs.csv',index=False)
pair_idx={frozenset([r.smiles_a,r.smiles_b]):r for r in pairs.itertuples(index=False)}
cross=[];cross_fam={'alkane','alcohol','amine','halo_F','halo_Cl','halo_Br'}
for a,b in combinations(oracle,2):
 if a['family'] not in cross_fam or b['family'] not in cross_fam or a['family']==b['family'] or a['n']!=b['n'] or a['n']<3:continue
 if a['family'].startswith('halo_') and b['family'].startswith('halo_'):continue
 r=pair_idx.get(frozenset([a['smiles'],b['smiles']]))
 cross.append(dict(n=a['n'],family_a=a['family'],family_b=b['family'],smiles_a=a['smiles'],smiles_b=b['smiles'],names_a=a['names'],names_b=b['names'],found=r is not None,relation=getattr(r,'relation',''),core=getattr(r,'core',''),change=getattr(r,'change',''),similarity=getattr(r,'similarity',np.nan)))
c=pd.DataFrame(cross);c.to_csv(P/'oracle_crossclass.csv',index=False)
summary=dict(rows=len(raw),valid=int(data.valid_structure.sum()),valid_values=int(pd.to_numeric(data.property_value,errors='coerce').notna().sum()),unique=int(data.loc[data.valid_structure,'canonical_smiles'].nunique()),oracle=len(o),class_match=int(o.expected_class_match.sum()),label_match=int(o.expected_label_present.sum()),homologs=len(h),homolog_profile=int(h.profile.sum()) if len(h) else 0,homolog_any=int(h.any_group.sum()) if len(h) else 0,cross_pairs=len(c),cross_found=int(c.found.sum()) if len(c) else 0,cross_core=int((c.found & c.core.fillna('').ne('')).sum()) if len(c) else 0,all_pairs=len(pairs),all_cross=int(pairs.relation.eq('разные').sum()),trends=len(trend),seconds=round(time.time()-started,2))
(P/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8');print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
