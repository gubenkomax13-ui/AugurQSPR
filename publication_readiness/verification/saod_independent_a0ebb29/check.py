from pathlib import Path
import hashlib, platform
import networkx as nx, pandas as pd, numpy as np, rdkit
from rdkit import Chem
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analogs import compare, ORDER_CHANGE
p=Path('publication_readiness/verification/saod_independent_a0ebb29');old=p.parent/'alkene_bp_60c2679'; source=Path('файлы для проб/organic_compounds_normal_boiling_points_enriched.csv'); eligible=pd.read_csv(old/'eligible_local.csv'); ref=pd.read_csv(old/'NIST_153.csv'); original=pd.read_excel('файлы для проб/153.xlsx')
def plain(s):
 m=Chem.MolFromSmiles(s);Chem.RemoveStereochemistry(m);return Chem.MolToSmiles(m)
blocked={plain(s) for s in list(original.SMILES)+list(ref.smiles)}
d=eligible[~eligible.smiles.map(plain).isin(blocked)].drop_duplicates('smiles').copy();d['id']=['ind_%03d'%i for i in range(len(d))];d=d.reset_index(drop=True)
def graph(s):
 m=Chem.MolFromSmiles(s);g=nx.Graph();g.add_nodes_from(range(m.GetNumAtoms()));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds());return m,g
alk=d[~d.alkene];ene=d[d.alkene]; expected={}
for x in alk.itertuples():
 m,g=graph(x.smiles)
 for y in ene.itertuples():
  n,h=graph(y.smiles)
  if nx.is_isomorphic(g,h):
   b=next(b for b in n.GetBonds() if b.GetBondTypeAsDouble()==2);i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx();leaves=[k for k in h if h.degree(k)==1];paths=[nx.shortest_path(h,a,c) for a in leaves for c in leaves if a<c];v=[path for path in paths if any({u,w}=={i,j} for u,w in zip(path,path[1:]))];length=max(map(len,v));loc=min(min(path.index(i),path.index(j))+1 for path in v if len(path)==length); expected[(x.id,y.id)]=(loc,y.stereo,y.branched,y.temp-x.temp)
print('revision a0ebb29',platform.python_version(),rdkit.__version__,'source_sha',hashlib.sha256(source.read_bytes()).hexdigest(),'protocol_sha',hashlib.sha256((p/'PROTOCOL.md').read_bytes()).hexdigest());print('eligible',len(d),'alkanes',len(alk),'alkenes',len(ene),'expected pairs',len(expected),'unique structures overlap',len(set(d.smiles.map(plain)) & blocked))
for seed in (None,137):
 x=d if seed is None else d.sample(frac=1,random_state=seed);prepared=saod2_prepare_structures(x.rename(columns={'id':'record_id'}),'smiles','temp');pairs,_=compare(prepared);q=pairs[pairs.change.eq(ORDER_CHANGE)];actual={(r.ids_a,r.ids_b):(r.position,r.geometry,r.chain=='разветвлённая',r.delta) for r in q.itertuples()};print('seed',seed,'found',len(actual),'missing',len(expected.keys()-actual.keys()),'extra',len(actual.keys()-expected.keys())); mismatches=[]
 for k in expected.keys() & actual.keys():
  a=expected[k];b=actual[k]; geom={'NA_geometry':'-','unspecified':'?'}.get(a[1],a[1]);
  if a[0]!=b[0] or geom!=b[1] or a[2]!=b[2] or not np.isclose(a[3],b[3]):mismatches.append((k,a,b))
 print('attribute mismatches',len(mismatches),mismatches[:10]);print('stereo expected',pd.Series([v[1] for v in expected.values()]).value_counts().to_dict());pd.DataFrame([{'alkane':k[0],'alkene':k[1],'expected':str(v),'actual':str(actual.get(k))} for k,v in expected.items()]).to_csv(p/'comparison.csv',index=False);assert expected.keys()==actual.keys() and not mismatches
