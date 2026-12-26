from pathlib import Path
import pandas as pd,networkx as nx,hashlib
from rdkit import Chem,rdBase
from modules.saod2_core import run_saod2_analysis
from modules.saod_analogs import compare,ORDER_CHANGE
p=Path('publication_readiness/verification/saod_ez_nist_a760')
records=[('13475-82-6','InChI=1S/C12H26/c1-10(8-11(2,3)4)9-12(5,6)7/h10H,8-9H2,1-7H3',49.0),('27656-49-1','InChI=1S/C12H24/c1-10(8-11(2,3)4)9-12(5,6)7/h8H,9H2,1-7H3/b10-8+',65.9),('27656-50-4','InChI=1S/C12H24/c1-10(8-11(2,3)4)9-12(5,6)7/h8H,9H2,1-7H3/b10-8-',63.2)]
def graph(m):
 g=nx.Graph();g.add_nodes_from(range(m.GetNumAtoms()));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds());return g
for cas,inc,v in records:
 m=Chem.MolFromInchi(inc);assert m and Chem.MolToInchi(m)==inc
 assert nx.is_isomorphic(graph(m),graph(Chem.MolFromInchi(records[0][1])))
 print(cas,Chem.MolToSmiles(m),Chem.MolToInchiKey(m),v)
d=pd.DataFrame([dict(record_id=c,s=Chem.MolToSmiles(Chem.MolFromInchi(i)),y=v) for c,i,v in records]);print('rdkit',rdBase.rdkitVersion,'protocol',hashlib.sha256((p/'PROTOCOL.md').read_bytes()).hexdigest())
for seed in (None,137):
 x=d if seed is None else d.sample(frac=1,random_state=seed).reset_index(drop=True);r=run_saod2_analysis(x,'s','y');assert not r['errors'],r['errors'];pairs,_=compare(r['processed']);q=pairs[pairs.change.eq(ORDER_CHANGE)];print('seed',seed,'status',r['status'],'pairs',len(q));print(q[['ids_a','ids_b','position','geometry','delta']].to_string(index=False));assert len(q)==2 and set(q.ids_a)=={'13475-82-6'} and set(q.ids_b)=={'27656-49-1','27656-50-4'}
 for z in q.itertuples():
  expected={'27656-49-1':('E',16.9),'27656-50-4':('Z',14.2)}[z.ids_b];assert z.position==3 and z.geometry==expected[0] and abs(z.delta-expected[1])<1e-9
print('PASS')
