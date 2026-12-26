from pathlib import Path
import pandas as pd,numpy as np,networkx as nx,json,hashlib,platform
from rdkit import Chem,rdBase
from modules.saod2_core import run_saod2_analysis
from modules.saod_analogs import compare,ORDER_CHANGE
p=Path('publication_readiness/verification/saod_ez_landolt_a760ee4');old=Path('publication_readiness/verification/alkene_bp_60c2679/NIST_153.csv');f=Path('файлы для проб/153.xlsx');a=pd.read_excel(f);ref=pd.read_csv(old);files=list(p.glob('*.json'));assert len(files)==8
rows=[json.loads(x.read_text(encoding='utf8')) for x in files];assert not set(x['cas'] for x in rows)&set(ref.CAS)
def graph(m):
 g=nx.Graph();g.add_nodes_from(range(m.GetNumAtoms()));g.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds());return g
expected={}
for r in rows:
 m=Chem.MolFromInchi(r['inchi']);g=graph(m); candidates=[row for row in a.itertuples() if nx.is_isomorphic(g,graph(Chem.MolFromSmiles(row.SMILES)))]
 assert len(candidates)==1,(r['cas'],len(candidates));alk=candidates[0];expected[(str(alk._1),r['cas'])]=(r['position'],r['expected_ez'],r['kelvin']-273.15-getattr(alk,'_4'))
 print(r['cas'],'alkane',alk.Name,'source',r['url'],flush=True)
# Excel tuple column names are not stable; use records instead.
print('python',platform.python_version(),'rdkit',rdBase.rdkitVersion,'source_sha',hashlib.sha256(f.read_bytes()).hexdigest(),'protocol_sha',hashlib.sha256((p/'PROTOCOL.md').read_bytes()).hexdigest())
selected=set(k[0] for k in expected)
df=pd.concat([pd.DataFrame({'record_id':a['№'].astype(str),'s':a.SMILES,'y':a['Bp exp']}).query('record_id in @selected'),pd.DataFrame([{'record_id':r['cas'],'s':r['smiles'],'y':r['kelvin']-273.15} for r in rows])],ignore_index=True)
for seed in (None,137):
 data=df if seed is None else df.sample(frac=1,random_state=seed).reset_index(drop=True)
 res=run_saod2_analysis(data,'s','y'); assert not res['errors'],res['errors']; pairs,_=compare(res['processed']);q=pairs[pairs.change.eq(ORDER_CHANGE)];actual={(str(x.ids_a),str(x.ids_b)):(x.position,x.geometry,x.delta) for x in q.itertuples()};print('seed',seed,'status',res['status'],'expected',len(expected),'found',len(actual),'missing',len(expected.keys()-actual.keys()),'extra',len(actual.keys()-expected.keys()))
 errors=[]
 for key in expected.keys() & actual.keys():
  x,y=expected[key],actual[key]
  if x[:2]!=y[:2] or not np.isclose(x[2],y[2]):errors.append((key,x,y))
 print('errors',errors,'warnings',res['warnings']); assert expected.keys()==actual.keys() and not errors
 q.to_csv(p/('pairs_'+str(seed)+'.csv'),index=False,encoding='utf-8-sig')
print('PASS')
