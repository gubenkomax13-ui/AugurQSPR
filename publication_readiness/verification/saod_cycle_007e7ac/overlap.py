from pathlib import Path
import hashlib,json
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent;R=P.parents[2];V=P.parent
targets=pd.read_csv(P/'inputs.csv');canon=lambda s:Chem.MolToSmiles(Chem.MolFromSmiles(str(s)),isomericSmiles=True)
needed={canon(s):s for s in targets.smiles};results={v:[] for v in needed.values()};sources=[]
paths=[R/'publication_readiness/benchmark_rc1/inputs'/f'{name}.csv' for name in ['ESOL','FreeSolv','Lipophilicity']]
paths += [V/'saod_error_counts_0947b05'/x for x in ['inputs.csv','followup_inputs.csv','local_inputs.csv']]
paths += [V/'saod_ester_25c1f0c/inputs.csv',V/'saod_simple_series_74ab0a1/ester_independent.csv']
for f in paths:
 data=pd.read_csv(f);col=next(c for c in data.columns if c.lower()=='smiles')
 sources.append(dict(path=str(f.relative_to(R)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 for i,s in enumerate(data[col]):
  m=Chem.MolFromSmiles(str(s))
  if not m:continue
  cs=Chem.MolToSmiles(m,isomericSmiles=True)
  if cs in needed:results[needed[cs]].append(dict(source=str(f.relative_to(R)),row=i))
(P/'overlap.json').write_text(json.dumps(dict(scope='specified benchmark and immediately prior SAOD inputs; not all historical datasets or primary papers',sources=sources,matches=results),indent=2),encoding='utf8')
print(json.dumps(results,indent=2))
