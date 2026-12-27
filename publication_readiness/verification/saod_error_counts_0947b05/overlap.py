"""Check exact canonical structures against explicitly listed prior panel inputs."""
from pathlib import Path
import hashlib,json
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent; V=P.parent
paths=[V/'saod_ester_25c1f0c/inputs.csv',V/'saod_simple_series_74ab0a1/independent.csv',V/'saod_simple_series_74ab0a1/ester_independent.csv',V/'saod_endpoint_c6bf1de/validation.csv',V/'saod_dual_endpoint_4988a52/external.csv',V/'saod_pair_hypotheses_7e005fc/melting_inputs.csv']
def canonical(s):
 m=Chem.MolFromSmiles(str(s));return Chem.MolToSmiles(m) if m else None
old={}; source=[]
for f in paths:
 d=pd.read_csv(f); col=next((c for c in d.columns if c.lower()=='smiles'),None)
 if col is None:raise RuntimeError(str(f))
 source.append(dict(path=str(f.relative_to(V)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 for x in d[col]: old.setdefault(canonical(x),[]).append(str(f.relative_to(V)))
manifest=json.loads((V/'saod_dual_endpoint_4988a52/broad_manifest.json').read_text())
for cfg in manifest:
 f=P.parents[1]/'benchmark_rc1/inputs'/f"{cfg['dataset']}.csv";d=pd.read_csv(f)
 for i in cfg['positions']:old.setdefault(canonical(d.iloc[i]['smiles']),[]).append(f"broad:{cfg['dataset']}:{i}")
out=[]
for f in [P/'inputs.csv',P/'followup_inputs.csv']:
 for row in pd.read_csv(f).itertuples(index=False):
  out.append(dict(group=row.group,carbon=row.carbon,smiles=row.smiles,prior_panels=sorted(set(old.get(canonical(row.smiles),[])))))
(P/'overlap.json').write_text(json.dumps(dict(scope='specified prior panel inputs only; not all past analyses',sources=source,results=out),indent=2),encoding='utf8')
print(json.dumps(out,indent=2))
