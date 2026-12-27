from pathlib import Path
import hashlib,json
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent
source=P.parents[1]/'benchmark_rc1/inputs/FreeSolv.csv'
d=pd.read_csv(source); print('source sha256',hashlib.sha256(source.read_bytes()).hexdigest())
canon=lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
structures=d.smiles.map(canon); selections=[]
for n in range(1,9):
 target=canon('C'*n+'Cl'); pos=[int(i) for i in d.index[structures.eq(target)]]
 selections.append(dict(carbon=n,canonical=target,positions=pos)); print(n,pos,flush=True)
records=[]
for s in selections:
 if len(s['positions'])==1:
  i=s['positions'][0];records.append(dict(group='chloro_hydration',carbon=s['carbon'],smiles=d.at[i,'smiles'],value=d.at[i,'expt'],source_row=i))
pd.DataFrame(records,columns=['group','carbon','smiles','value','source_row']).to_csv(P/'local_inputs.csv',index=False)
(P/'local_manifest.json').write_text(json.dumps(dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),selection=selections),indent=2),encoding='utf8')
