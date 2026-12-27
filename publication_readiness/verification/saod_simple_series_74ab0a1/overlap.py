from pathlib import Path
import hashlib,pandas as pd
from rdkit import Chem,rdBase
P=Path(__file__).resolve().parent;I=P.parents[2]/'publication_readiness/benchmark_rc1/inputs'
def canon(s):
 m=Chem.MolFromSmiles(s)
 return Chem.MolToSmiles(m,isomericSmiles=True) if m else None
data=pd.read_csv(P/'independent.csv',dtype={'cas':str});data['canon']=data.smiles.map(canon)
assert data.canon.notna().all()
print('rdkit',rdBase.rdkitVersion,'NIST',hashlib.sha256((P/'independent.csv').read_bytes()).hexdigest())
for name in ['FreeSolv','ESOL','Lipophilicity']:
 path=I/(name+'.csv');df=pd.read_csv(path);other={canon(s) for s in df.smiles.dropna()};print(name,hashlib.sha256(path.read_bytes()).hexdigest())
 for group,b in data.groupby('group'):
  overlap=b[b.canon.isin(other)]
  print(group,'matching structures',len(overlap),'CAS',','.join(overlap.cas))
