from pathlib import Path
import hashlib,pandas as pd
from rdkit import Chem,rdBase
P=Path(__file__).resolve().parent; R=P.parents[2]
def canon(s):
 m=Chem.MolFromSmiles(str(s));return Chem.MolToSmiles(m,isomericSmiles=True) if m else ''
data=pd.read_csv(P/'validation.csv',dtype={'cas':str});data['canonical']=data.smiles.map(canon); assert data.canonical.ne('').all()
print('rdkit',rdBase.rdkitVersion,'input',hashlib.sha256((P/'validation.csv').read_bytes()).hexdigest())
sources=[(P.parent/'saod_ester_25c1f0c/inputs.csv','smiles'),(P.parent/'saod_simple_series_74ab0a1/independent.csv','smiles'),(P.parent/'saod_simple_series_74ab0a1/ester_independent.csv','smiles')]
paths=list(R.glob('*/153.xlsx'))
if len(paths)==1:sources.append((paths[0],'SMILES'))
for path,col in sources:
 try:
  frame=pd.read_excel(path) if path.suffix=='.xlsx' else pd.read_csv(path)
  previous={canon(s) for s in frame[col].dropna()}
  print('source',path.name,'sha',hashlib.sha256(path.read_bytes()).hexdigest())
  for group,b in data.groupby('group'):
   print(group,'overlap CAS',','.join(b[b.canonical.isin(previous)].cas))
 except Exception as e: print('ERROR',path.name,str(e))
