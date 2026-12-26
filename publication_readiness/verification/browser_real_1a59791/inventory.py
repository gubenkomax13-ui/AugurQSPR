import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import inchi
for s in ['CC','CCO','CCC','CCCC','CCCCC','CCCCCC','C','CO','CC(C)C','CC(=O)O']:
 k=inchi.MolToInchiKey(Chem.MolFromSmiles(s)); ans=[]
 for typ in ['IR','Mass']:
  p=Path('spectral_descriptor_shards')/typ/(k[:2]+'.csv')
  if not p.exists(): ans.append(0);continue
  df=pd.read_csv(p,low_memory=False);ans.append(int((df.inchikey==k).sum()))
 print(s,k,*ans,flush=True)
