from pathlib import Path
import json
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent
queries={'ароматическое кольцо':'[a]','нитрил':'[CX2]#[NX1]','фенол':'[c][OX2H1]','галоген':'[#6]-[F,Cl,Br,I]'}
patterns={k:Chem.MolFromSmarts(v) for k,v in queries.items()};nodes=pd.read_csv(P/'nodes.csv').fillna('');summary=[];differences=[]
for label,query in patterns.items():
 expected=[]; observed=[]
 for row in nodes.itertuples(index=False):
  mol=Chem.MolFromSmiles(row.smiles);want=bool(mol.HasSubstructMatch(query));found=label in row.classes.split(', ');expected.append(want);observed.append(found)
  if want!=found:differences.append(dict(label=label,smiles=row.smiles,names=row.names,ids=row.ids,rdkit_template=want,saod_label=found,all_saod_labels=row.classes))
 summary.append(dict(label=label,smarts=queries[label],structures=len(nodes),expected=sum(expected),observed=sum(observed),mismatches=sum(a!=b for a,b in zip(expected,observed))))
pd.DataFrame(summary).to_csv(P/'label_audit.csv',index=False);pd.DataFrame(differences,columns=['label','smiles','names','ids','rdkit_template','saod_label','all_saod_labels']).to_csv(P/'label_differences.csv',index=False)
print(json.dumps(summary,ensure_ascii=False,indent=2))
