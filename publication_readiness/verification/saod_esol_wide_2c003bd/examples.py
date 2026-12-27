from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'prepared.csv');names=['Methanol','Ethanol','1-Propanol','1-Butanol','Propane','1-Chloropropane','Bromobenzene','Chlorobenzene']
d[d.name.isin(names)][['record_id','name','input_smiles','canonical_smiles','property_value','chemical_class']].to_csv(P/'property_examples.csv',index=False)
core=pd.read_csv(P/'full_transformation_table.csv');core=core[(core.name_a=='Bromobenzene')&(core.name_b=='Chlorobenzene')]
other=pd.read_csv(P/'pairs.csv');other=other[(other.name_a=='Bromobenzene')&(other.name_b=='Chlorobenzene')]
assert len(core)==len(other)==1
a=core.iloc[0];b=other.iloc[0];assert abs(a.delta_a_minus_b+b.delta)<1e-12
pd.DataFrame([dict(module='core',rule=a.transformation_id,name_a=a.name_a,name_b=a.name_b,value_a=a.value_a,value_b=a.value_b,definition='A - B',delta=a.delta_a_minus_b),dict(module='analogs',rule=b.change,name_a=b.name_a,name_b=b.name_b,value_a=b.value_a,value_b=b.value_b,definition='B - A',delta=b.delta)]).to_csv(P/'sign_example.csv',index=False)
print('PASS examples and opposite sign conventions')
