import pandas as pd,hashlib
from pathlib import Path
r=Path(__file__).parent/'runtime/results'
paths=[next(r.glob('*2026-12-26_11-06-10*.csv')),next(r.glob('*2026-12-26_11-08-04*.csv')),next(r.glob('*2026-12-26_11-09-03*.csv'))]
expect=[[('CC',-88.6),('CC(C)C',-11.7),('CCCC',-0.5)],[('CC',-88.6),('CC(C)C',-11.7),('CCCC',-0.5)],[('CC',-88.6),('CCC',-42.1),('CC(C)C',-11.7),('CCCC',-0.5)]]
for f,expected in zip(paths,expect):
 df=pd.read_csv(f);actual=list(zip(df.SMILES,df['Bp exp']));assert actual==expected
 names=list(df.columns);ir=[x for x in names if x.startswith('SPEC_IR_GRID_')];mass=[x for x in names if x.startswith('SPEC_Mass_GRID_')];mordred=[x for x in names if 'Mordred::' in x]
 print(f.name,df.shape,'rows',actual,'IR_GRID',len(ir),'MASS_GRID',len(mass),'Mordred',len(mordred),'sha256',hashlib.sha256(f.read_bytes()).hexdigest())
