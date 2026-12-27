from pathlib import Path
import json
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent
data=json.loads((P/'thermoml.json').read_text());compounds={c['RegNum']['nOrgNum']:c for c in data['Compound']};rows=[];excluded=[]
for block in data['PureOrMixtureData']:
 try:
  if len(block['Component'])!=1 or len(block['Property'])!=1:raise ValueError('not unique pure property')
  c=compounds[block['Component'][0]['RegNum']['nOrgNum']];mol=Chem.MolFromInchi(c['sStandardInChI']);smiles=Chem.MolToSmiles(mol);n=sum(a.GetAtomicNum()==6 for a in mol.GetAtoms())
  if n<3 or smiles!=Chem.MolToSmiles(Chem.MolFromSmiles('C'*(n-2)+'C(=O)OC')):raise ValueError('not linear methyl ester')
  prop=block['Property'][0];group=prop['Property-MethodID']['PropertyGroup'];kind=next(v['ePropName'] for v in group.values() if isinstance(v,dict) and 'ePropName' in v)
  if kind!='Molar heat capacity at constant pressure, J/K/mol':raise ValueError('other property')
  if prop['PropPhaseID']['ePropPhase']!='Liquid':raise ValueError('other phase')
  pressures=[v['nConstraintValue'] for v in block['Constraint'] if v['ConstraintID']['ConstraintType'].get('ePressure')=='Pressure, kPa']
  temp=[v['nVarNumber'] for v in block['Variable'] if v['VariableID']['VariableType'].get('eTemperature')=='Temperature, K']
  if len(pressures)!=1 or len(temp)!=1:raise ValueError('pressure or temperature unspecified')
  values=[]
  for point in block['NumValues']:
   tt=[v['nVarValue'] for v in point['VariableValue'] if v['nVarNumber']==temp[0]];pp=[v for v in point['PropertyValue'] if v['nPropNumber']==prop['nPropNumber']]
   if len(tt)==len(pp)==1 and abs(tt[0]-323.15)<=.11:values.append((tt[0],pp[0]))
  if len(values)!=1:raise ValueError('missing or duplicate temperature')
  t,p=values[0];rows.append(dict(group='ester_cp',carbon=n,smiles=smiles,value=p['nPropValue'],temperature=t,pressure_kpa=pressures[0],uncertainty=p.get('CombinedUncertainty',{}).get('nCombExpandUncertValue'),compound=c['sCommonName'][0],inchi=c['sStandardInChI']))
 except Exception as e:excluded.append(dict(block=block.get('nPureOrMixtureDataNumber'),reason=str(e)))
out=pd.DataFrame(rows);assert out.carbon.is_unique and out.pressure_kpa.nunique()==1
out.sort_values('carbon').to_csv(P/'inputs.csv',index=False)
(P/'selection.json').write_text(json.dumps(dict(selected=rows,excluded=excluded),indent=2),encoding='utf8');print('selected',len(rows),'excluded',len(excluded))
