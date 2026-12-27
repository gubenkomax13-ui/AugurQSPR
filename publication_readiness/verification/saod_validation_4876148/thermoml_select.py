from pathlib import Path
import json,hashlib
import pandas as pd
from rdkit import Chem
P=Path(__file__).resolve().parent; rows=[]; excluded=[]
for name in ('heat','density'):
 data=json.loads((P/f'{name}.json').read_text(encoding='utf8'))
 compounds={c['RegNum']['nOrgNum']:c for c in data['Compound']}
 for block in data['PureOrMixtureData']:
  try:
   assert len(block['Component'])==1 and len(block['Property'])==1
   c=compounds[block['Component'][0]['RegNum']['nOrgNum']];mol=Chem.MolFromInchi(c['sStandardInChI']);smiles=Chem.MolToSmiles(mol,isomericSmiles=True);n=sum(a.GetAtomicNum()==6 for a in mol.GetAtoms())
   matches=[element for element in ['Cl','Br'] if Chem.MolToSmiles(Chem.MolFromSmiles('C'*n+element))==smiles];assert len(matches)==1
   element=matches[0]; assert name!='density' or element=='Br'
   prop=block['Property'][0];assert prop['PropPhaseID']['ePropPhase']=='Liquid'
   group=prop['Property-MethodID']['PropertyGroup']; propname=next(v['ePropName'] for v in group.values() if isinstance(v,dict) and 'ePropName' in v)
   assert propname==('Molar heat capacity at constant pressure, J/K/mol' if name=='heat' else 'Mass density, kg/m3')
   cons=block['Constraint'];pressure=[x['nConstraintValue'] for x in cons if x['ConstraintID']['ConstraintType'].get('ePressure')=='Pressure, kPa'];assert len(pressure)==1
   tempvar=[x['nVarNumber'] for x in block['Variable'] if x['VariableID']['VariableType'].get('eTemperature')=='Temperature, K'];assert len(tempvar)==1
   options=[]
   for point in block['NumValues']:
    t=[v['nVarValue'] for v in point['VariableValue'] if v['nVarNumber']==tempvar[0]];pv=[v for v in point['PropertyValue'] if v['nPropNumber']==prop['nPropNumber']]
    if len(t)==len(pv)==1 and abs(t[0]-298.15)<=.11:options.append((abs(t[0]-298.15),t[0],pv[0]))
   options.sort(key=lambda x:x[0])
   if not options:raise ValueError('no measurement within 0.11 K of 298.15 K')
   if len(options)>1 and options[0][0]>=options[1][0]-1e-8:raise ValueError('ambiguous closest temperature')
   _,t,pv=options[0];rows.append(dict(group=f'{name}_{element}',carbon=n,smiles=smiles,value=pv['nPropValue'],temperature=t,pressure_kpa=pressure[0],uncertainty=pv.get('CombinedUncertainty',{}).get('nCombExpandUncertValue'),source=name,compound=c['sCommonName'][0]))
  except Exception as exc:excluded.append(dict(source=name,block=block.get('nPureOrMixtureDataNumber'),reason=str(exc) or type(exc).__name__))
out=pd.DataFrame(rows,columns=['group','carbon','smiles','value','temperature','pressure_kpa','uncertainty','source','compound'])
for group,g in out.groupby('group'):
 assert g.carbon.is_unique and g.pressure_kpa.nunique()==1,(group,'duplicate or inconsistent pressure')
out.to_csv(P/'thermoml_inputs.csv',index=False)
(P/'thermoml_selection.json').write_text(json.dumps(dict(excluded=excluded,selected=rows),indent=2),encoding='utf8')
print('selected groups',out.groupby('group').size().to_dict());print('excluded',len(excluded))
