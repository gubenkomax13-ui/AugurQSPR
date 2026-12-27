from pathlib import Path
from collections import defaultdict
import hashlib,json,math
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.error')
P=Path(__file__).resolve().parent; V=P.parent; R=P.parents[2]
prior=defaultdict(set);prior_files=[];empty_files=[]
sources=list((R/'publication_readiness/benchmark_rc1/inputs').glob('*.csv'))
for folder in V.glob('saod*'):
 if folder.is_dir() and folder!=P:sources.extend(folder.rglob('*.csv'))
for path in sorted(set(sources)):
 try:
  columns=pd.read_csv(path,nrows=0).columns; cols=[c for c in columns if c.lower()=='smiles']
  if not cols:continue
  values=pd.read_csv(path,usecols=cols)[cols[0]].dropna();prior_files.append(dict(path=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  for s in values:
   mol=Chem.MolFromSmiles(str(s))
   if mol:prior[Chem.MolToSmiles(mol,isomericSmiles=True)].add(str(path.relative_to(R)))
 except pd.errors.EmptyDataError:
  empty_files.append(dict(path=str(path.relative_to(R)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 except Exception as e:raise RuntimeError(f'prior corpus unreadable: {path}: {e}')
records=[];manifests=[]
for source in ['ester','aryl']:
 data=json.loads((P/f'{source}.json').read_text());compounds={x['RegNum']['nOrgNum']:x for x in data['Compound']};candidates=[];excluded=[]
 for block in data['PureOrMixtureData']:
  try:
   if len(block['Component'])!=1 or len(block['Property'])!=1:continue
   c=compounds[block['Component'][0]['RegNum']['nOrgNum']];mol=Chem.MolFromInchi(c['sStandardInChI']);smiles=Chem.MolToSmiles(mol,isomericSmiles=True);n=sum(a.GetAtomicNum()==6 for a in mol.GetAtoms())
   template='C'*(n-2)+'C(=O)OC' if source=='ester' and n>=3 else 'c1ccccc1'+'C'*(n-6) if source=='aryl' and n>=7 else ''
   if not template or smiles!=Chem.MolToSmiles(Chem.MolFromSmiles(template)):continue
   if smiles in prior:
    excluded.append(dict(compound=c['sCommonName'][0],smiles=smiles,reason='previously seen',matches=sorted(prior[smiles])));continue
   prop=block['Property'][0];group=prop['Property-MethodID']['PropertyGroup'];propdef=next(v for v in group.values() if isinstance(v,dict) and 'ePropName' in v)
   expected='Molar heat capacity at constant pressure, J/K/mol' if source=='ester' else 'Molar heat capacity at saturation pressure, J/K/mol'
   if propdef['ePropName']!=expected or prop.get('PropPhaseID',{}).get('ePropPhase')!='Liquid':continue
   temps=[v['nVarNumber'] for v in block.get('Variable',[]) if v['VariableID']['VariableType'].get('eTemperature')=='Temperature, K']
   if len(temps)!=1:continue
   constraints=block.get('Constraint',[]);press=[v['nConstraintValue'] for v in constraints if v['ConstraintID']['ConstraintType'].get('ePressure')=='Pressure, kPa']
   if source=='ester' and len(press)!=1:continue
   if source=='aryl' and press:continue
   for point in block['NumValues']:
    ts=[v['nVarValue'] for v in point.get('VariableValue',[]) if v['nVarNumber']==temps[0]];ps=[v for v in point.get('PropertyValue',[]) if v['nPropNumber']==prop['nPropNumber']]
    if len(ts)==len(ps)==1:
     candidates.append(dict(group=source,carbon=n,smiles=smiles,temperature=float(ts[0]),value=float(ps[0]['nPropValue']),uncertainty=ps[0].get('CombinedUncertainty',{}).get('nCombExpandUncertValue'),pressure_kpa=press[0] if press else None,property_name=expected,method=propdef.get('sMethodName'),compound=c['sCommonName'][0],block=block.get('nPureOrMixtureDataNumber')))
  except Exception as e:excluded.append(dict(block=block.get('nPureOrMixtureDataNumber'),reason=repr(e)))
 options=[]
 for centre in range(300,351):
  by=defaultdict(list)
  for v in candidates:
   if abs(v['temperature']-centre)<=.5:by[v['smiles']].append(v)
  unique=[v[0] for v in by.values() if len(v)==1]
  contexts={(x['pressure_kpa'],x['method']) for x in unique}
  if len(contexts)>1:continue
  options.append((len(unique),centre,unique))
 options.sort(key=lambda x:(-x[0],abs(x[1]-325),x[1]));chosen=options[0] if options else (0,None,[])
 selected=chosen[2] if chosen[0]>=5 else []
 records.extend(selected);manifests.append(dict(source=source,best_count=chosen[0],centre=chosen[1],selected=selected,excluded=excluded,candidate_points=len(candidates)))
 print(source,'best',chosen[0],'bin',chosen[1],'excluded',len(excluded),flush=True)
pd.DataFrame(records,columns=['group','carbon','smiles','temperature','value','uncertainty','pressure_kpa','property_name','method','compound','block']).to_csv(P/'inputs.csv',index=False)
(P/'selection.json').write_text(json.dumps(dict(prior_files=prior_files,empty_files=empty_files,panels=manifests),indent=2),encoding='utf8')
