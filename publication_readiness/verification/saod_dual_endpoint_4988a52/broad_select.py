from pathlib import Path
import pandas as pd,hashlib,json,platform,rdkit
from modules.saod2_core import saod2_prepare_structures
P=Path(__file__).resolve().parent;root=P.parents[2];I=root/'publication_readiness/benchmark_rc1/inputs'; choices=[]
for dataset,col in [('ESOL','measured log solubility in mols per litre'),('FreeSolv','expt')]:
 f=I/(dataset+'.csv');data=pd.read_csv(f);data['record_id']=[f'{dataset}_{i:05}' for i in range(len(data))];data['compound_id']=data.record_id
 p=saod2_prepare_structures(data,'smiles',col);p=p[p.valid_structure & p.series_supported & p.property_value.notna() & ~p.duplicate_conflict].copy();p=p.drop_duplicates('canonical_smiles',keep=False)
 print(dataset,'input',hashlib.sha256(f.read_bytes()).hexdigest(),'records',len(p),flush=True)
 found=[]
 for (ctx,family,pattern),b in p.groupby(['experimental_context_id','series_family','series_pattern'],sort=True):
  b=b.sort_values('series_coordinate')
  if family in ['nitrile','methyl_ester'] or not 6<=len(b)<=14 or b.series_coordinate.nunique()!=len(b):continue
  found.append((str(family),str(pattern),str(ctx),b))
 seen=set()
 for fam,pattern,ctx,b in found:
  if fam in seen:continue
  seen.add(fam);choices.append({'dataset':dataset,'property':col,'family':fam,'pattern':pattern,'context':ctx,'positions':[int(s.rsplit('_',1)[1]) for s in b.record_id],'ids':b.record_id.tolist(),'coordinates':b.series_coordinate.astype(float).tolist(),'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
  print('PANEL',dataset,fam,pattern,'n',len(b),flush=True)
  if len(seen)>=2:break
print('selected',len(choices),'python',platform.python_version(),'rdkit',rdkit.__version__,flush=True)
(P/'broad_manifest.json').write_text(json.dumps(choices,indent=2,ensure_ascii=False),encoding='utf8')
