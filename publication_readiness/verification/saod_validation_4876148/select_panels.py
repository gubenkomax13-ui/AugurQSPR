from pathlib import Path
import datetime, gzip, hashlib, json, platform
import numpy as np, pandas as pd, rdkit
from rdkit import Chem
from modules.saod2_core import saod2_general_series_passport
P=Path(__file__).resolve().parent; raw=P/'BigSolDB.csv'
archive=P/'BigSolDB.csv.gz'
original=raw.read_bytes() if raw.exists() else gzip.decompress(archive.read_bytes()); digest=hashlib.sha256(original).hexdigest()
with (P/'BigSolDB.csv.gz').open('wb') as f:
 with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:z.write(original)
import io
data=pd.read_csv(io.BytesIO(original));data['source_row']=np.arange(len(data));data['T,K']=pd.to_numeric(data['T,K'],errors='coerce')
data=data[data.Solvent.astype(str).str.strip().str.lower().eq('water') & data['T,K'].between(297.90,298.40)].copy()
data['value']=pd.to_numeric(data.Solubility,errors='coerce');data=data[np.isfinite(data.value)].copy()
def canon(s):
 m=Chem.MolFromSmiles(str(s));return Chem.MolToSmiles(m,isomericSmiles=True) if m else None
data['canonical']=data.SMILES.map(canon);data=data[data.canonical.notna()].copy()
data=data[~data.canonical.duplicated(keep=False)].copy()
rows=[]
for r in data.itertuples(index=False):
 passport=saod2_general_series_passport(Chem.MolFromSmiles(r.canonical))
 if passport['series_supported'] and np.isfinite(passport['series_coordinate']):
  rows.append(dict(source_row=r.source_row,smiles=r.canonical,value=r.value,source=r.Source,pattern=passport['series_pattern'],family=passport['series_family'],coordinate=passport['series_coordinate']))
eligible=pd.DataFrame(rows);groups=[]
if not eligible.empty:
 for pattern,g in eligible.groupby('pattern'):
  if len(g)<5 or g.coordinate.duplicated().any():continue
  families=g.family.unique()
  if len(families)!=1:continue
  groups.append((len(g),str(pattern),str(families[0])))
groups.sort(key=lambda x:(-x[0],x[1]));chosen=[];families=set()
for size,pattern,family in groups:
 if family in families:continue
 families.add(family);chosen.append((size,pattern,family))
 if len(chosen)==3:break
selected=[];manifest=[]
for size,pattern,family in chosen:
 g=eligible[eligible.pattern.eq(pattern)].sort_values(['coordinate','smiles']);idx=np.unique(np.rint(np.linspace(0,len(g)-1,min(len(g),10))).astype(int));g=g.iloc[idx].copy();g['group']='bigsol_'+family;g['carbon']=g.coordinate;selected.append(g)
 manifest.append(dict(pattern=pattern,family=family,size=size,selected_rows=g.source_row.tolist(),sources=g.source.tolist(),coordinates=g.coordinate.tolist()))
out=pd.concat(selected,ignore_index=True) if selected else pd.DataFrame(columns=['source_row','smiles','value','source','pattern','family','coordinate','group','carbon'])
out.to_csv(P/'inputs.csv',index=False)
meta=dict(url='https://zenodo.org/records/6809669/files/BigSolDB.csv?download=1',sha256=digest,raw_bytes=len(original),file_creation_utc=datetime.datetime.fromtimestamp(raw.stat().st_ctime,datetime.timezone.utc).isoformat() if raw.exists() else None,timestamp_note='filesystem creation time if raw file exists; download response timestamp not captured',python=platform.python_version(),rdkit=rdkit.__version__,water_unique_structures=len(data),candidate_groups=groups,selected=manifest)
(P/'selection_manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8');print(json.dumps(meta,indent=2),flush=True)
