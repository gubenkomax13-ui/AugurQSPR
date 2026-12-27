import requests, pandas as pd, io, hashlib, json, datetime, time, re
from pathlib import Path
from rdkit import Chem

P = Path(__file__).resolve().parent
groups = [
 ('amine_boiling','TBOIL','Tboil','N',[(1,'74895'),(2,'75047'),(3,'107108'),(4,'109739'),(5,'110587'),(6,'111262'),(7,'111682')]),
 ('chloro_melting','TFREEZE','Tfus','Cl',[(3,'540545'),(4,'109693'),(5,'543599'),(6,'544105'),(7,'629061'),(8,'111853')]),
]
rows=[]; logs=[]
for group,typ,column,tail,items in groups:
 for n,cas in items:
  smiles='C'*n+tail; url=f'https://webbook.nist.gov/cgi/cbook.cgi?ID=C{cas}&Type={typ}&Units=SI'
  entry=dict(group=group,carbon=n,cas=cas,smiles=smiles,url=url)
  try:
   response=requests.get(url,timeout=15); response.raise_for_status()
   entry.update(http_status=response.status_code, sha256=hashlib.sha256(response.content).hexdigest(), retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
   match=re.search(r'InChI=1S/[^<\s\x22]+',response.text)
   entry['inchi']=match.group(0) if match else ''; entry['expected_inchi']=Chem.MolToInchi(Chem.MolFromSmiles(smiles))
   if entry['inchi']!=entry['expected_inchi']: raise ValueError('identity missing or mismatched')
   candidates=[]
   for table in pd.read_html(io.StringIO(response.text),flavor='lxml'):
    if not str(table.columns[0]).startswith(column): continue
    for vals in table.itertuples(index=False,name=None):
     value=pd.to_numeric(vals[0],errors='coerce'); ref=str(vals[1]); comment=str(vals[2]) if len(vals)>2 else ''
     if pd.notna(value) and 'TRC' in comment and 'excluded' not in comment.lower() and 'anonymous' not in ref.lower(): candidates.append((float(value),ref,comment))
   if not candidates: raise ValueError('no matching numeric named TRC value')
   value,ref,comment=candidates[0]; entry.update(status='ok',value=value,reference=ref,comment=comment); rows.append(dict(group=group,carbon=n,smiles=smiles,value=value,cas=cas,reference=ref,comment=comment,url=url))
  except Exception as exc: entry.update(status='excluded',error=repr(exc))
  logs.append(entry); print(group,n,entry['status'],entry.get('value',entry.get('error')),flush=True); time.sleep(.3)
pd.DataFrame(rows,columns=['group','carbon','smiles','value','cas','reference','comment','url']).to_csv(P/'inputs.csv',index=False)
(P/'acquisition.json').write_text(json.dumps(logs,indent=2,ensure_ascii=False),encoding='utf8')
