import requests,pandas as pd,io,hashlib,json,datetime,time,re
from pathlib import Path
from rdkit import Chem
P=Path(__file__).resolve().parent
items=[(3,'71238'),(4,'71363'),(5,'71410'),(6,'111273'),(7,'111706'),(8,'111875'),(9,'143088')]
rows=[];logs=[]
for n,cas in items:
 smi='C'*n+'O';url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C'+cas+'&Type=TFREEZE&Units=SI';entry={'carbon':n,'cas':cas,'url':url,'smiles':smi}
 try:
  r=requests.get(url,timeout=12);r.raise_for_status();entry['status_code']=r.status_code;entry['sha256']=hashlib.sha256(r.content).hexdigest();entry['retrieved_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
  hit=re.search(r'InChI=1S/[^<\s\x22]+',r.text);entry['inchi']=hit.group(0) if hit else '';entry['expected_inchi']=Chem.MolToInchi(Chem.MolFromSmiles(smi))
  if entry['inchi']!=entry['expected_inchi']:raise ValueError('identity missing or mismatch')
  tables=pd.read_html(io.StringIO(r.text),flavor='lxml');found=[]
  for t in tables:
   if not str(t.columns[0]).startswith('Tfus'):continue
   for z in t.itertuples(index=False,name=None):
    value=pd.to_numeric(z[0],errors='coerce');ref=str(z[1]);comment=str(z[2]) if len(z)>2 else ''
    if pd.notna(value) and 'TRC' in comment and 'excluded' not in comment.lower() and 'anonymous' not in ref.lower():found.append((value,ref,comment))
  if not found:raise ValueError('no qualifying value')
  value,ref,comment=found[0];entry.update(status='ok',value=float(value),reference=ref,comment=comment);rows.append({'carbon':n,'smiles':smi,'value':value,'cas':cas,'reference':ref,'comment':comment,'url':url})
 except Exception as e:entry.update(status='excluded',error=repr(e))
 logs.append(entry);print(n,entry['status'],entry.get('value',entry.get('error')),flush=True);time.sleep(.5)
pd.DataFrame(rows,columns=['carbon','smiles','value','cas','reference','comment','url']).to_csv(P/'melting_inputs.csv',index=False);(P/'melting_acquisition.json').write_text(json.dumps(logs,indent=2,ensure_ascii=False),encoding='utf8');print('PASS',len(rows))
