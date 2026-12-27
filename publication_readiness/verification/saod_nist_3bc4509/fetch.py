import requests,pandas as pd,io,hashlib,json,time,datetime
from pathlib import Path
from rdkit import Chem
P=Path(__file__).resolve().parent
series={'alcohol_bp':('bp',[(4,'71363'),(5,'71410'),(6,'111273'),(7,'111706'),(8,'111874'),(9,'143088')]),'amine_bp':('bp',[(4,'109739'),(5,'110589'),(6,'111262'),(7,'111680'),(8,'111868'),(9,'112202')]),'acid_cp':('cp',[(3,'79094'),(4,'107926'),(5,'109524'),(6,'142621'),(7,'111142'),(8,'124072'),(9,'112053')])}
rows=[];logs=[]
for group,(kind,items) in series.items():
 for n,cas in items:
  suffix='O' if group=='alcohol_bp' else 'N' if group=='amine_bp' else 'C(=O)O';smi='C'*n+suffix if kind=='bp' else 'C'*(n-1)+suffix
  url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C'+cas+('&Type=TBOIL&Units=SI' if kind=='bp' else '&Mask=2&Units=SI');entry={'group':group,'carbon':n,'cas':cas,'url':url,'expected_smiles':smi}
  try:
   r=requests.get(url,timeout=15);r.raise_for_status(); html=r.text;entry['sha256']=hashlib.sha256(r.content).hexdigest();entry['retrieved_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();
   import re
   match=re.search(r'InChI=1S/[^<\s\x22]+',html)
   observed=match.group(0) if match else ''; expected=Chem.MolToInchi(Chem.MolFromSmiles(smi));entry['inchi']=observed;entry['expected_inchi']=expected
   if observed!=expected: raise ValueError('InChI mismatch or missing')
   tables=pd.read_html(io.StringIO(html),flavor='lxml'); matches=[]
   for t in tables:
    cols=[str(x) for x in t.columns]
    if kind=='bp' and cols[0].startswith('Tboil'):
     for z in t.itertuples(index=False,name=None):
      v=pd.to_numeric(z[0],errors='coerce')
      if pd.notna(v):matches.append((v,str(z[1]),str(z[2]) if len(z)>2 else ''))
    if kind=='cp' and cols[0].startswith('Cp,liquid'):
     for z in t.itertuples(index=False,name=None):
      v=pd.to_numeric(z[0],errors='coerce');temp=pd.to_numeric(z[1],errors='coerce')
      if pd.notna(v) and temp==298.15:matches.append((v,str(z[2]),str(z[3]) if len(z)>3 else ''))
   if not matches:raise ValueError('no exact value')
   v,ref,comment=matches[0];entry.update(status='ok',value=float(v),reference=ref,comment=comment);rows.append({'group':group,'carbon':n,'smiles':smi,'value':v,'cas':cas,'reference':ref,'url':url})
  except Exception as e:entry.update(status='excluded',error=repr(e))
  logs.append(entry);print(group,n,entry['status'],entry.get('value',entry.get('error')),flush=True)
pd.DataFrame(rows).to_csv(P/'nist_inputs.csv',index=False);(P/'acquisition.json').write_text(json.dumps(logs,indent=2,ensure_ascii=False),encoding='utf8')
