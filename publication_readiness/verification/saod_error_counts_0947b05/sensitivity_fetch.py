from pathlib import Path
import datetime,hashlib,io,json,re
import pandas as pd, requests
from rdkit import Chem
P=Path(__file__).resolve().parent
url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C109693&Type=TBOIL&Units=SI'
r=requests.get(url,timeout=15);r.raise_for_status()
inchis=re.findall(r'InChI=1S/[^<\s\x22]+',r.text);expected=Chem.MolToInchi(Chem.MolFromSmiles('CCCCCl'));assert expected in inchis
table=next(t for t in pd.read_html(io.StringIO(r.text)) if str(t.columns[0]).startswith('Tboil'))
valid=[]
for val,ref,comment in table.itertuples(index=False,name=None):
 v=pd.to_numeric(val,errors='coerce'); ref=str(ref); comment=str(comment)
 if pd.notna(v) and 'TRC' in comment and 'excluded' not in comment.lower() and 'anonymous' not in ref.lower():valid.append((float(v),ref,comment))
assert len(valid)>=2 and valid[0][0]==381.4
value,ref,comment=valid[1]
d=pd.read_csv(P/'followup_inputs.csv',dtype={'cas':str});mask=d.cas.eq('109693');assert mask.sum()==1
d.loc[mask,['value','reference','comment']]=[value,ref,comment];d['group']='chloro_sensitivity';d.to_csv(P/'sensitivity_inputs.csv',index=False)
(P/'sensitivity_acquisition.json').write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(r.content).hexdigest(),retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),expected_inchi=expected,first=valid[0],second=valid[1]),indent=2),encoding='utf8')
print('selected',value,ref,comment)
