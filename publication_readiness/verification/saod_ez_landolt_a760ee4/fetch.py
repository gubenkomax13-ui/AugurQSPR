from pathlib import Path
import hashlib,requests,bs4,re,json
from rdkit import Chem
out=Path('publication_readiness/verification/saod_ez_landolt_a760ee4'); rows=[('61847-78-7','E',3,380.75),('37549-89-6','Z',3,382.15),('66225-17-0','E',2,387.15),('66225-16-9','Z',2,387.15),('821-98-7','Z',4,465.68),('693-62-9','E',4,466.02),('764-96-5','Z',5,465.17),('764-97-6','E',5,465.09)]
for cas,ez,pos,temp in rows:
 url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C'+cas.replace('-','')+'&Mask=4'
 try:
  r=requests.get(url,timeout=10);s=bs4.BeautifulSoup(r.content,'html.parser');txt=s.get_text(' ',strip=True);match=re.search(r'InChI=1S/[^ ]+',txt);inchi=match.group(0) if match else '';mol=Chem.MolFromInchi(inchi) if inchi else None
  print(cas,s.title.text if s.title else 'none',inchi, Chem.MolToSmiles(mol) if mol else '',flush=True)
  if cas in txt and mol:(out/(cas+'.json')).write_text(json.dumps(dict(cas=cas,expected_ez=ez,position=pos,kelvin=temp,url=url,inchi=inchi,smiles=Chem.MolToSmiles(mol),sha256=hashlib.sha256(r.content).hexdigest())),encoding='utf8')
 except Exception as e:print(cas,type(e).__name__,str(e),flush=True)
