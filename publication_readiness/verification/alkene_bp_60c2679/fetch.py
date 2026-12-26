from pathlib import Path
import requests,bs4,time,re,json,hashlib
import pandas as pd
from rdkit import Chem
out=Path(__file__).parent
db=out/'cache'
db.mkdir(exist_ok=True)
pool={r.cas:r.smiles for r in pd.read_csv(out/'eligible_local.csv').itertuples() if r.alkene}
for n,cas in enumerate('74-85-1 115-07-1 106-98-9 109-67-1 592-41-6 592-76-7 111-66-0 124-11-8 872-05-9 821-95-4 112-41-4 2437-56-1 1120-36-1 13360-61-7 629-73-2'.split(),2):
    pool[cas]='C='+'C'*(n-1)
for n,group in enumerate(['624-64-6 590-18-1','646-04-8 627-20-3','4050-45-7 7688-21-3','14686-13-6 6443-92-1','13389-42-9 7642-04-8'],4):
    for cas,slash in zip(group.split(),['/',chr(92)]):
        pool[cas]='C/C=C'+slash+'C'*(n-3)
pool.update({'115-11-7':'C=C(C)C','563-46-2':'C=C(C)CC','513-35-9':'CC=C(C)C','563-45-1':'C=CC(C)C','13269-52-8':'CC/C=C/CC','7642-09-3':'CC/C=C'+chr(92)+'CC'})
# Resolve missing stereochemistry using the CAS-specific names and require full NIST key match.
pool.update({'14686-14-7':'CC/C=C/CCC','14850-22-7':'CC/C=C'+chr(92)+'CCCC',
             '14850-23-8':'CCC/C=C/CCC','15840-60-5':'CC/C=C'+chr(92)+'C(C)C'})
def skeleton(s):
    mol=Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(mol)
    for b in mol.GetBonds(): b.SetBondType(Chem.BondType.SINGLE)
    for a in mol.GetAtoms():
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)
if __name__=='__main__':
    allowed=set(pd.read_excel('файлы для проб/153.xlsx').SMILES.map(skeleton))
    client=requests.Session()
    for cas,s in sorted(pool.items(),key=lambda x:len(x[1])):
        if skeleton(s) not in allowed:continue
        f=db/(cas+'.json')
        if f.exists(): continue
        url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C'+cas.replace('-','')+'&Type=TBOIL'
        time.sleep(.35)
        try:
            r=client.get(url,timeout=9)
            r.raise_for_status()
            soup=bs4.BeautifulSoup(r.content,'html.parser')
            txt=soup.get_text(' ',strip=True)
            key=Chem.MolToInchiKey(Chem.MolFromSmiles(s))
            if key not in txt or cas not in txt:raise ValueError('identity '+str(soup.title))
            values=[]
            for table in soup.find_all('table'):
                if not table.get_text(' ',strip=True).startswith('T boil (K)'): continue
                for tr in table.find_all('tr'):
                    cells=[c.get_text(' ',strip=True) for c in tr.find_all('td')]
                    if len(cells)<3 or not cells[1] or cells[1]=='N/A' or re.search('estimat|reject|exclud|calculat|not used|not included|predicted',cells[2],re.I):continue
                    if re.fullmatch(r'[0-9.]+',cells[0]):values.append(cells[:3])
            print(cas,len(values),soup.title.text)
            f.write_text(json.dumps(dict(cas=cas,s=s,url=url,key=key,name=soup.title.text,sha=hashlib.sha256(r.content).hexdigest(),values=values)),encoding='utf8')
        except Exception as e:print(cas,str(e))

