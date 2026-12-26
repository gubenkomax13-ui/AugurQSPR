import pandas as pd,shutil,hashlib
from pathlib import Path
root=Path.cwd();d=root/'publication_readiness/verification/browser_real_1a59791';rt=d/'runtime';rt.mkdir(exist_ok=True)
for name in ['qspr_app.py','descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json','padel_unique_descriptors.txt']:
 if (root/name).exists():shutil.copy2(root/name,rt/name)
for folder in ['modules','locales','assets','help']:
 shutil.copytree(root/folder,rt/folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['spectral_descriptor_bank_IR.csv','spectral_descriptor_bank_Mass.csv']:
 if (root/name).exists():shutil.copy2(root/name,rt/name)
(rt/'spectra_bank').mkdir(exist_ok=True);shutil.copy2(root/'spectra_bank/spectra_index.csv',rt/'spectra_bank/spectra_index.csv')
for typ in ['IR','Mass']:
 (rt/'spectral_descriptor_shards'/typ).mkdir(parents=True,exist_ok=True)
 for prefix in ['OT','AT','NN','IJ']:
  src=root/'spectral_descriptor_shards'/typ/(prefix+'.csv')
  if src.exists():shutil.copy2(src,rt/'spectral_descriptor_shards'/typ/src.name)
 for sub in ['processed','raw_jdx']:
  src=root/'spectra_bank'/typ/sub;out=rt/'spectra_bank'/typ/sub;out.mkdir(parents=True,exist_ok=True)
  if src.exists():
   for prefix in ['OTMSDBZUPAUEDD','ATUOYWHBWRKTHZ','NNPPMTNAJDCUHE','IJDNQMDRQITEOD']:
    for f in src.glob('*'+prefix+'*'):
     if f.is_file():shutil.copy2(f,out/f.name)
df=pd.read_excel(root/'файлы для проб/153.xlsx');df=df[df.SMILES.isin(['CC','CCC','CC(C)C','CCCC'])].copy();df[['Name','SMILES','Bp exp']].to_csv(d/'alkanes.csv',index=False,sep=';',encoding='utf-8-sig')
for p in [root/'файлы для проб/153.xlsx',d/'alkanes.csv',root/'spectra_bank/spectra_index.csv',root/'qspr_app.py']:
 print(p,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
print(df[['Name','SMILES','Bp exp']].to_string(index=False),flush=True)
