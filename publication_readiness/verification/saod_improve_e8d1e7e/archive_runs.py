from pathlib import Path
import hashlib,zipfile
import pandas as pd
P=Path(__file__).resolve().parent
for name in ('pre_h','first','first_missing','pre_reason','final_first'):
 folder=P/name;files=sorted(f for f in folder.rglob('*') if f.is_file());dest=P/(name+'_outputs.zip')
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for f in files:z.write(f,f.relative_to(folder).as_posix())
 print(name,'archived',len(files))
for name,table in [('first','repeat_hashes.csv'),('first_missing','missing_repeat_hashes.csv'),('final_first','final_repeat_hashes.csv')]:
 check=pd.read_csv(P/table)
 with zipfile.ZipFile(P/(name+'_outputs.zip')) as z:
  for row in check.itertuples():
   assert hashlib.sha256(z.read(row.file)).hexdigest().upper()==row.sha_first.upper(),row.file
   assert str(row.match).lower()=='true',row.file
 print(name,'sha256 PASS',len(check))
