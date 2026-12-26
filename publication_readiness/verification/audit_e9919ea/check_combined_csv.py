from pathlib import Path
import hashlib,pandas as pd,shutil
r=Path(__file__).resolve().parent
fs=sorted((r/'runtime/results').glob('descriptors*.csv'),key=lambda x:x.stat().st_mtime)
assert len(fs)==2,fs
for name,f in zip(('combined','mass'),fs):
 d=pd.read_csv(f); cols=[c for c in d.columns if any(key in c for key in ('row_index','row_position','source_index','source_row','record_id'))]
 print(name,'shape',d.shape,'rows',d[['SMILES','Bp exp']].to_dict('records'),'metadata',[(c,d[c].tolist()) for c in cols],'sha256',hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 shutil.copy2(f,r/(name+'_result.csv'))
