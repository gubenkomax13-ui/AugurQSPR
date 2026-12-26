from pathlib import Path
import pandas as pd,numpy as np,hashlib
root=Path(__file__).resolve().parent
before=pd.read_csv(root.parent/'audit_e9919ea/combined_result.csv')
f=sorted((root/'runtime/results').glob('descriptors*.csv'))[0];after=pd.read_csv(f)
removed=sorted(set(before)-set(after));added=sorted(set(after)-set(before));shared=[c for c in after if c in before]
pd.testing.assert_frame_equal(before[shared],after[shared],check_exact=True)
assert not added
for prefix in ('SPEC_IR_','SPEC_Mass_'):
 for metadata in ('row_position','source_row','record_id','source_index'):
  assert prefix+metadata not in after
print('before',before.shape,'after',after.shape,'removed',removed,'added',added,'shared_exact',len(shared),'sha256',hashlib.sha256(f.read_bytes()).hexdigest())
print('rows',after[['SMILES','Bp exp']].to_dict('records'))
