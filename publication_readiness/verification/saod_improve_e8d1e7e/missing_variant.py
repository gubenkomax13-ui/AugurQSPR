from pathlib import Path
import hashlib,json,platform,subprocess,time
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analogs import compare,trends
from modules.saod_analog_ui import _uncheckable_neighbor_counts
P=Path(__file__).resolve().parent;R=P.parents[2];source=R/'publication_readiness/benchmark_rc1/inputs/ESOL.csv';t=time.time()
raw=pd.read_csv(source);raw['record_id']=[f'ESOL_{i:05d}' for i in range(len(raw))];raw['name']=raw['Compound ID'];prop='measured log solubility in mols per litre';indices=list(range(0,len(raw),10));raw.loc[indices,prop]=np.nan
d=saod2_prepare_structures(raw,'smiles',prop);pairs,nodes=compare(d);rules=trends(pairs)
old={};exec(compile(subprocess.check_output(['git','show','e8d1e7e:modules/saod_analogs.py'],text=True,encoding='utf8'),'baseline_saod_analogs.py','exec'),old)
old_pairs,old_nodes=old['compare'](d)
cols=['context','smiles_a','smiles_b','core','change'];norm=lambda frame:frame[cols].fillna('').sort_values(cols,kind='stable').reset_index(drop=True)
reference=pd.read_csv(P/'pairs.csv').fillna('');pd.testing.assert_frame_equal(norm(pairs),norm(reference),check_dtype=False)
assert not np.isinf(pd.to_numeric(pairs.delta,errors='coerce')).any()
assert pairs.loc[pairs.value_a.isna() | pairs.value_b.isna(),'delta'].isna().all()
finite=pairs[np.isfinite(pd.to_numeric(pairs.delta,errors='coerce'))].copy()
pd.testing.assert_frame_equal(rules.reset_index(drop=True),trends(finite).reset_index(drop=True))
for name,frame in [('missing_pairs',pairs),('missing_inventory',nodes),('missing_trends',rules)]:frame.to_csv(P/f'{name}.csv',index=False)
summary=dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),python=platform.python_version(),rdkit=rdkit.__version__,masked_rows=len(indices),masked_indices=indices,old_structures=len(old_nodes),new_structures=len(nodes),old_pairs=len(old_pairs),new_pairs=len(pairs),missing_property_structures=int(nodes.value.isna().sum()),pairs_with_missing=int(pairs.delta.isna().sum()),same_structural_pairs_as_full=True,trend_finite_only=True,seconds=round(time.time()-t,2))
(P/'missing_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print('PASS',json.dumps(summary),flush=True)
