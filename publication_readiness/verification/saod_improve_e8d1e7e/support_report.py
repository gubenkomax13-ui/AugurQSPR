from pathlib import Path
import json
import pandas as pd
from modules.saod_analog_ui import _uncheckable_neighbor_rows
P=Path(__file__).resolve().parent
data=pd.read_csv(P/'full_processed.csv');nodes=pd.read_csv(P/'analog_inventory.csv');susp=pd.read_csv(P/'full_suspicion.csv')
rows=_uncheckable_neighbor_rows(data,nodes,susp);assert rows is not None
with_neighbors=rows[rows.neighbors.gt(0)].copy()
rows.to_csv(P/'uncheckable_all.csv',index=False);with_neighbors.to_csv(P/'uncheckable_candidates.csv',index=False)
result=dict(uncheckable_records=len(rows),with_structural_neighbors=len(with_neighbors),without_structural_neighbors=len(rows)-len(with_neighbors),caveat='structural candidates are not validated property checks')
inclusion=pd.read_csv(P/'full_analysis_inclusion_table.csv')[['record_id','reason_code']]
by_reason=rows.merge(inclusion,on='record_id',how='left',validate='one_to_one')
by_reason.groupby('reason_code',dropna=False).agg(records=('record_id','size'),with_neighbors=('neighbors',lambda x:int(x.gt(0).sum()))).reset_index().to_csv(P/'support_by_reason.csv',index=False)
misleading=by_reason[by_reason.reason_code.eq('no_structural_analogs')]
result['numerical_support_reason_records']=len(misleading)
result['numerical_support_reason_with_exploratory_neighbors']=int(misleading.neighbors.gt(0).sum())
(P/'support_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,ensure_ascii=False))
