from pathlib import Path
import json,pandas as pd
from modules.saod2_core import run_saod2_analysis
P=Path('publication_readiness/verification/saod_multi_masking_16ef4a3');old=P.parent/'saod_multi_loo_88552fd';m=json.loads((old/'manifest.json').read_text(encoding='utf8'))['panels']['amine'];src=Path('publication_readiness/benchmark_rc1/inputs')/(m['source']+'.csv');d=pd.read_csv(src).iloc[m['positions']].copy();d['record_id']=[f"{m['source']}_{i:05}" for i in m['positions']];d['compound_id']=d.record_id;d=d.set_index('record_id',drop=False);i,j=m['targets'];d.loc[[i,j],'expt']+=2*m['iqr'];r=run_saod2_analysis(d.reset_index(drop=True),'smiles','expt');z=r['own_series_details'];z=z[z.series_id.eq(m['series'])];print(z[['record_ids','series_coordinate','own_series_residual','own_series_score','own_series_status','rule_vs_point_diagnosis','loo_own_series_residual']].round(4).to_string(index=False));print('summary',r['own_series_summary'][['own_series_residual_sigma','own_series_delta_sigma','broken_own_points','internally_consistent']].to_string(index=False));print('edges',r['own_series_edges'][['coordinate_from','coordinate_to','delta_score','edge_status']].round(3).to_string(index=False));print('hierarchical',len(r['hierarchical_suspicion']),'final',r['suspicion'].final_status_code.value_counts().to_dict())

assert len(r["hierarchical_suspicion"]) == 0
assert r["suspicion"].final_status_code.eq("NO_ALERT").all()
assert z.own_series_status.eq("согласовано").all()
assert (z.loc[z.record_ids.isin([i,j]),"rule_vs_point_diagnosis"] == "point_deviates_from_stable_series").all()
assert (z.loc[z.record_ids.isin([i,j]),"own_series_score"] > 20).all()
assert r["own_series_edges"].edge_status.eq("нарушение шага ряда").sum() == 2
print("CONTRADICTION REPRODUCED")
