import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from modules.saod2_core import run_saod2_analysis,saod3_linear_fit_values,saod3_leave_one_out_expected,saod2_robust_sigma
P=Path(__file__).resolve().parent;I=P.parents[2]/'publication_readiness/benchmark_rc1/inputs';manifest=json.loads((P/'broad_manifest.json').read_text(encoding='utf8'));prior=pd.read_csv(P/'broad_robust_results.csv');rows=[]
print('protocol sha256',hashlib.sha256((P/'HYPOTHESIS_PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
for idx,cfg in enumerate(manifest):
 f=I/(cfg['dataset']+'.csv');assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg['source_sha256'];d=pd.read_csv(f).iloc[cfg['positions']].copy();d['record_id']=cfg['ids'];d['compound_id']=d.record_id;d=d.set_index('record_id',drop=False);ids=cfg['ids'];ends=[ids[0],ids[-1]];iqr=float(np.subtract(*np.percentile(d[cfg['property']],[75,25])));x=np.array(cfg['coordinates'],float)
 for row in prior[prior.panel.eq(idx)].itertuples():
  case=row.case;b=d.copy()
  if case=='swap':b.loc[ends[0],cfg['property']],b.loc[ends[1],cfg['property']]=b.loc[ends[1],cfg['property']],b.loc[ends[0],cfg['property']]
  elif case in ['opposite','same']:b.loc[ends[0],cfg['property']]+=iqr;b.loc[ends[1],cfg['property']]+=(-1 if case=='opposite' else 1)*iqr
  elif case.startswith('end_'):
   _,pos,mag=case.split('_');b.loc[ends[int(pos)],cfg['property']]+=float(mag)*iqr
  elif case.startswith('inside_'):
   _,pos,mag=case.split('_');b.loc[ids[1:-1][int(pos)],cfg['property']]+=float(mag)*iqr
  elif case!='control':raise ValueError(case)
  y=b[cfg['property']].to_numpy(float);scores=[]
  for j in range(len(ids)):
   mask=np.arange(len(x))!=j;fitted,_,_=saod3_linear_fit_values(x[mask],y[mask]);scale=max(saod2_robust_sigma(y[mask]-fitted),float(np.ptp(y[mask]))*.02,1e-6);expected,_=saod3_leave_one_out_expected(x,y,j);scores.append(abs(y[j]-expected)/scale)
  if case=='control':
   z=run_saod2_analysis(b.reset_index(drop=True),'smiles',cfg['property']);assert z['status']=='success' and not z['errors'];own=z['own_series_details'];sid='profile::'+cfg['context']+'::'+cfg['pattern'];p=own[own.series_id.eq(sid)].sort_values('series_coordinate');np.testing.assert_allclose(p.loo_training_score.to_numpy(float),scores,rtol=1e-9,atol=1e-9)
  inner=max(scores[1:-1]);raw=bool(row.robust_opposite_pair);r={'panel':idx,'dataset':cfg['dataset'],'family':cfg['family'],'case':case,'inside_max_loo':inner,'raw_pair':raw,'interior_conflict':bool(inner>=3),'unopposed_pair':bool(raw and inner<3)};rows.append(r);print(json.dumps(r),flush=True)
pd.DataFrame(rows).to_csv(P/'hypothesis_results.csv',index=False);print('PASS',len(rows),flush=True)
