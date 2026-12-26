from pathlib import Path
import json,hashlib,sys,subprocess,platform
import pandas as pd,numpy as np,rdkit
from modules.saod2_core import run_saod2_analysis,saod3_linear_fit_values,saod2_robust_sigma
P=Path(__file__).resolve().parent;ROOT=P.parents[2];OLD=P.parent/'saod_multi_loo_88552fd';I=ROOT/'publication_readiness/benchmark_rc1/inputs';ALERT={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
CFG={'amine':'expt','acid':'expt','ketone_ESOL':'measured log solubility in mols per litre','ketone_FreeSolv':'expt'}
def job():
 m=json.loads((OLD/'manifest.json').read_text(encoding='utf8'));results=[];detailsout=[]
 print('revision 4d983d3 + 3.7 protocol_sha256',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),'python',platform.python_version(),'rdkit',rdkit.__version__,'pandas',pd.__version__,flush=True)
 for panel,col in CFG.items():
  v=m['panels'][panel];path=I/(v['source']+'.csv');assert hashlib.sha256(path.read_bytes()).hexdigest()==v['sha256'];d=pd.read_csv(path).iloc[v['positions']].copy();d['record_id']=[f"{v['source']}_{i:05}" for i in v['positions']];d['compound_id']=d.record_id;d=d.set_index('record_id',drop=False);i,j=v['targets'];iqr=v['iqr'];series=v['series'];cases=[('control',[],0,0),('single_up',[i],2,0),('single_down',[i],-2,0),('double_same',[i,j],2,2),('double_opposite',[i,j],2,-2),('swap',[i,j],0,0)]
  for label,targets,f1,f2 in cases:
   w=d.copy()
   if label=='swap':w.loc[i,col],w.loc[j,col]=d.loc[j,col],d.loc[i,col]
   elif targets:
    w.loc[i,col]+=f1*iqr
    if len(targets)>1:w.loc[j,col]+=f2*iqr
   z=run_saod2_analysis(w.reset_index(drop=True),'smiles',col);assert z['status']=='success' and not z['errors'],(z['status'],z['errors']);det=z['own_series_details'];det=det[det.series_id.eq(series)].sort_values('series_coordinate');assert len(det)==len(v['series_ids']);x=det.series_coordinate.to_numpy(float);y=det.property_value.to_numpy(float);s=z['suspicion'].set_index('record_id').final_status_code;summary=z['own_series_summary'];summary=summary[summary.series_id.eq(series)].iloc[0];flagged=[];statuscounts={};
   for k,row in enumerate(det.itertuples()):
    mask=np.arange(len(x))!=k;pred,_,_=saod3_linear_fit_values(x[mask],y[mask]);train=y[mask]-pred;sig=max(saod2_robust_sigma(train),float(np.ptp(y[mask]))*.02,1e-6);score=abs(float(row.loo_own_series_residual))/sig if np.isfinite(row.loo_own_series_residual) else np.nan;assert np.isclose(score,row.loo_training_score,rtol=1e-10,atol=1e-10), (panel,label,k,score,row.loo_training_score);flag=np.isfinite(score) and score>=3;rid=str(row.record_ids);flagged.extend([rid] if flag else []);statuscounts[str(row.own_series_status)]=statuscounts.get(str(row.own_series_status),0)+1;detailsout.append({'panel':panel,'case':label,'record_id':rid,'target':rid in targets,'own_status':row.own_series_status,'own_score':row.own_series_score,'loo_abs':abs(row.loo_own_series_residual),'train_sigma':sig,'candidate_score':score,'candidate_alert':flag,'final_status':s.get(rid,'MISSING')})
   flagged=set(flagged);alert=set(s.index[s.isin(ALERT)]);item={'panel':panel,'case':label,'targets':len(targets),'own_status_counts':statuscounts,'own_sigma':float(summary.own_series_residual_sigma),'delta_sigma':float(summary.own_series_delta_sigma),'internally_consistent':bool(summary.internally_consistent),'reference_status':'|'.join(z['reference_hierarchy'].get('reference_status',pd.Series(dtype=str)).astype(str)), 'saod_target_alerts':len(alert&set(targets)),'saod_other_alerts':len(alert-set(targets)),'loo_target_alerts':len(flagged&set(targets)),'loo_other_alerts':len(flagged-set(targets)),'loo_total_alerts':len(flagged),'warnings':z['warnings']};previous=pd.read_csv(P.parent/'saod_step_fix_b9af6eb/results.csv'); mapping={'single_up':'single_large_up','single_down':'single_large_down'}; prior=previous[(previous.panel==panel)&(previous.case==mapping.get(label,label))].iloc[0]; assert item['saod_target_alerts']==prior.target_alerts and item['saod_other_alerts']==prior.other_alerts,(panel,label,item,prior.to_dict()); results.append(item);print('CASE',json.dumps(item,ensure_ascii=False),flush=True)
 pd.DataFrame(results).to_json(P/'summary.json',orient='records',force_ascii=False,indent=2);pd.DataFrame(detailsout).to_csv(P/'details_local.csv',index=False,encoding='utf-8-sig');print('COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (P/'worker.log').open('w',encoding='utf8') as f:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120);print('exit_code',r.returncode);sys.exit(r.returncode)
   except subprocess.TimeoutExpired:print('TIMEOUT');sys.exit(124)
