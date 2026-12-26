from pathlib import Path
import json,hashlib,sys,subprocess,platform
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent;ROOT=P.parents[2];I=ROOT/'publication_readiness/benchmark_rc1/inputs';ALERT={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
CFG={'amine':('FreeSolv','expt',[75,630,249,540,569,233,60]),'acid':('FreeSolv','expt',[460,283,213,201,157]),'ketone_ESOL':('ESOL','measured log solubility in mols per litre',[148,59,1009,757,978,948,244]),'ketone_FreeSolv':('FreeSolv','expt',[487,457,611,112,73,248,342,315])}
def analyse(d,col):
 r=run_saod2_analysis(d,'smiles',col);assert r['status']=='success' and not r['errors'],(r['status'],r['errors']);return r
def job():
 results=[];manifest={'revision':'b9af6eb+changes','protocol_sha256':hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'rdkit':rdkit.__version__,'pandas':pd.__version__,'panels':{}}
 for panel,(name,col,pos) in CFG.items():
  path=I/(name+'.csv');d=pd.read_csv(path).iloc[pos].copy();d['record_id']=[f'{name}_{i:05}' for i in pos];d['compound_id']=d.record_id;d=d.reset_index(drop=True);base=analyse(d,col);summ=base['own_series_summary'];candidate=summ[summ.series_source.eq('graph_profile')];assert len(candidate)==1;series=candidate.iloc[0].series_id;detail=base['own_series_details'];detail=detail[detail.series_id.eq(series)].sort_values('series_coordinate');ids=detail.record_ids.astype(str).tolist();assert len(ids)>=4 and len(set(ids))==len(ids);n=len(ids);i=ids[n//2-1];j=ids[n//2];d=d.set_index('record_id',drop=False);vals=d.loc[ids,col];iqr=float(vals.quantile(.75)-vals.quantile(.25));assert iqr>0 and d.loc[i,col]!=d.loc[j,col];base_status=base['suspicion'].set_index('record_id').final_status_code;manifest['panels'][panel]=dict(source=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),positions=pos,series=series,series_ids=ids,targets=[i,j],iqr=iqr,base_status=base_status.value_counts().to_dict());print('PANEL',panel,'series_points',n,'targets',i,j,'IQR',iqr,'base_status',base_status.value_counts().to_dict(),flush=True)
  cases=[('control',[],0,0),('single_small_up',[i],.2,0),('single_small_down',[i],-.2,0),('single_large_up',[i],2,0),('single_large_down',[i],-2,0),('double_same',[i,j],2,2),('double_opposite',[i,j],2,-2),('swap',[i,j],0,0)]
  for label,targets,f1,f2 in cases:
   work=d.copy()
   if label=='swap':work.loc[i,col],work.loc[j,col]=d.loc[j,col],d.loc[i,col]
   elif targets:
    work.loc[i,col]+=f1*iqr
    if len(targets)==2:work.loc[j,col]+=f2*iqr
   z=analyse(work.reset_index(drop=True),col);s=z['suspicion'].set_index('record_id').final_status_code;assert set(s.index)==set(d.index);detail=z['own_series_details'];detail=detail[detail.series_id.eq(series)];scores=detail.set_index('record_ids').loo_own_series_residual.abs();ranked=scores.dropna().sort_values(ascending=False);k=len(targets);top=list(ranked.index[:k]);boundary_tie=bool(k and len(ranked)>k and np.isclose(ranked.iloc[k-1],ranked.iloc[k],rtol=1e-10,atol=1e-10));hits=len(set(top)&set(targets));alert=set(s.index[s.isin(ALERT)]);row={'panel':panel,'case':label,'n_targets':k,'targets':'|'.join(targets),'loo_top':'|'.join(top if k else list(ranked.index[:1])),'loo_hits':hits,'loo_all':bool(k and hits==k and not boundary_tie),'tie':boundary_tie,'target_alerts':len(set(targets)&alert),'other_alerts':len(alert-set(targets)),'control_alerts':int(base_status.isin(ALERT).sum()),'status':z['status'],'warnings':'|'.join(z['warnings'])};results.append(row);print('CASE',json.dumps(row,ensure_ascii=False),flush=True)
 pd.DataFrame(results).to_csv(P/'results.csv',index=False,encoding='utf-8-sig');(P/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8');print('COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (P/'worker.log').open('w',encoding='utf8') as f:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120);print('exit_code',r.returncode);sys.exit(r.returncode)
   except subprocess.TimeoutExpired:print('TIMEOUT');sys.exit(124)
