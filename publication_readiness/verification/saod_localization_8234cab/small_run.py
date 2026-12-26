from pathlib import Path
import json,sys,subprocess,hashlib,platform,time
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent;ROOT=P.parents[2]; P=P/'small';P.mkdir(exist_ok=True); OLD=ROOT/'publication_readiness/verification/saod_logic_b99f706/alcohols'; INPUT=ROOT/'publication_readiness/benchmark_rc1/inputs'; CFG={'ESOL':'measured log solubility in mols per litre','FreeSolv':'expt'}; ALERT={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW'}
def run(d,name,col):
 z=run_saod2_analysis(d,'smiles',col);assert not z['errors'] and z['status']=='success',(z['status'],z['errors']);return z

def job():
 summary=[];manifest={'revision':'8234cab','protocol_sha256':hashlib.sha256((P.parent/'PROTOCOL_SMALL.md').read_bytes()).hexdigest(),'python':platform.python_version(),'rdkit':rdkit.__version__,'pandas':pd.__version__,'inputs':{}}
 for name,col in CFG.items():
  path=INPUT/(name+'.csv');past=json.loads((OLD/name/'baseline/meta.json').read_text(encoding='utf8'));digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==past['input_sha256'];pos=past['selected_source_positions'];df=pd.read_csv(path).iloc[pos].copy();df['record_id']=[f'{name}_{i:05d}' for i in pos];df['compound_id']=df.record_id;df=df.reset_index(drop=True);offset=0.2*(df[col].quantile(.75)-df[col].quantile(.25));manifest['inputs'][name]={'sha256':digest,'positions':pos,'offset':offset};base=run(df,name,col);base_s=base['suspicion'].set_index('record_id');assert len(base['own_series_summary'])==1 and len(base['own_series_details'])==len(df);print(name,'BASE_SUMMARY',base['own_series_summary'][['series_id','n_points','internally_consistent','internal_status','own_series_residual_sigma','own_series_delta_sigma']].to_dict('records'),'base_status',base_s.final_status_code.value_counts().to_dict(),flush=True)
  cases=[('control',None,0)]+[(str(i)+sign,i,factor) for i in range(len(df)) for sign,factor in [('+',1),('-',-1)]]
  for label,i,sgn in cases:
   work=df.copy();target=None if i is None else work.loc[i,'record_id'];
   if i is not None:work.loc[i,col]+=sgn*offset
   result=run(work,name,col);local=P/'local_cases'/name/label;local.mkdir(parents=True,exist_ok=True);[(result[k].to_csv(local/(k+'.csv'),index=False,encoding='utf-8-sig')) for k in ('suspicion','own_series_details','own_series_summary','reference_hierarchy')];s=result['suspicion'].set_index('record_id');details=result['own_series_details'].copy();assert len(s)==len(df) and not s.index.duplicated().any() and len(details)==len(df);scores=details.set_index('record_ids')['loo_own_series_residual'].abs();mx=scores.max();winners=sorted(scores.index[np.isclose(scores,mx,rtol=1e-10,atol=1e-10)].astype(str).tolist());ss=result['own_series_summary'].iloc[0];changed=(s.final_status_code!=base_s.loc[s.index].final_status_code);checkchange=(s.overall_checkability!=base_s.loc[s.index].overall_checkability);alerts=s.final_status_code.isin(ALERT);row={'dataset':name,'case':label,'target':target,'carbon_position':None if i is None else i,'direction':sgn,'top1_correct':bool(target in winners and len(winners)==1) if target else None,'ties':len(winners),'winners':'|'.join(winners),'target_alert':bool(alerts.get(target,False)) if target else None,'other_alerts':int(alerts.sum()-(int(alerts.get(target,False)) if target else 0)),'changed_other':int(changed.sum()-(int(changed.get(target,False)) if target else 0)),'checkability_changed':int(checkchange.sum()),'internally_consistent':bool(ss.internally_consistent),'reference_status':'|'.join(result['reference_hierarchy'].get('reference_status',pd.Series(dtype=str)).astype(str).tolist()),'sigma':float(ss.own_series_residual_sigma),'warnings':'|'.join(result['warnings'])};summary.append(row);print('CASE',json.dumps(row,ensure_ascii=False),flush=True)
 result=pd.DataFrame(summary);result.to_csv(P/'diagnostics.csv',index=False,encoding='utf-8-sig');(P/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8');print('SUMMARY',result.groupby('dataset').agg(cases=('case','size'),top1=('top1_correct',lambda s:sum(s==True)),target_alert=('target_alert',lambda s:sum(s==True)),mean_other_alerts=('other_alerts','mean')).to_string(),flush=True);print('COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (P/'worker.log').open('w',encoding='utf8') as f:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=120);print('exit_code',r.returncode,flush=True);sys.exit(r.returncode)
   except subprocess.TimeoutExpired:print('TIMEOUT',flush=True);sys.exit(124)
