import hashlib,json,platform,sys
from pathlib import Path
import numpy as np,pandas as pd,rdkit
from sklearn.linear_model import TheilSenRegressor
from modules.saod2_core import saod2_prepare_structures,run_saod2_analysis
from modules.saod_groups import structural_groups
P=Path(__file__).resolve().parent; R=P.parents[2]; I=R/'publication_readiness/benchmark_rc1/inputs'; path=I/'Lipophilicity.csv'; source=pd.read_csv(path)
print('revision 2e25e11 python',platform.python_version(),'rdkit',rdkit.__version__,'protocol',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
for n in ['Lipophilicity','FreeSolv','ESOL']:
 print(n,hashlib.sha256((I/(n+'.csv')).read_bytes()).hexdigest(),flush=True)
old=set()
for n,prop in [('FreeSolv','expt'),('ESOL','measured log solubility in mols per litre')]:
 f=saod2_prepare_structures(pd.read_csv(I/(n+'.csv')),'smiles',prop);old.update(f.loc[f.valid_structure,'canonical_smiles'])
source['record_id']=['lip_%05d'%i for i in range(len(source))];source['compound_id']=source.record_id
p=saod2_prepare_structures(source,'smiles','exp');p=p[p.valid_structure & p.property_value.notna() & ~p.duplicate_conflict & ~p.canonical_smiles.isin(old)].copy();p=p.drop_duplicates('canonical_smiles',keep=False)
g,_=structural_groups(p);g=g[g.rule.eq('Длина н-алкила')].copy();g=g[~g.variation.str.contains(' \| ',regex=True)];g['series_coordinate']=g.variation.str.len()-1
chosen=[];used=set()
for (ctx,core),b in g.groupby(['context','common'],sort=True):
 b=b.sort_values('series_coordinate')
 if not 4<=len(b)<=5 or b.series_coordinate.nunique()!=len(b) or used.intersection(b.smiles):continue
 b=b.merge(p[['record_id','canonical_smiles']],left_on='smiles',right_on='canonical_smiles',validate='one_to_one');chosen.append((ctx,core,b));used.update(b.smiles)
 if len(chosen)==2:break
print('candidates',len(p),'selected',[(k,len(b)) for _,k,b in chosen],flush=True)
manifest=[];results=[];details=[]; alerts={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
for context,pattern,b in chosen:
 ids=list(b.record_id); xvalues=b.series_coordinate.to_numpy(dtype=float); indices=[len(ids)//2-1,len(ids)//2]; targets=[ids[i] for i in indices]; base=source.set_index('record_id').loc[ids].copy();iqr=float(np.subtract(*np.percentile(base.exp,[75,25])));manifest.append({'context':context,'pattern':pattern,'ids':ids,'positions':[int(x[4:]) for x in ids],'coordinates':xvalues.tolist(),'iqr':iqr,'targets':targets})
 if iqr==0: print('zero IQR, panel skipped',pattern,flush=True);continue
 cases=[('control',{}),('first_up',{targets[0]:iqr}),('first_down',{targets[0]:-iqr}),('second_up',{targets[1]:iqr}),('second_down',{targets[1]:-iqr}),('opposite',{targets[0]:2*iqr,targets[1]:-2*iqr}),('swap',None)]
 for name,changes in cases:
  t=base.copy()
  if changes is None:t.loc[targets[0],'exp'],t.loc[targets[1],'exp']=t.loc[targets[1],'exp'],t.loc[targets[0],'exp'];target=set(targets)
  else:
   for k,v in changes.items():t.loc[k,'exp']+=v
   target=set(changes)
  z=run_saod2_analysis(t.reset_index(),'smiles','exp');assert z['status']=='success' and not z['errors'],(z['status'],z['errors']);statuses=z['suspicion'].set_index('record_id').final_status_code;standard=set(statuses[statuses.isin(alerts)].index);loo=set();det=z['own_series_details']
  if not det.empty and 'loo_training_score' in det:
   for row in det.itertuples():
    if pd.notna(row.loo_training_score) and row.loo_training_score>=3:loo.update(str(row.record_ids).split(', '))
  scores={};y=t.exp.to_numpy(float)
  for j,idx in enumerate(ids):
   mask=np.arange(len(ids))!=j; X=xvalues[mask].reshape(-1,1);Y=y[mask]; model=TheilSenRegressor(random_state=42).fit(X,Y); resid=Y-model.predict(X);sigma=max(1.4826*np.median(np.abs(resid-np.median(resid))),np.ptp(Y)*.02,.05);scores[idx]=abs(float(y[j]-model.predict([[xvalues[j]]])[0]))/sigma
  robust={k for k,v in scores.items() if v>=3}
  row={'pattern':pattern,'case':name,'targets':len(target),'robust_target':len(robust&target),'robust_other':len(robust-target),'saod_target':len(standard&target),'saod_other':len(standard-target),'loo_target':len(loo&target),'loo_other':len(loo-target)};results.append(row);print(json.dumps(row),flush=True)
  for idx in ids:details.append({'pattern':pattern,'case':name,'record_id':idx,'target':idx in target,'score':scores[idx],'saod_code':statuses.get(idx,''),'loo_flag':idx in loo})
(P/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8');pd.DataFrame(results).to_csv(P/'results.csv',index=False);pd.DataFrame(details).to_csv(P/'details.csv',index=False);print('COMPLETE',flush=True)
