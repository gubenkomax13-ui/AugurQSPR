import sys,json,hashlib,platform
from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd,rdkit
from modules.saod2_core import saod2_prepare_structures,run_saod2_analysis
from modules.saod_groups import structural_groups
P=Path(__file__).resolve().parent;root=P.parents[2];path=root/'publication_readiness/benchmark_rc1/inputs/FreeSolv.csv'; source=pd.read_csv(path); m=json.loads((P.parent/'saod_multi_loo_88552fd/manifest.json').read_text(encoding='utf8'))['panels']
print('base 5c368e8',platform.python_version(),rdkit.__version__,'input',hashlib.sha256(path.read_bytes()).hexdigest(),'protocol',hashlib.sha256((P/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
d=saod2_prepare_structures(source,'smiles','expt'); d=d[d.valid_structure & d.property_value.notna() & ~d.duplicate_conflict]; values=d.groupby('canonical_smiles').property_value.median();g,_=structural_groups(d);g=g[g.scope.eq('Один тип замены')]; E=[]
for (ctx,rule,core),b in g.groupby(['context','rule','common']):
 for a,z in combinations(list(b.itertuples()),2):
  if ' | ' in a.variation or ' | ' in z.variation or a.variation==z.variation: continue
  if a.variation>z.variation:a,z=z,a
  E.append((ctx,rule,core,a.variation,z.variation,a.smiles,z.smiles))
e=pd.DataFrame(E,columns=['ctx','rule','core','a','b','s1','s2']).drop_duplicates(); e['delta']=[values[z]-values[a] for a,z in zip(e.s1,e.s2)]
rows=[]; details=[]; alerts={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW','SERIES_STEP_REVIEW'}
for panel in ['amine','acid']:
 cfg=m[panel]; assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sha256']; w=source.iloc[cfg['positions']].copy(); w['record_id']=[f'FreeSolv_{i:05}' for i in cfg['positions']];w['compound_id']=w.record_id
 prep=saod2_prepare_structures(w,'smiles','expt'); mapping=dict(zip(prep.record_id,prep.canonical_smiles)); panelset=set(mapping.values()); panel_edges=e[e.s1.isin(panelset)&e.s2.isin(panelset)]; available=[]
 for edge in panel_edges.itertuples():
  ref=e[(e.ctx==edge.ctx)&(e.rule==edge.rule)&(e.a==edge.a)&(e.b==edge.b)&(e.core!=edge.core)&~e.s1.isin(panelset)&~e.s2.isin(panelset)]
  dv=ref.groupby('core').delta.median().to_numpy()
  if len(dv)>=3:
   med=np.median(dv); scale=max(1.4826*np.median(np.abs(dv-med)),.25);available.append((edge.s1,edge.s2,med,scale,edge.core))
 print('panel',panel,'molecules',len(w),'candidate pairs',len(panel_edges),'eligible edges',len(available),flush=True)
 ids=cfg['targets']; iq=cfg['iqr'];cases=[('control',{}),('first_up',{ids[0]:iq}),('first_down',{ids[0]:-iq}),('second_up',{ids[1]:iq}),('second_down',{ids[1]:-iq}),('opposite',{ids[0]:2*iq,ids[1]:-2*iq}),('swap',None)]
 for case,changes in cases:
  x=w.copy().set_index('record_id',drop=False)
  if changes is None: x.loc[ids[0],'expt'],x.loc[ids[1],'expt']=x.loc[ids[1],'expt'],x.loc[ids[0],'expt'];target=set(ids)
  else:
   for k,v in changes.items():x.loc[k,'expt']+=v
   target=set(changes)
  z=run_saod2_analysis(x.reset_index(drop=True),'smiles','expt');assert z['status']=='success' and not z['errors']; ss=z['suspicion'].set_index('record_id').final_status_code; flagged=set(ss[ss.isin(alerts)].index)
  detail=z['own_series_details'];loo=set()
  if not detail.empty and 'loo_training_score' in detail:
   for t in detail.itertuples():
    if pd.notna(t.loo_training_score) and t.loo_training_score>=3:loo.update(str(t.record_ids).split(', '))
  v={mapping[k]:float(row.expt) for k,row in x.iterrows()}; preds={s:[] for s in panelset}
  for a,b,med,scale,core in available:
   preds[a].append((b,v[b]-med,scale));preds[b].append((a,v[a]+med,scale))
  scores={}
  for rid,s in mapping.items():
   partners={p[0] for p in preds[s]}
   if len(partners)>=2:
    # Collapse repeated matching cores per neighbour before aggregation.
    per=[(np.median([q[1] for q in preds[s] if q[0]==p]),np.median([q[2] for q in preds[s] if q[0]==p])) for p in sorted(partners)]
    scores[rid]=abs(v[s]-np.median([p[0] for p in per]))/max(.25,np.median([p[1] for p in per]))
  transfer={k for k,s in scores.items() if s>=3}
  row=dict(panel=panel,case=case,targets=len(target),transfer_eligible=len(scores),transfer_target=len(transfer&target),transfer_other=len(transfer-target),saod_target=len(flagged&target),saod_other=len(flagged-target),loo_target=len(loo&target),loo_other=len(loo-target),target_eligible=len(target&set(scores)))
  rows.append(row); print(json.dumps(row),flush=True)
  for k in x.index: details.append(dict(panel=panel,case=case,record_id=k,target=k in target,transfer_score=scores.get(k,np.nan),saod_code=ss.get(k,''),loo_flag=k in loo))
pd.DataFrame(rows).to_csv(P/'results.csv',index=False);pd.DataFrame(details).to_csv(P/'details.csv',index=False);print('PASS',flush=True)
