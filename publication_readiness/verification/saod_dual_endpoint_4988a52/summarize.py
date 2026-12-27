from pathlib import Path
import pandas as pd,hashlib,json
P=Path(__file__).resolve().parent
pilot=pd.read_csv(P/'results.csv');inside=pd.read_csv(P/'interior_results.csv');broad=pd.read_csv(P/'broad_robust_results.csv');hyp=pd.read_csv(P/'hypothesis_results.csv');ext=pd.read_csv(P/'external_results.csv')
for f in ['PROTOCOL.md','INTERIOR_PROTOCOL.md','BROAD_PROTOCOL.md','ROBUST_PROTOCOL.md','HYPOTHESIS_PROTOCOL.md','EXTERNAL_PROTOCOL.md','external.csv','broad_manifest.json']:
 print(f,hashlib.sha256((P/f).read_bytes()).hexdigest())
print('pilot cases',len(pilot),'short additional interior',len(inside),'broad cases',len(broad),'external cases',len(ext))
for case in ['control','opposite','same','swap','interior_up','interior_down','endpoint_and_interior']:
 d=pilot[pilot.case.eq(case)];print('PILOT',case,'scenarios',len(d),'targets',int(d.endpoint_targets.sum()),'LOO',int(d.loo_target.sum()),'dual',int(d.dual_target.sum()),'LOO additional',int(d.loo_other_end.sum()),'dual additional',int(d.dual_other_end.sum()))
print('short interior opposite pair',int(inside.opposite_pair.sum()),'of',len(inside),'any end',int(inside.endpoint_flags.gt(0).sum()))
broad['type']=broad.case.map(lambda x:'interior' if x.startswith('inside_') else 'single_end' if x.startswith('end_') else x)
cols=['endpoint_targets','saod_target','loo_target','interval_target','dual_target','robust_target','saod_other_end','loo_other_end','interval_other_end','dual_other_end','robust_other_end']
print('BROAD',broad.groupby('type')[cols].sum().to_string())
hyp['type']=hyp.case.map(lambda x:'interior' if x.startswith('inside_') else 'single_end' if x.startswith('end_') else x)
print('HYPOTHESIS',hyp.groupby('type').agg(cases=('case','size'),raw=('raw_pair','sum'),conflicts=('interior_conflict','sum'),unopposed=('unopposed_pair','sum')).to_string())
ext['type']=ext.case.map(lambda x:'interior' if x.startswith('inside_') else 'single_end' if x.startswith('end_') else x)
print('EXTERNAL',ext.groupby('type').sum(numeric_only=True).to_string())
print('PASS')
