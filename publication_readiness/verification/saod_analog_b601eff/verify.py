from pathlib import Path
import json,hashlib,pandas as pd
p=Path('publication_readiness/verification/saod_analog_b601eff');all=json.loads((p/'comparison_all.json').read_text(encoding='utf8'));assert len(all)==6
for r in all:
 d=p/r['dataset'];c=json.loads((d/'candidate_meta.json').read_text(encoding='utf8'));s=json.loads((d/'saod_meta.json').read_text(encoding='utf8'))
 assert c['input_sha256']==s['input_sha256']; assert c['source_positions']==s['source_positions'];assert c['permutation_pair_difference']==0
 for mode in ('candidate','saod'):assert json.loads((d/(mode+'_execution.json')).read_text(encoding='utf8'))=={'returncode':0,'timeout':False}
 for kind in ('bit_stereo','count_stereo'):assert json.loads((d/(kind+'_meta.json')).read_text(encoding='utf8'))['permutation_difference']==0
 n=pd.read_csv(d/'nearest_local.csv');assert n.groupby('id').size().max()<=3
 print(r['dataset'],'same input and positions; permutation checks pass; nearest <=3; status',r['saod_status'])
print('protocol SHA256',hashlib.sha256((p/'PROTOCOL.md').read_bytes()).hexdigest())
