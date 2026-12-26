from pathlib import Path
import pandas as pd,json
P=Path('publication_readiness/verification/saod_logic_b99f706')
for name in ('ESOL','FreeSolv','Lipophilicity'):
 b=P/name/'baseline';m=json.loads((b/'meta.json').read_text(encoding='utf8'));
 if m['status']=='partial_success':
  print('\n',name,'partial_success',m['errors']);
  for v in ('permuted','injected'):
   x=json.loads((P/name/v/'meta.json').read_text(encoding='utf8')); print(v,x['status'],x['errors'])
  continue
 d=pd.read_csv(b/'suspicion.csv').set_index('record_id');inc=pd.read_csv(b/'analysis_inclusion_table.csv');print('\n',name,'status',m['status'],'series',m['series'],'memberships',m['membership_rows'],'counts',d.final_status_code.value_counts().to_dict(),'inclusion',inc.status_code.value_counts().to_dict(),'warnings',m['warnings'])
 for v in ('permuted','injected','affine'):
  p=P/name/v/'meta.json'
  if not p.exists():continue
  meta=json.loads(p.read_text(encoding='utf8'));x=pd.read_csv(p.parent/'suspicion.csv').set_index('record_id');cmp=d[['final_status_code']].join(x[['final_status_code']],lsuffix='_before',rsuffix='_after',how='outer'); changed=cmp[cmp.final_status_code_before!=cmp.final_status_code_after]
  ids=[f'{name}_{n:05}' for n in meta['injected_source_positions']]
  print(v,'changed',len(changed),'rows',changed.to_dict('index'),'injected',cmp.reindex(ids).to_dict('index'))
for name in ('ESOL','FreeSolv'):
 b=P/'alcohols'/name/'baseline'; i=P/'alcohols'/name/'injected'
 if not (i/'meta.json').exists():continue
 m=json.loads((b/'meta.json').read_text(encoding='utf8'));mi=json.loads((i/'meta.json').read_text(encoding='utf8'));d=pd.read_csv(b/'suspicion.csv').set_index('record_id');x=pd.read_csv(i/'suspicion.csv').set_index('record_id');cmp=d[['final_status_code']].join(x[['final_status_code']],lsuffix='_before',rsuffix='_after');print('\nALCOHOL',name,'n',len(d),'status',m['status'],'series',m['series'],'memberships',m['membership_rows'],'counts',d.final_status_code.value_counts().to_dict(),'warnings',m['warnings'],'id',mi['injected_record_id'],'comparison',cmp.to_dict('index'))
