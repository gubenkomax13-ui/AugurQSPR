from pathlib import Path
import json,itertools,collections
import pandas as pd
P=Path('publication_readiness/verification/saod_analog_b601eff')
NAMES=['ESOL200','FreeSolv200','Lipophilicity200','ESOL_alcohol','FreeSolv_alcohol','Alkane153']
all_results=[]
for name in NAMES:
 d=P/name
 if not (d/'candidate_meta.json').exists(): print(name,'candidate missing');continue
 cand=json.loads((d/'candidate_meta.json').read_text(encoding='utf8'));status=json.loads((d/'saod_execution.json').read_text(encoding='utf8')) if (d/'saod_execution.json').exists() else {'timeout':'pending'}
 sm=json.loads((d/'saod_meta.json').read_text(encoding='utf8')) if (d/'saod_meta.json').exists() else {'status':'timeout_or_error'}
 items=pd.read_csv(d/'candidate_items.csv').fillna('');items=items.set_index('record_id');canonical=items.canonical_smiles.to_dict();pairs=pd.read_csv(d/'candidate_pairs.csv').fillna('');cand_edges={tuple(sorted((r.id_a,r.id_b))) for r in pairs.itertuples()};neighbors=collections.defaultdict(set)
 for a,b in cand_edges:neighbors[a].add(canonical[b]);neighbors[b].add(canonical[a])
 # Distinct canonical neighbours, not raw row counts.
 one=sum(bool(neighbors[k]) for k in items.index);two=sum(len(neighbors[k])>=2 for k in items.index)
 member=set();edges=set();legacy_rows=set();legacy_pairs=set()
 if (d/'memberships.csv').exists():
  try:members=pd.read_csv(d/'memberships.csv')
  except pd.errors.EmptyDataError:members=pd.DataFrame()
  if 'record_id' in members:
   member=set(members.record_id.astype(str))
   for _,g in members.groupby('series_id'):
    ids=sorted(set(g.record_id.astype(str)) & set(canonical))
    edges.update((a,b) for a,b in itertools.combinations(ids,2) if canonical[a]!=canonical[b])
 if (d/'legacy_edges.csv').exists():
  try:legacy=pd.read_csv(d/'legacy_edges.csv')
  except pd.errors.EmptyDataError:legacy=pd.DataFrame()
  if 'compound_a_id' in legacy:
   legacy_rows=set(legacy.compound_a_id.astype(str)) | set(legacy.compound_b_id.astype(str))
   legacy_pairs={tuple(sorted((str(a),str(b)))) for a,b in zip(legacy.compound_a_id,legacy.compound_b_id) if str(a) in canonical and str(b) in canonical and canonical[str(a)]!=canonical[str(b)]}
 pcovered={x for edge in cand_edges for x in edge}; common=len(cand_edges&edges)
 classes={}
 for label in ('acid','ester','amide','amine','alcohol','phenol','nitrile','halogen','aromatic','empty'):
  selected=[i for i,row in items.iterrows() if label in row.signature.split('+')];
  if selected:classes[label]={'n':len(selected),'candidate_ge1':sum(i in pcovered for i in selected),'candidate_ge2_distinct':sum(len(neighbors[i])>=2 for i in selected),'saod_member':sum(i in member for i in selected)}
 overlap={'dataset':name,'n':len(items),'unique_structures':cand['unique_canonical'],'saod_status':sm['status'],'saod_errors':sm.get('errors',[]),'saod_series_members':len(member),'saod_series_pairs':len(edges),'legacy_edge_members':len(legacy_rows),'legacy_edge_pairs':len(legacy_pairs),'series_or_legacy_members':len(member | legacy_rows),'candidate_vs_series_or_legacy_common_records':len(pcovered & (member | legacy_rows)),'candidate_only_vs_series_or_legacy':len(pcovered-(member | legacy_rows)),'series_or_legacy_only_vs_candidate':len((member | legacy_rows)-pcovered),'candidate_pairs' :len(cand_edges),'candidate_ge1':one,'candidate_ge2_distinct':two,'saod_candidate_common_pairs':common,'both_records':len(member&pcovered),'candidate_only_records':len(pcovered-member),'saod_only_records':len(member-pcovered),'empty_signature_pairs':cand['empty_signature_pairs'],'classes':classes,'permutation_pair_difference':cand['permutation_pair_difference']}
 if name=='Alkane153' and (d/'memberships.csv').exists():
  previous=pd.read_csv('publication_readiness/verification/saod_audit_b0dda14/baseline_series_memberships.csv');overlap['previous_member_set_equal']=(set(previous.record_id.astype(str))==member)
 (d/'comparison.json').write_text(json.dumps(overlap,ensure_ascii=False,indent=2),encoding='utf8');all_results.append(overlap)
 # Detail restricted to local data; top 3 nearest neighbours for every molecule.
 if len(pairs):
  p1=pairs.rename(columns={'id_a':'id','id_b':'neighbor'});p2=pairs.rename(columns={'id_b':'id','id_a':'neighbor'});both=pd.concat([p1,p2]).sort_values(['id','similarity','neighbor'],ascending=[True,False,True]);both.groupby('id').head(3).to_csv(d/'nearest_local.csv',index=False,encoding='utf-8-sig')
 print(json.dumps(overlap,ensure_ascii=False),flush=True)
(P/'comparison_all.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2),encoding='utf8')
