from pathlib import Path
import json
import pandas as pd
from modules.saod_analog_ui import _uncheckable_neighbor_counts
P=Path(__file__).resolve().parent;B=P.parent/'saod_esol_wide_2c003bd';items=[]
def read(path):
 try:return pd.read_csv(path)
 except pd.errors.EmptyDataError:return pd.DataFrame()
for old in sorted(B.glob('full_*.csv')):
 new=P/old.name
 if not new.exists():items.append(dict(table=old.name,equal=False,reason='missing new output'));continue
 a,b=read(old),read(new);missing=sorted(set(a.columns)-set(b.columns))
 if missing:items.append(dict(table=old.name,equal=False,reason='missing old columns: '+str(missing)));continue
 try:
  if {'reason_code','reason'}.issubset(a.columns):
   mask=a.reason_code.eq('no_structural_analogs')
   assert b.loc[mask,'reason'].eq('нет подходящей опоры для численной проверки').all()
   a.loc[mask,'reason']='нет подходящей опоры для численной проверки'
  pd.testing.assert_frame_equal(a,b[a.columns],check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
  items.append(dict(table=old.name,equal=True,reason=''))
 except AssertionError as e:items.append(dict(table=old.name,equal=False,reason=str(e)[:450]))
pd.DataFrame(items).to_csv(P/'core_regression_comparison.csv',index=False)
oldpairs=read(B/'pairs.csv');newpairs=read(P/'pairs.csv')
def keys(df):return {(r.context,*sorted((r.smiles_a,r.smiles_b))) for r in df.itertuples()}
oldk,newk=keys(oldpairs),keys(newpairs)
data=read(P/'full_processed.csv');nodes=read(P/'analog_inventory.csv');susp=read(P/'full_suspicion.csv')
counts=_uncheckable_neighbor_counts(data,nodes,susp)
olddata=read(B/'full_processed.csv');oldnodes=read(B/'analog_inventory.csv');oldsusp=read(B/'full_suspicion.csv')
oldcounts=_uncheckable_neighbor_counts(olddata,oldnodes,oldsusp)
summary=dict(core_tables=len(items),core_tables_equal=sum(x['equal'] for x in items),core_tables_changed=[x for x in items if not x['equal']],
 old_pair_count=len(oldk),new_pair_count=len(newk),old_pairs_lost=len(oldk-newk),new_pairs_added=len(newk-oldk),
 old_unlabeled=int(read(B/'nodes.csv').classes.eq('нет меток').sum()),new_unlabeled=int(read(P/'nodes.csv').classes.eq('нет меток').sum()),
 processed_descriptive_labels=int(data.structural_class_labels.notna().sum()),narrow_unsupported=int(data.chemical_class.eq('unsupported').sum()),
 old_structures_with_neighbors=int(oldnodes.neighbors.gt(0).sum()),new_structures_with_neighbors=int(nodes.neighbors.gt(0).sum()),
 old_uncheckable_with_neighbors=oldcounts[0] if oldcounts else None,
 uncheckable_with_neighbors=counts[0] if counts else None,uncheckable_records=counts[1] if counts else None)
(P/'baseline_comparison.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if oldk-newk:raise AssertionError('existing pair was lost')
if not all(x['equal'] for x in items):raise AssertionError('scientific core output changed')
