import pandas as pd
from pathlib import Path
P=Path('publication_readiness/verification');old=pd.read_csv(P/'saod_multi_loo_88552fd/results.csv');new=pd.read_csv(P/'saod_step_fix_b9af6eb/results.csv');keys=['panel','case'];o=old.set_index(keys).sort_index();n=new.set_index(keys).sort_index();pd.testing.assert_index_equal(o.index,n.index);pd.testing.assert_series_equal(o.loo_hits,n.loo_hits);pd.testing.assert_series_equal(o.loo_all,n.loo_all);print('identical LOO rankings in',len(o),'cases');
for typ in ('control','double_same','double_opposite','swap'):
 a=o.xs(typ,level='case');b=n.xs(typ,level='case');print(typ,'experiments',len(a),'targets',int(a.n_targets.sum()),'old_target',int(a.target_alerts.sum()),'new_target',int(b.target_alerts.sum()),'old_other',int(a.other_alerts.sum()),'new_other',int(b.other_alerts.sum()))
print('PASS')
