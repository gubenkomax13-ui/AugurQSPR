from streamlit.testing.v1 import AppTest
source='''
import json
from pathlib import Path
import pandas as pd
from modules.saod2_core import run_saod2_analysis
from modules.saod_diagnostic_ui import show
m=json.loads(Path('publication_readiness/verification/saod_multi_loo_88552fd/manifest.json').read_text(encoding='utf8'))['panels']['amine']
d=pd.read_csv('publication_readiness/benchmark_rc1/inputs/FreeSolv.csv').iloc[m['positions']].copy()
d['record_id']=[f"FreeSolv_{i:05}" for i in m['positions']]
d['compound_id']=d.record_id
d.loc[d.record_id.isin(m['targets']),'expt']+=2*m['iqr']
r=run_saod2_analysis(d,'smiles','expt')
show(r,'result')
old={'own_series_edges':r['own_series_edges'],'own_series_details':r['own_series_details'].drop(columns=['loo_rank_in_series'])}
show(old,'old')
d.loc[d.record_id.isin(m['targets']),'expt']-=2*m['iqr']
show(run_saod2_analysis(d,'smiles','expt'),'clean')
'''
a=AppTest.from_string(source,default_timeout=120).run()
assert not a.exception,[x.message for x in a.exception]
assert len(a.warning)==2
assert len(a.expander)==2
assert any('Место LOO' in d.value.columns for d in a.dataframe)
assert any('повторно запустите' in x.value for x in a.info)
print('UI PASS','warnings',len(a.warning),'expanders',len(a.expander),'tables',len(a.dataframe))

a.checkbox(key='clean_loo').check().run()
assert not a.exception,[x.message for x in a.exception]
assert len([d for d in a.dataframe if 'Место LOO' in d.value.columns])==2
print('LOO WITHOUT STEP WARNING PASS')
