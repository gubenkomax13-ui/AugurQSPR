from pathlib import Path
from streamlit.testing.v1 import AppTest
P=Path.cwd()/'publication_readiness/verification/saod_endpoint_c6bf1de'
src=f"""import pandas as pd
from modules.saod_diagnostic_ui import _show_experimental_loo
d=pd.read_csv({str(P/'nitrile_bp_control_details.csv')!r})
_show_experimental_loo(d,'test')
"""
a=AppTest.from_string(src,default_timeout=60).run()
assert not a.exception
a.checkbox(key='test_experiment').check().run()
assert not a.exception
a.checkbox(key='test_endpoints').check().run()
assert not a.exception,[e.message for e in a.exception]
matches=[x.value for x in a.dataframe if 'Квадратичный прогноз' in x.value.columns]
assert len(matches)==1 and len(matches[0])==2
rows=matches[0].set_index('ID записей')
assert abs(rows.loc['nitrile_bp_2','Линейный прогноз']-347.85)<1e-7
assert abs(rows.loc['nitrile_bp_2','Квадратичный прогноз']-351.65)<1e-7
print('PASS real nitrile data, two endpoints, linear and quadratic visible')
