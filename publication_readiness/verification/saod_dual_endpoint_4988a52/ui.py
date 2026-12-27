from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path.cwd()
f=root/'publication_readiness/verification/saod_endpoint_c6bf1de/nitrile_bp_control_details.csv'
source=f"""import pandas as pd
from modules.saod_diagnostic_ui import _show_experimental_loo
d=pd.read_csv({str(f)!r})
_show_experimental_loo(d,'test')
"""
a=AppTest.from_string(source,default_timeout=60).run()
assert not a.exception
a.checkbox(key='test_experiment').check().run()
a.checkbox(key='test_endpoints').check().run()
assert not a.exception,[e.message for e in a.exception]
assert any('может скрывать одновременно' in str(x.value) for x in a.caption)
assert any('Квадратичный прогноз' in x.value.columns for x in a.dataframe)
print('PASS real nitrile data, endpoint warning visible')
