from streamlit.testing.v1 import AppTest
source='''
import pandas as pd
from modules.saod2_core import run_saod2_analysis
from modules.saod_diagnostic_ui import show
s=['C'*n+'N' for n in range(2,6)]
r=run_saod2_analysis(pd.DataFrame({'s':s,'y':[1.,2.,3.,4.]}),'s','y')
show(r,'short')
old={'own_series_details':r['own_series_details'].drop(columns=['loo_training_score','loo_training_scale'])}
show(old,'old')
'''
a=AppTest.from_string(source,default_timeout=60).run();assert not a.exception,[e.message for e in a.exception]
a.checkbox(key='short_experiment').check().run();assert not a.exception,[e.message for e in a.exception];assert any('не менее пяти' in x.value for x in a.info)
a.checkbox(key='old_experiment').check().run();assert not a.exception,[e.message for e in a.exception];assert any('повторно запустите' in x.value for x in a.info)
print('SHORT SERIES AND LEGACY DICTIONARY PASS')
