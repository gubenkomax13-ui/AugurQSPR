from streamlit.testing.v1 import AppTest
a=AppTest.from_string("""
from modules.saod_analog_ui import show
from modules.saod2_core import saod2_prepare_structures
import pandas as pd
df=pd.read_csv("publication_readiness/benchmark_rc1/inputs/FreeSolv.csv").sample(200,random_state=42)
show(dict(processed=saod2_prepare_structures(df,'smiles','expt')), 'demo')
""",default_timeout=120).run()
a.checkbox(key='demo').check().run()
a.selectbox(key='demo_change').select('*C → *O').run()
a.checkbox(key='demo_draw').check().run()
assert not a.exception, a.exception
assert len(a.get("imgs"))==2, a.get("imgs")
print("images",len(a.get("imgs")), "pairs",len(a.selectbox(key='demo_pair').options))
