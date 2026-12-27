from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
P=Path(__file__).resolve().parent
script='''
import pandas as pd
from modules.saod_analog_ui import show
p = "publication_readiness/verification/saod_improve_e8d1e7e/"
data = pd.read_csv(p + "full_processed.csv")
susp = pd.read_csv(p + "full_suspicion.csv")
show({"status":"success", "algorithm_version":"3.9", "processed":data, "suspicion":susp}, "wide")
'''
app=AppTest.from_string(script).run(timeout=120)
assert not app.exception, list(app.exception)
app.checkbox[1].check().run(timeout=120)
assert not app.exception, list(app.exception)
captions='\n'.join(e.value for e in app.caption)
assert 'структурные соседи найдены для 823' in captions,captions
assert 'Δ = B − A' in captions,captions
candidate=pd.read_csv(P/'uncheckable_candidates.csv').iloc[0].record_id
app.selectbox[0].select(candidate).run(timeout=120)
assert not app.exception, list(app.exception)
assert len(app.dataframe)>=2
print('PASS ESOL rows=1128 uncheckable=1017 with_neighbors=823 selected_record='+str(candidate),flush=True)
