from streamlit.testing.v1 import AppTest
from pathlib import Path
a=AppTest.from_string(f"""
import sys
sys.path.insert(0,{str(Path(__file__).parent.resolve())!r})
from check import inputs
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analog_ui import show
show(dict(processed=saod2_prepare_structures(inputs(),'s','y')), 'panel')
""",default_timeout=120).run()
a.checkbox(key='panel').check().run()
a.radio(key='panel_mode').set_value('C–C → C=C').run()
def verify(n):
    assert not a.exception, a.exception
    data=next(x.value for x in a.dataframe if 'Δ (B − A)' in x.value)
    print('pairs',len(data))
    assert len(data)==n
verify(86)
ez=next(x.value for x in a.dataframe if 'Δ (Z − E)' in x.value)
print('E/Z',len(ez))
assert len(ez)==11
a.selectbox(key='panel_chain').select('линейная').run()
verify(31)
a.selectbox(key='panel_location').select('концевая').run()
verify(14)
print("PASS")
