from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path.cwd()
source="""
import io,streamlit as st
class Upload(io.BytesIO):
 def __init__(self,data): super().__init__(data); self.name='cases.csv'; self.size=len(data)
st.file_uploader=lambda *args,**kwargs: Upload(b'SMILES;y\\nCC;10\\nCO;20\\nCCC;30\\nCCCC;40\\n')
with open(%r,encoding='utf-8-sig') as f: code=f.read()
exec(compile(code,%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
a=AppTest.from_string(source,default_timeout=120).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=120)
print('post qc exceptions',[e.message for e in a.exception])
d=a.session_state['data'].copy();print('data',d.SMILES.tolist(),a.session_state['dataset_signature'])
a.session_state['descriptor_comparison']={'data':d,'target':'y','smiles':'SMILES','signature':a.session_state['dataset_signature'],'sources':{'molecular':{0,1,2,3},'IR':{0,2},'Mass':{1,2}}}
a.run(timeout=120)
print('exceptions',[e.message for e in a.exception])
sel=a.selectbox(key='descriptor_comparison_choice');print('options',sel.options)
sel.set_value(6).run(timeout=120)
print('selected',a.selectbox(key='descriptor_comparison_choice').value)
a.button(key='apply_descriptor_comparison').click().run(timeout=120)
print('applied',a.session_state['use_molecular_descriptors_source'],a.session_state['use_quantum_descriptors_source'],a.session_state['use_spectral_descriptors_source'],a.session_state['spectral_descriptor_type']);print('exceptions',[e.message for e in a.exception])
assert not a.exception
assert a.session_state['use_molecular_descriptors_source'] and a.session_state['spectral_descriptor_type']=='IR + Mass'

