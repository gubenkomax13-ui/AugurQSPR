from streamlit.testing.v1 import AppTest
from pathlib import Path
import os
root=Path.cwd(); os.environ['PYTHONIOENCODING']='utf-8'
source='''
import io, streamlit as st
class Upload(io.BytesIO):
 def __init__(self, data):
  super().__init__(data); self.name="data.csv"; self.size=len(data)
def fake(*args, **kwargs): return Upload(st.session_state.get("contents", b"SMILES;y\\nCC;10\\n"))
st.file_uploader=fake
exec(compile(open(r"%s",encoding="utf-8-sig").read(),r"%s","exec"))
'''%(root/'qspr_app.py',root/'qspr_app.py')
a=AppTest.from_string(source,default_timeout=90)
a.session_state['contents']=b'SMILES;y\nCC;10\n'
a.run(); print('FIRST',a.session_state['data'].to_dict(), 'errors',[e.message for e in a.exception])
a.session_state['contents']=b'SMILES;y\nCO;20\n'
a.run(); print('SECOND',a.session_state['data'].to_dict(),'errors',[e.message for e in a.exception])
