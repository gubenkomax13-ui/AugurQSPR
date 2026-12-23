from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path.cwd()
source="""
import io,streamlit as st
class Upload(io.BytesIO):
 def __init__(self,data): super().__init__(data);self.name='cases.csv';self.size=len(data)
st.file_uploader=lambda *args,**kwargs: Upload(b'SMILES;y\\nCC;10\\nCO;20\\nCCC;30\\nCCCC;40\\n')
with open(%r,encoding='utf-8-sig') as f: code=f.read()
exec(compile(code,%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
a=AppTest.from_string(source,default_timeout=120).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=120)
for typ in ['radio','selectbox','checkbox','button']:
 print(typ,[(x.key,x.label,getattr(x,'options',None)) for x in a.get(typ) if any(z in str(x.key)+' '+x.label for z in ['spectr','Spectr','спектр','дескриптор','mode_radio','descriptor'])][:30])
