from pathlib import Path
import os,sys,json,hashlib
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parent
runtime=root/'runtime';os.chdir(runtime)
mode=sys.argv[1]
app=runtime/'qspr_app.py';inputfile=Path('C:/codex/AugurQSPR/publication_readiness/verification/browser_real_1a59791/alkanes.csv')
source='''import io,streamlit as st\nclass Upload(io.BytesIO):\n def __init__(self,data): super().__init__(data);self.name="alkanes.csv";self.size=len(data)\nst.file_uploader=lambda *args,**kwargs: Upload(open(%r,"rb").read())\nexec(compile(open(%r,encoding="utf-8-sig").read(),%r,"exec"))\n'''%(str(inputfile),str(app),str(app))
a=AppTest.from_string(source,default_timeout=240).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=240)
a.radio(key='descriptor_mode_radio_v2').set_value(mode).run(timeout=240)
a.checkbox(key='use_spectral_descriptors_source').check().run(timeout=240)
a.session_state['spectral_descriptor_type']='IR + Mass'
def snapshot(label):
 print(label,'mode=',a.session_state.filtered_state.get('descriptor_mode_radio_v2'),'molecular=',a.session_state.filtered_state.get('use_molecular_descriptors_source'),'exceptions=',[e.message for e in a.exception],'errors=',[e.value for e in a.error],'warnings=',[e.value for e in a.warning],flush=True)
 b=a.session_state.filtered_state.get('descriptor_bundle')
 if isinstance(b,dict):
  names=b['desc_names'];print(label,'rows',b['valid_indices'],'n',len(names),'families', {x:sum(x.lower() in str(c).lower() for c in names) for x in ('RDKit::','Mordred::','PaDEL','IR_GRID','Mass_GRID')},'report',str(b.get('report'))[:1800],flush=True)
snapshot('before')
[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=240)
snapshot('after_first')
if not a.selectbox(key='descriptor_comparison_choice').options:raise RuntimeError('no variants')
print('options',a.selectbox(key='descriptor_comparison_choice').options,flush=True)
a.selectbox(key='descriptor_comparison_choice').set_value(2).run(timeout=240)
a.button(key='apply_descriptor_comparison').click().run(timeout=240)
snapshot('spectral_only')
a.checkbox(key='use_molecular_descriptors_source').check().run(timeout=240)
snapshot('restored')
assert a.session_state['descriptor_mode_radio_v2']==mode
[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=240)
snapshot('after_rebuild')
assert a.session_state['descriptor_mode_radio_v2']==mode
assert not a.exception
