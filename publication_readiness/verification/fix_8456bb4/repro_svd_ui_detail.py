from pathlib import Path
import os
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parent;rt=root/'runtime';os.chdir(rt)
p=rt/'qspr_app.py';f=Path('C:/codex/AugurQSPR/publication_readiness/verification/browser_real_1a59791/alkanes.csv')
source='''import io,streamlit as st\nclass Upload(io.BytesIO):\n def __init__(self,data): super().__init__(data);self.name="alkanes.csv";self.size=len(data)\nst.file_uploader=lambda *args,**kwargs: Upload(open(%r,"rb").read())\nexec(compile(open(%r,encoding="utf-8-sig").read(),%r,"exec"))\n'''%(str(f),str(p),str(p))
a=AppTest.from_string(source,default_timeout=180).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=180)
a.radio(key='descriptor_mode_radio_v2').set_value('rdkit_fast').run(timeout=180)
a.checkbox(key='use_spectral_descriptors_source').check().run(timeout=180)
for n in ('ir_ready_desc_use_grid','ir_ready_desc_use_binary','ir_ready_desc_use_bands'):
 a.session_state[n]=False
a.session_state['ir_ready_desc_use_svd']=True
a.session_state['spectral_descriptor_type']='IR'
a.run(timeout=180)
print('checkboxes',[(x.key,x.value) for x in a.checkbox if x.key and 'ir_ready_desc_use' in x.key],flush=True)
[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=180)
print('exceptions',[x.message for x in a.exception],flush=True)
print('comparison',a.session_state.filtered_state.get('descriptor_comparison',{}).get('sources'),flush=True)
print('options',a.selectbox(key='descriptor_comparison_choice').options,flush=True)
b=a.session_state.filtered_state.get('descriptor_bundle');print('bundle',len(b['valid_indices']) if b else None,[c for c in b['desc_names'] if '_SVD_' in c] if b else [],flush=True)

print('build_error',a.session_state.filtered_state.get('descriptor_comparison_build_error'),flush=True)
print('visible_errors',[x.value for x in a.error],flush=True)
print('visible_warnings',[x.value for x in a.warning],flush=True)
