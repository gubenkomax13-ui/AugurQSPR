from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path.cwd()
import os, shutil, tempfile
sandbox=tempfile.TemporaryDirectory(prefix='augur_coverage_', ignore_cleanup_errors=True)
os.chdir(sandbox.name)
for name in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):
 shutil.copy(root/name,name)
for name in ('locales','assets'):
 shutil.copytree(root/name,name)
source="""
import io,streamlit as st,pandas as pd
from modules import spectra_core
class Upload(io.BytesIO):
 def __init__(self,data): super().__init__(data); self.name='cases.csv'; self.size=len(data)
st.file_uploader=lambda *args,**kwargs: Upload(b'SMILES;y\\nCC;10\\nCO;20\\nCCC;30\\nCCCC;40\\n')
def fake_spectrum(input_df,smiles_col,spectrum_type,**kwargs):
 positions=[0,2] if spectrum_type=='IR' else [1,2]
 rows=[]
 for pos in positions:
  row=input_df.iloc[pos]; rid=row['record_id']; smi=row[smiles_col]
  rows.append({'row_index':pos,'row_position':pos,'record_id':rid,'compound_id':rid,'name':'','input_smiles':smi,'canonical_smiles':smi,'inchikey':'K'+str(pos),spectrum_type+'_GRID_550':pos+1.0})
 return pd.DataFrame(rows), {'total_compounds':4,'used_spectra':[],'used_phases':{},'spectrum_selection_reasons':{}}
spectra_core.spectral_build_descriptors_for_dataset=fake_spectrum
with open(%r,encoding='utf-8-sig') as f: code=f.read()
exec(compile(code,%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
a=AppTest.from_string(source,default_timeout=180).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=180)
a.radio(key='descriptor_mode_radio_v2').set_value('rdkit_fast').run(timeout=180)
a.checkbox(key='use_spectral_descriptors_source').check().run(timeout=180)
a.session_state['spectral_descriptor_type']='IR + Mass'
[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=180)
print('exceptions',[e.message for e in a.exception]);print('errors',[e.value for e in a.error]);print('snapshot',a.session_state.filtered_state.get('descriptor_comparison'));print('select',[(s.key,s.options) for s in a.selectbox if s.key=='descriptor_comparison_choice'])
a.run(timeout=180)
print('after rerun errors',[e.value for e in a.error]);print('select2',[(s.key,s.options) for s in a.selectbox if s.key=='descriptor_comparison_choice']);print('exceptions',[e.message for e in a.exception])
assert not a.exception
assert a.selectbox(key='descriptor_comparison_choice').options[-1].endswith('— 1')

print('before',a.session_state.filtered_state.get('descriptor_mode_radio_v2'),flush=True)
a.selectbox(key='descriptor_comparison_choice').set_value(2).run(timeout=180)
a.button(key='apply_descriptor_comparison').click().run(timeout=180)
print('disabled',a.session_state.filtered_state.get('descriptor_mode_radio_v2'),a.session_state['use_molecular_descriptors_source'],flush=True)
a.checkbox(key='use_molecular_descriptors_source').check().run(timeout=180)
print('restored',a.session_state.filtered_state.get('descriptor_mode_radio_v2'),flush=True)
assert a.session_state['descriptor_mode_radio_v2']=='rdkit_fast'

[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=180)
names=a.session_state['descriptor_bundle']['desc_names']
print('after rebuild mode',a.session_state['descriptor_mode_radio_v2'],'mordred',sum('Mordred::' in x for x in names),flush=True)
assert not any('Mordred::' in x for x in names)

# The automatic rerun must leave the comparison and model page usable.
assert not a.exception
assert a.selectbox(key='descriptor_comparison_choice').options
assert any('Источник дескрипторов' in h.value for h in a.header)

a.radio(key='descriptor_mode_radio_v2').set_value('mordred').run(timeout=180)
assert a.session_state['desc_calculated']
assert any('Текущая матрица по-прежнему' in w.value for w in a.warning)
assert not any('Mordred::' in x for x in a.session_state['descriptor_bundle']['desc_names'])
print('mode change warns that the previous matrix remains active',flush=True)
