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
  rows.append({'row_index':pos,'row_position':pos,'record_id':rid,'compound_id':rid,'name':'','input_smiles':smi,'canonical_smiles':smi,'inchikey':'K'+str(pos),spectrum_type+'_SVD_1':pos+1.0})
 return pd.DataFrame(rows), {'total_compounds':4,'used_spectra':[],'used_phases':{},'spectrum_selection_reasons':{}}
spectra_core.spectral_build_descriptors_for_dataset=fake_spectrum
with open(%r,encoding='utf-8-sig') as f: code=f.read()
exec(compile(code,%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
a=AppTest.from_string(source,default_timeout=180).run()
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=180)
a.radio(key='descriptor_mode_radio_v2').set_value('rdkit_fast').run(timeout=180)
a.checkbox(key='use_spectral_descriptors_source').check().run(timeout=180)
for key in ('ir_ready_desc_use_grid','ir_ready_desc_use_binary','ir_ready_desc_use_bands'):
 a.session_state[key]=False
a.session_state['ir_ready_desc_use_svd']=True
a.session_state['spectral_descriptor_type']='IR'
a.run(timeout=180)
[x for x in a.button if 'Рассчитать выбранные дескрипторы' in x.label][0].click().run(timeout=180)
error=a.session_state.filtered_state.get('descriptor_comparison_build_error','')
print('diagnostic',error,flush=True)
assert 'SVD-компоненты' in error and 'GRID, BIN или BAND' in error
assert 'пересечения' not in error
assert not a.exception
assert not a.session_state.filtered_state.get('desc_calculated',False)
