from pathlib import Path
import os,shutil
from streamlit.testing.v1 import AppTest
root=Path.cwd();out=root/'publication_readiness/verification/saod_audit_b0dda14';rt=out/'ui_runtime';rt.mkdir(exist_ok=True)
for name in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):
 if (root/name).exists():shutil.copy2(root/name,rt/name)
for name in ('locales','assets','help'):
 if (root/name).exists():shutil.copytree(root/name,rt/name,dirs_exist_ok=True)
os.chdir(rt)
app=root/'qspr_app.py';inputfile=out/'input_153.xlsx'
source='''import io,streamlit as st\nclass Upload(io.BytesIO):\n def __init__(self,data): super().__init__(data);self.name="153.xlsx";self.size=len(data)\nst.file_uploader=lambda *args,**kwargs: Upload(open(%r,"rb").read())\nexec(compile(open(%r,encoding="utf-8-sig").read(),%r,"exec"))\n'''%(str(inputfile),str(app),str(app))
a=AppTest.from_string(source,default_timeout=240).run()
print('tree',str(a)[:5000],flush=True)
print('initial exceptions',[x.message for x in a.exception],flush=True)
print('initial errors',[x.value for x in a.error],'warnings',[x.value for x in a.warning],'buttons',[x.label for x in a.button],flush=True)
print('selects',[(x.key,x.value) for x in a.selectbox if 'SMILES' in str(x.value) or 'Bp exp' in str(x.value)],flush=True)
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=240)
print('post_qc exceptions',[x.message for x in a.exception],flush=True)
print('run_buttons',[(x.key,x.label) for x in a.button if 'Запустить' in x.label and 'SAOD' in x.label],flush=True)
[x for x in a.button if 'Запустить' in x.label and 'SAOD' in x.label][0].click().run(timeout=240)
print('after_run exceptions',[x.message for x in a.exception],flush=True)
print('errors',[x.value for x in a.error],flush=True)
print('warnings',[x.value for x in a.warning],flush=True)
result=a.session_state.filtered_state.get('saod2_result',{}); print('result status',result.get('status'),'errors',result.get('errors'),'warnings',result.get('warnings'),'grouped',result.get('grouped'),flush=True)
for k in ('processed','suspicion','analysis_inclusion_table'):
 v=result.get(k);print(k,'shape',getattr(v,'shape',None),flush=True)
print('buttons',[x.label for x in a.button if 'SAOD' in x.label or 'Скачать' in x.label][-25:],flush=True)

import pandas as pd
from modules.saod2_core import saod_status_code
p=result.get('processed',pd.DataFrame());sus=result.get('suspicion',pd.DataFrame())
print('processed_Name_present', 'Name' in p, 'name_filled',int(p['name'].fillna('').astype(str).str.strip().ne('').sum()) if 'name' in p else None,'source_Name_filled',int(p['Name'].fillna('').astype(str).str.strip().ne('').sum()) if 'Name' in p else None,flush=True)
if not sus.empty:
 expected=sus.final_status.map(saod_status_code); actual=sus.final_status_code.fillna('');bad=sus[expected.ne(actual)]
 print('ui_status_mismatches',len(bad),'samples',bad[['record_id','canonical_smiles','final_status','final_status_code']].head(10).to_dict('records'),flush=True)
 print('ui_suspicion_names_filled',int(sus['name'].fillna('').astype(str).str.strip().ne('').sum()),flush=True)
