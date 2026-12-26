from pathlib import Path
import os,shutil
from streamlit.testing.v1 import AppTest
root=Path.cwd();out=root/'publication_readiness/verification/saod_fix_9222d12';rt=out/'ui_runtime';rt.mkdir(exist_ok=True)
for name in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):
 if (root/name).exists():shutil.copy2(root/name,rt/name)
for name in ('locales','assets','help'):
 if (root/name).exists():shutil.copytree(root/name,rt/name,dirs_exist_ok=True)
os.chdir(rt)
app=root/'qspr_app.py';inputfile=out/'input_context10.xlsx'
source='''import io,streamlit as st\nclass Upload(io.BytesIO):\n def __init__(self,data): super().__init__(data);self.name="153.xlsx";self.size=len(data)\nst.file_uploader=lambda *args,**kwargs: Upload(open(%r,"rb").read())\nexec(compile(open(%r,encoding="utf-8-sig").read(),%r,"exec"))\n'''%(str(inputfile),str(app),str(app))
a=AppTest.from_string(source,default_timeout=240).run()
print('initial exceptions',[x.message for x in a.exception],flush=True)
print('initial errors',[x.value for x in a.error],'warnings',[x.value for x in a.warning],'buttons',[x.label for x in a.button],flush=True)
print('selects',[(x.key,x.value) for x in a.selectbox if 'SMILES' in str(x.value) or 'Bp exp' in str(x.value)],flush=True)
[x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=240)
print('post_qc exceptions',[x.message for x in a.exception],flush=True)
print('group_checkbox',[(x.key,x.value,x.disabled) for x in a.checkbox if x.key=='saod2_group_separately'],flush=True)
a.checkbox(key='saod2_group_separately').check().run(timeout=240)
print('group_enabled',a.checkbox(key='saod2_group_separately').value,flush=True)
print('run_buttons',[(x.key,x.label) for x in a.button if 'Запустить' in x.label and 'SAOD' in x.label],flush=True)
[x for x in a.button if 'Запустить' in x.label and 'SAOD' in x.label][0].click().run(timeout=240)
print('after_run exceptions',[x.message for x in a.exception],flush=True)
print('errors',[x.value for x in a.error],flush=True)
print('warnings',[x.value for x in a.warning],flush=True)
result=a.session_state.filtered_state.get('saod2_result',{}); print('result status',result.get('status'),'errors',result.get('errors'),'warnings',result.get('warnings'),'grouped',result.get('grouped'),flush=True)
for k in ('processed','suspicion','analysis_inclusion_table'):
 v=result.get(k);print(k,'shape',getattr(v,'shape',None),flush=True)
print('buttons',[x.label for x in a.button if 'SAOD' in x.label or 'Скачать' in x.label][-25:],flush=True)

if result.get('grouped'):
 groups=result.get('grouped_results',{})
 print('group_count',len(groups),'groups',[(str(k),v.get('status'),len(v.get('processed',[])),len(v.get('series_memberships',[]))) for k,v in groups.items()],flush=True)

assert not a.exception, [x.message for x in a.exception]
assert result.get('grouped')
assert len(result['grouped_results']) == 2
assert sum(len(v['processed']) for v in result['grouped_results'].values()) == 10
print('GROUPED UI ASSERTIONS PASSED', flush=True)
