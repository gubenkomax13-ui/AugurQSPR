from pathlib import Path
from streamlit.testing.v1 import AppTest
import shutil,os
root=Path.cwd()
os.chdir(Path(__file__).resolve().parent)
for file in ["descriptor_lists.json","descriptor_meanings.json","model_encyclopedia.json"]:
 shutil.copy(root/file,file)
for folder in ["locales","assets","prognostic_models"]:
 shutil.copytree(root/folder,folder,dirs_exist_ok=True)
a=AppTest.from_file(str(root/"qspr_app.py"),default_timeout=95)
def show():
 a.run()
 print('exceptions',[x.message for x in a.exception],'errors',[x.value for x in a.error])
 for kind in ['radio','selectbox','button','text_input','text_area']:
  print(kind,[(x.key,x.label[:50],getattr(x,'options',[])[:4]) for x in a.get(kind)][:12])
show()
a.radio[0].set_value('prediction')
show()
a.button(key='load_selected_available_prognostic_model').click()
show()
print('warnings',[x.value for x in a.warning][:4])
a.selectbox(key='available_prognostic_model_select').set_value(2)
show()
a.button(key='load_selected_available_prognostic_model').click()
show()
print('warnings',[x.value for x in a.warning][:4])

a.radio(key='prediction_page_scenario').set_value('capability_search')
show()
a.text_area(key='prediction_capability_smiles').set_value('CCO')
a.button(key='prediction_capability_run').click()
show()
print('RESULT', [x.value.to_string()[:1200] for x in a.dataframe])
if a.button:
 for b in a.button:
  if b.key=='prediction_capability_launch_prediction':
   b.click()
   show()
   print('AFTER',len(a.dataframe),[x.value for x in a.warning])
