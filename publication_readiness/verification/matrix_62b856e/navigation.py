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
for lang in ['en','kk','ru']:
 a.selectbox(key='lang_selector').set_value(lang)
 a.run()
 print('LANG',lang,a.selectbox(key='lang_selector').value,[e.message for e in a.exception])
 for mode in ['qspr','prediction']:
  a.radio(key='main_app_mode_code').set_value(mode).run()
  print('MODE',mode,[e.message for e in a.exception],[e.value for e in a.error])
