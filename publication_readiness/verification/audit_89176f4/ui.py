from pathlib import Path
from streamlit.testing.v1 import AppTest
import shutil,os
root=Path.cwd()
os.chdir(Path(__file__).resolve().parent)
for file in ["descriptor_lists.json","descriptor_meanings.json","model_encyclopedia.json"]:
 shutil.copy(root/file,file)
for folder in ["locales","assets","prognostic_models"]:
 shutil.copytree(root/folder,folder,dirs_exist_ok=True)
shutil.copy(root/"model_analysis_package.pkl","prognostic_models/model_prognostic_linear.pkl")
a=AppTest.from_file(str(root/"qspr_app.py"),default_timeout=95)
def show():
 a.run()
 print('exceptions',[x.message for x in a.exception],'errors',[x.value for x in a.error])
 for kind in ['radio','selectbox','button','text_input','text_area']:
  print(kind,[(x.key,x.label[:50],getattr(x,'options',[])[:4]) for x in a.get(kind)][:12])
show()
a.radio[0].set_value('prediction')
show()
a.radio(key='prediction_page_scenario').set_value('capability_search')
show()
a.text_area(key='prediction_capability_smiles').set_value('CCCC')
a.button(key='prediction_capability_run').click()
show()

def report(label):
 print(label,[(len(d.value),d.value.iloc[:,:3].to_dict()) for d in a.dataframe], [x.value for x in a.error])
report('SEARCH')
a.button(key='prediction_capability_launch_prediction').click()
show()
report('AFTER')
a.button(key='prediction_capability_run').click()
show()
report('REPEAT')
a.text_area(key='prediction_capability_smiles').set_value('bad_smiles')
a.button(key='prediction_capability_run').click()
show()
report('INVALID')
