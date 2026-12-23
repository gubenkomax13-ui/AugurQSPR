from pathlib import Path
import tempfile,os,joblib
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest
root=Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
 os.chdir(tmp)
 folder=Path('prognostic_models')
 folder.mkdir()
 for name,values in [('A',[2.,5.]),('B',[20.,50.])]:
  model=LinearRegression().fit([[0.],[1.]],values)
  joblib.dump(dict(model=model,scaler=None,model_name='LinearRegression_'+name,descriptor_source='molecular_calculated',target_col='y',desc_names=['NumHDonors']),folder/f'model_prognostic_{name}.pkl')
 app=AppTest.from_string("""
from modules import prognostic_model_core as p
p.st.session_state.prediction_uncertainty_enabled=False
p.qspr_show_prediction_capability_tool()
""",default_timeout=80).run()
 app.text_area[0].set_value('CCO')
 app.button(key='prediction_capability_run').click().run()
 print('options',app.selectbox[0].options)
 for name in ['A','B','B','A']:
  app.run()
  key='1::'+str((folder/f'model_prognostic_{name}.pkl').resolve())
  app.selectbox[0].set_value(key).run()
  print('selected',name,app.selectbox[0].value,app.selectbox[0].options)
  app.button(key='prediction_capability_launch_prediction').click().run()
  print('result',name,app.dataframe[-1].value.filter(regex='Прогноз').to_dict(),[x.value for x in app.error])
 os.chdir(root)
