import joblib
from streamlit.testing.v1 import AppTest
from pathlib import Path
import tempfile,os
root=Path.cwd()
with tempfile.TemporaryDirectory() as tmp:
 os.chdir(tmp)
 app=AppTest.from_string(f"""
import joblib
from modules import prognostic_model_core as p
p.qspr_prog_load_saved_package_to_session(joblib.load({str(root/'model_analysis_package.pkl')!r}))
p.qspr_show_prediction_capability_tool()
""",default_timeout=60).run()
 app.text_area[0].set_value("CCCC")
 app.button(key="prediction_capability_run").click().run()
 print('errors',list(app.exception),[e.value for e in app.error])
 print('table',[d.value.to_dict('records') for d in app.dataframe])
 print('buttons',[(b.key,b.label) for b in app.button],'info',[i.value for i in app.info])
 app.button(key="prediction_capability_launch_prediction").click().run()
 assert not app.error and not app.exception
 result=app.dataframe[1].value
 print('session prediction',result.to_dict())
 assert abs(result['Прогноз_Bp exp'].iloc[0]-5.14490792289)<1e-7
 os.chdir(root)
