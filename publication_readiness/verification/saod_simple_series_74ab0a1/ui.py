from pathlib import Path
import tempfile,shutil,os
import pandas as pd
from streamlit.testing.v1 import AppTest
root=Path.cwd();df=pd.read_csv(root/'publication_readiness/verification/saod_simple_series_74ab0a1/independent.csv')
with tempfile.TemporaryDirectory() as tmp:
 for folder in ('assets','locales','help'):shutil.copytree(root/folder,Path(tmp)/folder)
 for file in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):shutil.copy2(root/file,tmp)
 df[['smiles','value']].to_excel(Path(tmp)/'test.xlsx',index=False);os.chdir(tmp)
 try:
  app=str(root/'qspr_app.py');src=f"""import io,streamlit as st
class Upload(io.BytesIO):
 name='test.xlsx'
 size=len(open(name,'rb').read())
st.file_uploader=lambda *a,**kw: Upload(open('test.xlsx','rb').read())
exec(compile(open({app!r},encoding='utf-8-sig').read(),{app!r},'exec'))
"""
  a=AppTest.from_string(src,default_timeout=120).run();assert not a.exception,[e.message for e in a.exception]
  next(b for b in a.button if 'Применить QC' in b.label).click().run();assert not a.exception,[e.message for e in a.exception]
  a.selectbox(key='saod2_property_col').select('value').run();a.button(key='run_saod2').click().run(timeout=120);assert not a.exception,[e.message for e in a.exception]
  r=a.session_state['saod2_result'];m=r['series_memberships'];n=m[(m.series_source=='graph_profile') & (m.series_domain=='nitrile')];assert len(n)==5
  assert r['algorithm_version']=='3.8'; assert r['own_series_details'].loo_training_score.notna().any()
  a.checkbox(key='saod_steps_experiment').check().run(timeout=120);assert not a.exception,[e.message for e in a.exception]
  print('PASS',r['status'],'nitrile profile members',len(n),'version',r['algorithm_version'],'LOO rendered',len(a.dataframe))
 finally:os.chdir(root)
