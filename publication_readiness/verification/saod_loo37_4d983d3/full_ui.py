from pathlib import Path
import tempfile,shutil,os,json
import pandas as pd
from streamlit.testing.v1 import AppTest
root=Path.cwd();m=json.loads((root/'publication_readiness/verification/saod_multi_loo_88552fd/manifest.json').read_text(encoding='utf8'))['panels']['amine'];df=pd.read_csv(root/'publication_readiness/benchmark_rc1/inputs/FreeSolv.csv').iloc[m['positions']].copy();df['record_id']=[f"FreeSolv_{i:05}" for i in m['positions']];df.loc[df.record_id.eq(m['targets'][0]),'expt']+=2*m['iqr'];df.loc[df.record_id.eq(m['targets'][1]),'expt']-=2*m['iqr']
with tempfile.TemporaryDirectory() as tmp:
 for folder in ('assets','locales','help'):shutil.copytree(root/folder,Path(tmp)/folder)
 for file in ('descriptor_lists.json','descriptor_meanings.json','model_encyclopedia.json'):shutil.copy2(root/file,tmp)
 df[['smiles','expt','record_id']].to_excel(Path(tmp)/'test.xlsx',index=False);os.chdir(tmp)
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
  a.selectbox(key='saod2_property_col').select('expt').run();a.button(key='run_saod2').click().run(timeout=120);assert not a.exception,[e.message for e in a.exception]
  r=a.session_state['saod2_result'];print('status',r['status'],'codes',r['suspicion'].final_status_code.value_counts().to_dict());assert not r['suspicion'].final_status_code.isin(['SERIES_STEP_REVIEW','REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW']).any()
  a.checkbox(key='saod_steps_experiment').check().run(timeout=120);assert not a.exception,[e.message for e in a.exception]
  tables=[x.value for x in a.dataframe if 'Исследовательская оценка LOO' in x.value.columns];assert tables
  selected=tables[0];print('candidates',len(selected),'ids',selected['ID записей'].tolist());assert set(m['targets']) <= set(selected['ID записей'])
  a.number_input(key='saod_steps_threshold').set_value(1000.0).run(timeout=120);assert not a.exception,[e.message for e in a.exception]
  assert any('Точек для ручной проверки: 0' in x.value for x in a.markdown)
  assert not a.session_state['saod2_result']['suspicion'].final_status_code.isin(['SERIES_STEP_REVIEW','REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW']).any()
  print('FULL UI THRESHOLD AND STATUS PASS')
 finally:os.chdir(root)
