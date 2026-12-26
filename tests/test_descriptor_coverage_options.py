import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from modules.descriptor_coverage_options import compare_source_combinations, spectral_available_positions

class CoverageOptionsTests(unittest.TestCase):
 def test_combinations_and_missing_target(self):
  d=pd.DataFrame({'SMILES':['CC','CO','CCC','C'],'y':[1,2,3,np.nan]})
  cases=compare_source_combinations(d,'y','SMILES',{'molecular':{0,1,2,3},'IR':{0,2,3},'Mass':{1,2,3}})
  got={x['sources']:x['positions'] for x in cases}
  self.assertEqual(len(cases),7)
  self.assertEqual(got[('molecular',)],[0,1,2])
  self.assertEqual(got[('molecular','IR')],[0,2])
  self.assertEqual(got[('molecular','Mass')],[1,2])
  self.assertEqual(got[('molecular','IR','Mass')],[2])
  self.assertEqual(compare_source_combinations(d,'y','SMILES',{'IR':set()})[0]['count'],0)
 def test_real_spectrum_columns_and_empty_rows(self):
  f=pd.DataFrame({'IR_row_index':[1,2,3], 'IR_GRID_550':[0.2,np.nan,np.inf], 'IR_SVD_1':[1.,4.,5.]})
  self.assertEqual(spectral_available_positions(f,[2,4,6]),{2})
 def test_coverage_preserves_source_index(self):
  import ast
  path=Path('qspr_app.py')
  tree=ast.parse(path.read_text(encoding='utf-8-sig'))
  tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='qspr_build_descriptor_coverage_table']
  scope={'pd':pd,'np':np,'t':lambda key,**kw:key}
  exec(compile(tree,str(path),'exec'),scope)
  data=pd.DataFrame({'SMILES':['CC','CO'],'y':[1.,2.],'source_index':['a','b']},index=[100,101])
  report=scope['qspr_build_descriptor_coverage_table'](data,'y','SMILES',{'IR':True},{'IR':{0}},[0])
  self.assertEqual(report.source_index.tolist(),['a','b'])
  self.assertEqual(report['IR'].tolist(),['descriptor_coverage.status_ok','descriptor_coverage.status_missing'])
 def test_exploratory_only_svd_is_distinguished_from_training_features(self):
  from modules.descriptor_coverage_options import exploratory_only_spectral_sources
  f=pd.DataFrame({'IR_SVD_1@closed_v1':[.1,.2], 'Mass_SVD_1':[.3,.4], 'Mass_GRID_1':[1.,2.]})
  self.assertEqual(exploratory_only_spectral_sources(f),['IR'])
  f['IR_GRID_1']=[np.nan,np.inf]
  self.assertEqual(exploratory_only_spectral_sources(f),['IR'])
  f.loc[0,'IR_GRID_1']=0.0
  self.assertEqual(exploratory_only_spectral_sources(f),[])
  self.assertEqual(exploratory_only_spectral_sources(pd.DataFrame({'IR_SVD_1':[np.nan]})),[])
 def test_lengths(self):
  with self.assertRaises(ValueError):spectral_available_positions(pd.DataFrame({'IR_GRID_550':[1.,2.]}),[1])
class CoverageEndToEndTests(unittest.TestCase):
 def test_calculate_compare_and_rebuild(self):
  import subprocess,sys,os
  env=os.environ.copy()
  env['MPLBACKEND']='Agg'
  env['PYTHONIOENCODING']='utf-8'
  env['PYTHONPATH']=str(Path.cwd())
  result=subprocess.run([sys.executable,'-B','tests/fixtures/coverage_select_rebuild.py'],env=env,capture_output=True,text=True,encoding='utf8',timeout=240)
  self.assertEqual(result.returncode,0,result.stdout[-3000:]+result.stderr[-3000:])
  self.assertIn('rebuilt [1, 2] [20.0, 30.0]',result.stdout)

class DescriptorModePersistenceTests(unittest.TestCase):
 def test_spectral_only_toggle_preserves_molecular_mode(self):
  import subprocess,sys,os
  env=os.environ.copy()
  env.update({'MPLBACKEND':'Agg','PYTHONIOENCODING':'utf-8','PYTHONPATH':str(Path.cwd())})
  result=subprocess.run([sys.executable,'-B','tests/fixtures/descriptor_mode_toggle.py'],env=env,capture_output=True,text=True,encoding='utf8',timeout=240)
  self.assertEqual(result.returncode,0,result.stdout[-3000:]+result.stderr[-3000:])
  self.assertIn('restored rdkit_fast',result.stdout)
  self.assertIn('after rebuild mode rdkit_fast mordred 0',result.stdout)

class SvdOnlyDiagnosticTests(unittest.TestCase):
 def test_exploratory_svd_reports_actionable_reason(self):
  import subprocess,sys,os
  env=os.environ.copy()
  env.update({'MPLBACKEND':'Agg','PYTHONIOENCODING':'utf-8','PYTHONPATH':str(Path.cwd())})
  result=subprocess.run([sys.executable,'-B','tests/fixtures/svd_only_diagnostic.py'],env=env,capture_output=True,text=True,encoding='utf8',timeout=240)
  self.assertEqual(result.returncode,0,result.stdout[-3000:]+result.stderr[-3000:])
  self.assertIn('SVD-компоненты',result.stdout)

class CoverageInterfaceTests(unittest.TestCase):
 def test_choose_combination_and_apply(self):
  from streamlit.testing.v1 import AppTest
  root=Path.cwd()
  source="""
import io,streamlit as st
class Upload(io.BytesIO):
 def __init__(self,data): super().__init__(data);self.name='cases.csv';self.size=len(data)
st.file_uploader=lambda *args,**kwargs: Upload(b'SMILES;y\\nCC;10\\nCO;20\\nCCC;30\\nCCCC;40\\n')
with open(%r,encoding='utf-8-sig') as f: code=f.read()
exec(compile(code,%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
  a=AppTest.from_string(source,default_timeout=120).run()
  [x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=120)
  d=a.session_state['data'].copy()
  a.session_state['descriptor_comparison']={'data':d,'target':'y','smiles':'SMILES','signature':a.session_state['dataset_signature'],'sources':{'molecular':{0,1,2,3},'IR':{0,2},'Mass':{1,2}}}
  a.run(timeout=120)
  select=a.selectbox(key='descriptor_comparison_choice')
  self.assertEqual(len(select.options),7)
  self.assertIn('Молекулярные + IR + Mass — 1',select.options)
  select.set_value(6).run(timeout=120)
  a.button(key='apply_descriptor_comparison').click().run(timeout=120)
  self.assertFalse(a.exception)
  self.assertTrue(a.session_state['use_molecular_descriptors_source'])
  self.assertTrue(a.session_state['use_spectral_descriptors_source'])
  self.assertEqual(a.session_state['spectral_descriptor_type'],'IR + Mass')

if __name__=='__main__':unittest.main()
