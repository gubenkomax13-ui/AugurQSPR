import ast, unittest
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.dummy import DummyRegressor
from modules import qspr_core as c, data_quality_core
from streamlit.testing.v1 import AppTest

class DefectTests(unittest.TestCase):
 def test_join_leak(self):
  tree=ast.parse(Path('qspr_app.py').read_text(encoding='utf-8-sig'))
  tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('qspr_make_xtb_bundle_from_dataframe','_qspr_descriptor_table_row_positions','qspr_append_xtb_to_bundle')]
  scope={'pd':pd,'np':np,'qspr_core':c,'data_quality_core':data_quality_core,'t':lambda k,**kw:k};exec(compile(tree,'qspr_app.py','exec'),scope)
  data=pd.DataFrame({'SMILES':['CCO','CC'],'RDKit::MolWt':[11.,22.]})
  base=c.qspr_calculate_molecular_descriptors(data,'SMILES','RDKit::MolWt',mode='rdkit_fast',allowed_rdkit_names=['MolWt'])
  xtb,_=c.qspr_calc_xtb_descriptors_dataframe(data,'SMILES','RDKit::MolWt')
  with self.assertRaisesRegex(ValueError,'conflicts'):scope['qspr_append_xtb_to_bundle'](base,xtb,'RDKit::MolWt')
 def consensus(self,values):
  models={str(i):(DummyRegressor(strategy='constant',constant=v).fit([[0],[1]],[0,1]),None) for i,v in enumerate(values)}
  return c.qspr_consensus_predictions(models,[[0]]).iloc[0]
 def test_cons_spread(self):
  for f in (1e-180,1e160): self.assertAlmostEqual(self.consensus([f,3*f]).Consensus_std/f,2**.5)
 def test_cons_mean(self): self.assertEqual(self.consensus([1e308,1e308]).Consensus_mean,1e308)
 def test_pearson(self):
  for f in (1e-180,1e160): self.assertAlmostEqual(c.qspr_metrics(np.arange(5)*f,(np.arange(5)+1)*f)['Pearson_r'],1.)
 def test_target_sd(self):
  for f in (1e-180,1e160): self.assertAlmostEqual(c.qspr_metrics(np.arange(5)*f,(np.arange(5)+1)*f)['target_sd']/f,np.std(np.arange(5),ddof=1))
 def test_residual(self):
  y=np.array([1e308,0,0,0,0]);r=c.qspr_metrics(y,-y)
  self.assertAlmostEqual(r['MAE']/1e308,.4);self.assertAlmostEqual(r['RMSE']/1e308,2/np.sqrt(5))
 def test_table_shape(self):
  with self.assertRaises(ValueError):c.qspr_prediction_table(np.arange(4).reshape(2,2),np.arange(4))
 def test_upload_and_ui(self):
  root=Path.cwd();source="""
import io,streamlit as st
class Upload(io.BytesIO):
 def __init__(self,data): super().__init__(data);self.name='data.csv';self.size=len(data)
st.file_uploader=lambda *args,**kwargs: Upload(st.session_state.get('contents',b'SMILES;y\\nCC;10\\n'))
exec(compile(open(%r,encoding='utf-8-sig').read(),%r,'exec'))
"""%(str(root/'qspr_app.py'),str(root/'qspr_app.py'))
  a=AppTest.from_string(source,default_timeout=120);a.session_state['contents']=b'SMILES;y\nCC;10\n';a.run()
  self.assertEqual(a.session_state['data']['SMILES'].iloc[0],'CC')
  a.session_state['contents']=b'SMILES;y\nCO;20\n';a.run()
  self.assertEqual(a.session_state['data']['SMILES'].iloc[0],'CO')
  a.button(key=None) if False else None
  [x for x in a.button if 'Применить QC' in x.label][0].click().run(timeout=120)
  self.assertEqual([e.message for e in a.exception],[])
if __name__=='__main__':unittest.main()
