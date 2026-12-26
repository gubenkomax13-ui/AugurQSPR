from pathlib import Path
import os,pandas as pd
root=Path(__file__).resolve().parent;os.chdir(root/'runtime')
from modules.qspr_core import qspr_build_descriptor_matrix_from_sources
D=pd.read_csv('../../browser_real_1a59791/alkanes.csv',sep=';',encoding='utf-8-sig');s=pd.read_csv(root/'IR_svd.csv')
try:
 qspr_build_descriptor_matrix_from_sources(current_df=D,target_col='Bp exp',use_molecular=False,use_spectral=True,spectral_desc_df=s,smiles_col='SMILES')
 print('unexpected success')
except Exception as e: print(type(e).__name__,str(e))
