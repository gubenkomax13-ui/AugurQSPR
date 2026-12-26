import os,sys,json
from pathlib import Path
import pandas as pd
os.chdir(Path(__file__).parent/'runtime')
from modules import qspr_core
D=pd.read_csv('C:/codex/AugurQSPR/publication_readiness/verification/browser_real_1a59791/alkanes.csv',sep=';',encoding='utf-8-sig')
L=qspr_core.qspr_load_descriptor_lists('descriptor_lists.json')
for mode in ('mordred_padel_unique','max_coverage'):
 b=qspr_core.qspr_calculate_molecular_descriptors(D,smiles_col='SMILES',target_col='Bp exp',mode=mode,desc_lists=L)
 print(mode,'mode_report',json.dumps(b['report'],default=str,ensure_ascii=False),flush=True)
