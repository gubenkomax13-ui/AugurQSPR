from pathlib import Path
import os,pandas as pd
root=Path(__file__).resolve().parent;os.chdir(root/'runtime')
from modules.spectra_core import spectral_build_descriptors_for_dataset
from modules.descriptor_coverage_options import spectral_available_positions,compare_source_combinations
D=pd.read_csv('../../browser_real_1a59791/alkanes.csv',sep=';',encoding='utf-8-sig')
for source in ('IR','Mass'):
 frame,report=spectral_build_descriptors_for_dataset(D,'SMILES',spectrum_type=source,wn_min=1 if source=='Mass' else 550,wn_max=300 if source=='Mass' else 3798,step=1 if source=='Mass' else 4,use_grid=False,use_binary_fp=False,use_binned_numeric=False,use_svd=True,svd_components=2,spectrum_phase_mode='only_gas',allowed_phases=['gas'])
 cols=[x for x in frame if '_SVD_' in x];positions=frame['row_index'].astype(int).tolist();present=spectral_available_positions(frame,positions)
 print(source,'rows',len(frame),'SVD_columns',cols,'finite_rows',frame[cols].notna().any(axis=1).sum() if cols else 0,'positions',positions,'coverage',sorted(present),'report',report.get('svd_components_created'),report.get('svd_error'),flush=True)
 if cols:
  frame.to_csv(root/(source+'_svd.csv'),index=False)
  print('comparison',compare_source_combinations(D,'Bp exp','SMILES',{source:present}),flush=True)
