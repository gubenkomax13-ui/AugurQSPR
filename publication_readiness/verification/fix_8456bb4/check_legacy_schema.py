from pathlib import Path
import pandas as pd
from modules.prognostic_model_core import qspr_prog_prepare_descriptor_frame_for_model
root=Path(__file__).resolve().parent
new=pd.read_csv(root/'combined_fixed.csv')
required=['SPEC_IR_row_position']
try:
 qspr_prog_prepare_descriptor_frame_for_model(new,required)
 raise AssertionError('missing historical feature was silently accepted')
except ValueError as exc:
 print('historical required feature:',required[0])
 print('observed rejection:',str(exc))
 assert required[0] in str(exc)
