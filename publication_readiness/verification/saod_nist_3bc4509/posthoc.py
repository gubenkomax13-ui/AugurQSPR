"""Post-hoc diagnostic of NIST-excluded 1-pentanol observation."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import TheilSenRegressor
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent
d=pd.read_csv(P/'nist_inputs_original.csv');d=d[d.group.eq('alcohol_bp')].sort_values('carbon').copy();d['record_id']=['alcohol_bp_'+str(x) for x in d.carbon];d['compound_id']=d.record_id
z=run_saod2_analysis(d,'smiles','value');assert z['status']=='success' and not z['errors'];print(z['suspicion'][['record_id','final_status_code']].to_string(index=False))
x=d.carbon.to_numpy(float);y=d.value.to_numpy(float)
for j,rid in enumerate(d.record_id):
 m=np.arange(len(x))!=j;model=TheilSenRegressor(random_state=42).fit(x[m,None],y[m]);res=y[m]-model.predict(x[m,None]);scale=max(1.4826*np.median(abs(res-np.median(res))),.02*np.ptp(y[m]),.05);print(rid,'score',abs(y[j]-model.predict([[x[j]]])[0])/scale)
print('PASS')
