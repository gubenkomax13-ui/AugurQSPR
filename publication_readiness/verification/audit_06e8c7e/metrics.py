import numpy as np
from modules.qspr_core import qspr_metrics
for f in [1.,1e-180,1e160]:
 y=np.arange(5.)*f
 r=qspr_metrics(y,y+f)
 print(f,{k:r[k] for k in ['CCC','Pearson_r','NRMSE_sd','target_sd','NRMSE_range','R2']})
a=np.array([1e308,0.,0.,0.,0.])
r=qspr_metrics(a,-a)
print('expected',2/5*1e308,2/np.sqrt(5)*1e308,'actual',r['MAE'],r['RMSE'])
