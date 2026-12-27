"""Explain additional warning for known synthetic mutation, without labelling real measurements."""
from pathlib import Path
import numpy as np,pandas as pd,warnings
from sklearn.linear_model import TheilSenRegressor
from sklearn.exceptions import ConvergenceWarning
from scipy.stats import theilslopes
P=Path(__file__).resolve().parent
d=pd.read_csv(P.parent/'saod_ester_25c1f0c/inputs.csv'); b=d[d.group.eq('nitrile_bp')].sort_values('carbon');x=b.carbon.to_numpy(float);original=b.value.to_numpy(float);q=np.subtract(*np.percentile(original,[75,25]));rows=[]
for label in ['control','plus_one_iqr']:
 y=original.copy()
 if label!='control':y[x==4]+=q
 j=np.where(x==2)[0][0];mask=np.arange(len(x))!=j;xx=x[mask];yy=y[mask]
 for method in ['sklearn','scipy']:
  if method=='sklearn':
   with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always',ConvergenceWarning);m=TheilSenRegressor(random_state=42,max_iter=3000).fit(xx[:,None],yy)
   assert not any(isinstance(t.message,ConvergenceWarning) for t in w)
   predicted=m.predict([[x[j]]])[0];predtrain=m.predict(xx[:,None]);slope=m.coef_[0];intercept=m.intercept_
  else:
   slope,intercept,_,_=theilslopes(yy,xx,method='separate');predicted=intercept+slope*x[j];predtrain=intercept+slope*xx
  resid=yy-predtrain; scale=max(1.4826*np.median(abs(resid-np.median(resid))),.02*np.ptp(yy),.05)
  rows.append(dict(case=label,method=method,held_carbon=2,perturbed_carbon=4,shift=q if label!='control' else 0,train_x=str(xx.tolist()),train_y=str(yy.tolist()),slope=slope,intercept=intercept,predicted=predicted,observed=y[j],training_scale=scale,score=abs(y[j]-predicted)/scale))
pd.DataFrame(rows).to_csv(P/'explanation.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
