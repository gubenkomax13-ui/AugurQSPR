import warnings,hashlib,platform
from itertools import combinations
from pathlib import Path
import numpy as np,pandas as pd,rdkit,scipy,sklearn
from scipy.stats import theilslopes
from sklearn.linear_model import TheilSenRegressor
from sklearn.exceptions import ConvergenceWarning
from modules.saod2_core import run_saod2_analysis
P=Path(__file__).resolve().parent; src=P.parent/'saod_nist_3bc4509/nist_inputs.csv'; d=pd.read_csv(src)
print('base 25c1f0c',platform.python_version(),'rdkit',rdkit.__version__,'scipy',scipy.__version__,'sklearn',sklearn.__version__,'source',hashlib.sha256(src.read_bytes()).hexdigest(),flush=True)
out=[]
for group,b in d.groupby('group'):
 b=b.sort_values('carbon').copy()
 if len(b)<5:continue
 b['record_id']=[group+'_'+str(c) for c in b.carbon];b['compound_id']=b.record_id;mid=len(b)//2-1;q=np.subtract(*np.percentile(b.value,[75,25]))
 for case,shift in [('control',0),('down',-.5*q),('up',.5*q)]:
  t=b.copy();t.iloc[mid,t.columns.get_loc('value')]+=shift
  with warnings.catch_warnings(record=True) as ws:
   warnings.simplefilter('always',ConvergenceWarning);z=run_saod2_analysis(t,'smiles','value')
  assert z['status']=='success'; print('SAOD',group,case,'visible_warnings',sum(isinstance(w.message,ConvergenceWarning) for w in ws),'reported',z.get('warnings',[]),flush=True)
  x=t.carbon.to_numpy(float);y=t.value.to_numpy(float)
  for j in range(len(x)):
   keep=np.arange(len(x))!=j;xx=x[keep];yy=y[keep]
   fits=[]
   for a,c in combinations(range(len(xx)),2):
    slope=(yy[c]-yy[a])/(xx[c]-xx[a]);fits.append((yy[a]-slope*xx[a],slope))
   fits=np.array(fits)
   for it in [300,3000,30000]:
    with warnings.catch_warnings(record=True) as w:
     warnings.simplefilter('always',ConvergenceWarning);mod=TheilSenRegressor(random_state=42,max_iter=it).fit(xx[:,None],yy)
    beta=np.array([mod.intercept_,mod.coef_[0]]);pred=mod.predict([[x[j]]])[0];out.append({'group':group,'case':case,'held':int(x[j]),'method':f'sklearn_{it}','iterations':mod.n_iter_,'warn':sum(isinstance(v.message,ConvergenceWarning) for v in w),'intercept':beta[0],'slope':beta[1],'prediction':pred,'objective':np.linalg.norm(fits-beta,axis=1).sum()})
   slope,intercept,_,_=theilslopes(yy,xx,method='separate');beta=np.array([intercept,slope]);out.append({'group':group,'case':case,'held':int(x[j]),'method':'scipy_separate','iterations':0,'warn':0,'intercept':intercept,'slope':slope,'prediction':intercept+slope*x[j],'objective':np.linalg.norm(fits-beta,axis=1).sum()})
pd.DataFrame(out).to_csv(P/'fits.csv',index=False);print('PASS',flush=True)
