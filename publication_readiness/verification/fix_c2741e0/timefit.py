import time,joblib,numpy as np
from modules import prognostic_model_core as m,qspr_core as c
from sklearn.base import clone
p=joblib.load('prognostic_models/model_prognostic_latest.pkl')
x=p['X_train_scaled']; y=p['y_train']
t=time.perf_counter()
model=clone(p['model']).fit(x,y)
print('FIT',time.perf_counter()-t,model.predict(x[:2]),model.best_score_)
