from modules.prediction_uncertainty import uncertainty_conformal_quantile as q
import math,numpy as np
for a in [.05,.1,.15,.2,.25,.3,.07,.14,.18,.17,.09,.42,.43,.44]:
 for n in range(2,1001):
  rank=((n+1)*round(100-100*a)+99)//100
  if math.ceil((n+1)*(1-a))!=rank:
   print(a,n,rank,q(np.arange(1,n+1),a));break
