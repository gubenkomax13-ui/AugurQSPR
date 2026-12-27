"""Exploratory ranking of alternative pairs, with explicit ties."""
from itertools import combinations
import numpy as np
import pandas as pd

def pair_hypotheses(details):
    required={'record_ids','series_coordinate','property_value','loo_training_score'}
    columns=['first','second','cross_validation_error','baseline_score','hypothesis_rank','baseline_rank','hypothesis_tie_size','baseline_tie_size']
    if not isinstance(details,pd.DataFrame) or not required.issubset(details.columns) or len(details)<5:
        return pd.DataFrame(columns=columns)
    d=details.sort_values('series_coordinate',kind='stable').copy()
    x=pd.to_numeric(d.series_coordinate,errors='coerce').to_numpy(float)
    y=pd.to_numeric(d.property_value,errors='coerce').to_numpy(float)
    scores=pd.to_numeric(d.loo_training_score,errors='coerce').to_numpy(float)
    ids=d.record_ids.astype(str).to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(scores).all() or len(set(x))!=len(x) or len(set(ids))!=len(ids):
        return pd.DataFrame(columns=columns)
    if ('coordinate_type' in d and d.coordinate_type.astype(str).str.endswith('_heuristic').any()
        or 'coordinate_metric_role' in d and d.coordinate_metric_role.astype(str).eq('ordinal_category_not_metric_distance').any()):
        return pd.DataFrame(columns=columns)
    records=[]
    for a,b in combinations(range(len(x)),2):
        mask=(np.arange(len(x))!=a)&(np.arange(len(x))!=b)
        tx=x[mask];ty=y[mask];errors=[]
        for k in range(len(tx)):
            keep=np.arange(len(tx))!=k
            coeff=np.polyfit(tx[keep],ty[keep],1)
            errors.append(abs(ty[k]-np.polyval(coeff,tx[k])))
        records.append({'first':ids[a],'second':ids[b],'cross_validation_error':float(np.median(errors)),
                        'baseline_score':float(min(scores[a],scores[b]))})
    out=pd.DataFrame(records)
    for col,descending,prefix in [('cross_validation_error',False,'hypothesis'),('baseline_score',True,'baseline')]:
        v=out[col].to_numpy(float);ranks=[];ties=[]
        for x0 in v:
            eq=np.isclose(v,x0,rtol=1e-8,atol=1e-10)
            ranks.append(1+int(np.sum((v>x0 if descending else v<x0)&~eq)))
            ties.append(int(eq.sum()))
        out[prefix+'_rank']=ranks;out[prefix+'_tie_size']=ties
    return out[columns]
