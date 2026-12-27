"""Exploratory endpoint diagnosis; original SAOD decisions remain untouched."""
import numpy as np
import pandas as pd

def dual_endpoint_scores(details):
    columns=['series_id','record_ids','series_coordinate','property_value','predicted',
             'training_scale','signed_residual','score','training_points','training_ids']
    required={'series_id','record_ids','series_coordinate','property_value','is_series_endpoint'}
    if not isinstance(details,pd.DataFrame) or not required.issubset(details.columns):
        return pd.DataFrame(columns=columns)
    rows=[]
    for series,g in details.groupby('series_id',sort=True,dropna=False):
        if len(g)<5: continue
        if ('coordinate_type' in g and g.coordinate_type.astype(str).str.endswith('_heuristic').any()
            or 'coordinate_metric_role' in g and g.coordinate_metric_role.astype(str).eq('ordinal_category_not_metric_distance').any()): continue
        g=g.sort_values('series_coordinate',kind='stable')
        x=pd.to_numeric(g.series_coordinate,errors='coerce').to_numpy(float);y=pd.to_numeric(g.property_value,errors='coerce').to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or len(set(x))!=len(x):continue
        flags=g.is_series_endpoint.fillna(False).astype(bool).to_numpy()
        if not flags[0] or not flags[-1] or flags[1:-1].any(): continue
        xx=x[1:-1]; yy=y[1:-1]; preds=[]
        for j in range(len(xx)):
            keep=np.arange(len(xx))!=j
            a,b=np.polyfit(xx[keep],yy[keep],1);preds.append(yy[j]-(a*xx[j]+b))
        errors=np.array(preds);scale=max(float(1.4826*np.median(np.abs(errors-np.median(errors)))),float(np.ptp(yy))*.02,1e-6)
        a,b=np.polyfit(xx,yy,1)
        if not np.isfinite(scale) or scale<=0 or not np.isfinite([a,b]).all():continue
        for j in [0,len(x)-1]:
            r=g.iloc[j];prediction=float(a*x[j]+b);residual=float(y[j]-prediction)
            rows.append(dict(series_id=series,record_ids=str(r.record_ids),series_coordinate=x[j],property_value=y[j],
                             predicted=prediction,training_scale=scale,signed_residual=residual,score=abs(residual)/scale,
                             training_points=len(xx),training_ids='; '.join(g.iloc[1:-1].record_ids.astype(str))))
    return pd.DataFrame(rows,columns=columns)
