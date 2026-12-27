"""Research-only robust fit to inner points of an ordered series."""
import numpy as np,pandas as pd
from scipy.stats import theilslopes

def robust_inner_scores(details):
    columns=['series_id','record_ids','series_coordinate','property_value','predicted',
             'training_scale','signed_residual','score','training_points','training_ids']
    required={'series_id','record_ids','series_coordinate','property_value','is_series_endpoint'}
    if not isinstance(details,pd.DataFrame) or not required.issubset(details.columns):
        return pd.DataFrame(columns=columns)
    rows=[]
    for series,g in details.groupby('series_id',sort=True,dropna=False):
        if len(g)<7:continue
        if ('coordinate_type' in g and g.coordinate_type.astype(str).str.endswith('_heuristic').any()
            or 'coordinate_metric_role' in g and g.coordinate_metric_role.astype(str).eq('ordinal_category_not_metric_distance').any()):continue
        g=g.sort_values('series_coordinate',kind='stable');x=pd.to_numeric(g.series_coordinate,errors='coerce').to_numpy(float);y=pd.to_numeric(g.property_value,errors='coerce').to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or len(set(x))!=len(x):continue
        endpoints=g.is_series_endpoint.fillna(False).astype(bool).to_numpy()
        if not endpoints[0] or not endpoints[-1] or endpoints[1:-1].any():continue
        xx=x[1:-1];yy=y[1:-1];errors=[]
        for j in range(len(xx)):
            mask=np.arange(len(xx))!=j
            slope,intercept,_,_=theilslopes(yy[mask],xx[mask],method='joint')
            errors.append(yy[j]-(slope*xx[j]+intercept))
        errors=np.asarray(errors);scale=max(float(1.4826*np.median(np.abs(errors-np.median(errors)))),float(np.ptp(yy))*.02,1e-6)
        slope,intercept,_,_=theilslopes(yy,xx,method='joint')
        if not np.isfinite([scale,slope,intercept]).all() or scale<=0:continue
        for j in [0,len(x)-1]:
            r=g.iloc[j];expected=float(slope*x[j]+intercept);residual=float(y[j]-expected)
            rows.append(dict(series_id=series,record_ids=str(r.record_ids),series_coordinate=x[j],property_value=y[j],
                             predicted=expected,training_scale=scale,signed_residual=residual,score=abs(residual)/scale,
                             training_points=len(xx),training_ids='; '.join(g.iloc[1:-1].record_ids.astype(str))))
    return pd.DataFrame(rows,columns=columns)
