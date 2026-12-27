"""Exploratory comparisons for ordered-series endpoints, without status changes."""
import numpy as np
import pandas as pd
from .saod2_core import _saod_coerce_boolean_series


def endpoint_comparisons(details):
    """Compare existing linear LOO and local quadratic extrapolations.

    The interval between predictions is a model comparison, not a calibrated
    confidence interval. The held-out endpoint participates in neither fit.
    """
    columns = ["series_id", "record_ids", "names", "series_coordinate", "property_value",
               "linear_prediction", "quadratic_prediction", "prediction_min", "prediction_max",
               "training_scale", "distance_to_interval", "interval_score"]
    required = {"series_id", "series_coordinate", "property_value", "loo_expected_from_own_series",
                "loo_training_scale", "is_series_endpoint"}
    if not isinstance(details, pd.DataFrame) or not required.issubset(details.columns):
        return pd.DataFrame(columns=columns)
    rows = []
    for _, group in details.groupby("series_id", dropna=False, sort=True):
        if len(group) < 5:
            continue
        if ("coordinate_type" in group and group.coordinate_type.astype(str).str.endswith("_heuristic").any()
            or "coordinate_metric_role" in group and group.coordinate_metric_role.astype(str).eq("ordinal_category_not_metric_distance").any()):
            continue
        x = pd.to_numeric(group.series_coordinate, errors="coerce").to_numpy(float)
        y = pd.to_numeric(group.property_value, errors="coerce").to_numpy(float)
        if not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(x)) != len(x):
            continue
        endpoint_flags = _saod_coerce_boolean_series(group["is_series_endpoint"]).to_numpy()
        for k, (_, row) in enumerate(group.iterrows()):
            if not endpoint_flags[k] or x[k] not in (x.min(), x.max()):
                continue
            linear = pd.to_numeric(row.loo_expected_from_own_series, errors="coerce")
            scale = pd.to_numeric(row.loo_training_scale, errors="coerce")
            if not np.isfinite(linear) or not np.isfinite(scale) or scale <= 0:
                continue
            candidates = np.delete(np.arange(len(x)), k)
            nearest = candidates[np.argsort(np.abs(x[candidates] - x[k]), kind="stable")[:3]]
            xx, yy = x[nearest], y[nearest]
            # Three-point Lagrange polynomial, evaluated at the held-out x.
            quadratic = sum(yy[i] * np.prod([(x[k] - xx[j]) / (xx[i] - xx[j])
                                           for j in range(3) if i != j]) for i in range(3))
            if not np.isfinite(quadratic):
                continue
            lower, upper = sorted((float(linear), float(quadratic)))
            distance = max(lower - y[k], y[k] - upper, 0.0)
            rows.append(dict(series_id=row.series_id, record_ids=row.get("record_ids", ""),
                             names=row.get("names", ""), series_coordinate=x[k], property_value=y[k],
                             linear_prediction=float(linear), quadratic_prediction=float(quadratic),
                             prediction_min=lower, prediction_max=upper, training_scale=float(scale),
                             distance_to_interval=distance, interval_score=distance / float(scale)))
    return pd.DataFrame(rows, columns=columns)
