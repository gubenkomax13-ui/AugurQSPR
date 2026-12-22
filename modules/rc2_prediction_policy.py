
"""Versioned model-side Ipc representations and prediction policy."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.utils.validation import check_is_fitted

IPC_OPTIONS = ("exact", "log1p", "avg_only", "exclude")
AD_MODES = ("warn", "strict")


def exact_ipc_columns(names):
    normalized = [str(name).removeprefix("MOL_").removeprefix("RDKit::") for name in names]
    matches = [[i for i, name in enumerate(normalized) if name == target]
               for target in ("Ipc@exact_v1", "AvgIpc@exact_v1")]
    return tuple(indices[0] for indices in matches) if all(len(i) == 1 for i in matches) else None


class IpcRepresentation(TransformerMixin, BaseEstimator):
    """Transform model inputs while retaining the stored raw descriptor schema."""

    def __init__(self, columns, representation="exact"):
        self.columns = columns
        self.representation = representation

    def fit(self, X, y=None):
        if self.representation not in IPC_OPTIONS:
            raise ValueError("Unknown Ipc representation")
        self.n_features_in_ = np.asarray(X).shape[1]
        ipc, avg = self.columns
        excluded = {"avg_only": {ipc}, "exclude": {ipc, avg}}.get(self.representation, set())
        self.keep_ = [i for i in range(self.n_features_in_) if i not in excluded]
        if not self.keep_:
            raise ValueError("Ipc representation leaves no descriptors")
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Ipc input does not match its fitted descriptor schema")
        result = X[:, self.keep_]
        if self.representation == "log1p":
            ipc = self.columns[0]
            values = X[:, ipc]
            if np.any(values < 0):
                raise ValueError("Exact Ipc must be nonnegative")
            result[:, ipc] = np.log1p(values)
        return result


def fit_ipc_pipeline(pipeline, X, y, names, requested="exact", groups=None):
    pipeline = clone(pipeline)
    if isinstance(pipeline.named_steps.get("ipc"), IpcRepresentation):
        pipeline.steps = [(name, step) for name, step in pipeline.steps if name != "ipc"]
    if requested == "exact":
        return pipeline.fit(X, y), None
    columns = exact_ipc_columns(names)
    if columns is None or requested not in (*IPC_OPTIONS, "auto"):
        raise ValueError("This Ipc option requires both versioned exact RDKit descriptors")
    pipeline.steps.insert(0, ("ipc", IpcRepresentation(columns, requested)))
    metadata = dict(version=1, requested=requested, selected=requested)
    if requested != "auto":
        return pipeline.fit(X, y), metadata
    if groups is None or len(groups) != len(X) or len(set(groups)) < 3:
        raise ValueError("Automatic Ipc selection requires three distinct training structure groups")
    candidates = [arm for arm in IPC_OPTIONS if arm != "exclude" or X.shape[1] > 2]
    search = GridSearchCV(pipeline, {"ipc__representation": candidates},
                          scoring="neg_mean_squared_error", cv=GroupKFold(3),
                          n_jobs=1, error_score="raise")
    search.fit(X, y, groups=groups)
    metadata.update(selected=search.best_params_["ipc__representation"],
                    cv_folds=3, criterion="mean_fold_mse",
                    mean_fold_mse=dict(zip(candidates, -search.cv_results_["mean_test_score"])))
    return search.best_estimator_, metadata


def voting_diagnostics(model, X):
    from sklearn.ensemble import VotingRegressor
    if getattr(model, "steps", None):
        X, model = model[:-1].transform(X), model[-1]
    if not isinstance(model, VotingRegressor):
        return {}
    members = {name: estimator.predict(X) for name, estimator in model.named_estimators_.items()
               if not isinstance(estimator, str)}
    values = np.stack(list(members.values()), axis=1)
    return {**{f"Voting member: {name}": value for name, value in members.items()},
            "Voting member SD": values.std(axis=1),
            "Voting member range": np.ptp(values, axis=1)}
