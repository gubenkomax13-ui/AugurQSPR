# -*- coding: utf-8 -*-

"""Additional validation routines for QSPR regression models."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RepeatedKFold,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:
    Chem = None
    MurckoScaffold = None

from modules.prediction_uncertainty import (
    uncertainty_conformal_interval,
    uncertainty_oof_predictions,
)
from modules.qspr_core import (
    qspr_create_regression_model,
    qspr_evaluate_descriptor_fold,
    qspr_metrics,
    qspr_prediction_table,
)


def _as_matrix(X):
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")
    if np.isinf(matrix).any():
        raise ValueError("X contains infinite values.")
    return matrix


def _as_vector(y):
    vector = np.asarray(y, dtype=float)
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector[:, 0]
    if vector.ndim != 1:
        raise ValueError("Validation requires one scalar target per row.")
    if not np.isfinite(vector).all():
        raise ValueError("y contains NaN or infinite values.")
    return vector


def _normalise_optional_list(values, n, default=""):
    if values is None:
        return [default] * n
    result = list(values)
    if len(result) != n:
        raise ValueError("Supplied row metadata must align with the validation data.")
    return result


def _make_pipeline(model_name, n_samples, n_features, params=None, scale=True):
    model = qspr_create_regression_model(
        model_name,
        n_samples=int(n_samples),
        n_features=int(n_features),
        params=params,
    )
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _prediction_rows(
    y_true,
    y_pred,
    row_indices,
    original_indices,
    smiles,
    dataset_label,
    extra=None,
):
    table = qspr_prediction_table(
        y_true=y_true,
        y_pred=y_pred,
        smiles=[smiles[i] for i in row_indices],
        original_indices=original_indices,
        dataset_label=dataset_label,
    )
    if extra:
        reserved = table.columns.union(["predicted", "experimental", "residual"])
        overlap = reserved.intersection(extra)
        if len(overlap):
            raise ValueError(f"Validation metadata would overwrite columns: {list(overlap)}")
        for key, value in extra.items():
            table[key] = value
    return table


def repeated_kfold_validation(
    X,
    y,
    model_name,
    valid_indices=None,
    smiles=None,
    k=5,
    n_repeats=5,
    params=None,
    scale=True,
    random_state=42,
    progress_callback=None,
    refusal_reasons=None,
    record_ids=None,
):
    """Run Repeated K-Fold CV and keep both split metrics and predictions."""
    X = _as_matrix(X)
    y = _as_vector(y)
    if len(y) != X.shape[0]:
        raise ValueError("X and y contain different numbers of rows.")
    n = len(y)
    if n < 4:
        raise ValueError("Repeated K-Fold requires at least 4 compounds.")

    k = min(max(2, int(k)), n)
    n_repeats = max(1, int(n_repeats))
    valid_indices = _normalise_optional_list(valid_indices, n, default=None)
    smiles = _normalise_optional_list(smiles, n)

    reasons = [""] * n if refusal_reasons is None else list(refusal_reasons)
    ids = list(range(n)) if record_ids is None else list(record_ids)
    if len(reasons) != n or any(not isinstance(item, str) for item in reasons):
        raise ValueError("Descriptor refusal reasons must align with the validation rows.")
    if len(ids) != n or len(set(ids)) != n:
        raise ValueError("Validation record IDs must be unique and align with the input.")

    def make_estimator(train_size):
        return _make_pipeline(
            model_name, n_samples=train_size, n_features=X.shape[1], params=params, scale=scale,
        )

    splitter = RepeatedKFold(
        n_splits=k,
        n_repeats=n_repeats,
        random_state=int(random_state),
    )
    rows = []
    prediction_tables = []
    prediction_sum = np.zeros(n, dtype=float)
    prediction_count = np.zeros(n, dtype=int)
    total = k * n_repeats

    for split_index, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        repeat = (split_index - 1) // k + 1
        fold = (split_index - 1) % k + 1
        pred, refusal, summary = qspr_evaluate_descriptor_fold(
            X, y, train_idx, test_idx, reasons, make_estimator,
        )
        rows.append({"repeat": repeat, "fold": fold, **summary})
        scored = np.isfinite(pred)
        prediction_sum[test_idx[scored]] += pred[scored]
        prediction_count[test_idx[scored]] += 1
        predictions = _prediction_rows(
            y_true=y[test_idx], y_pred=pred, row_indices=test_idx,
            original_indices=[valid_indices[i] for i in test_idx], smiles=smiles,
            dataset_label="repeated-kfold-test", extra={"repeat": repeat, "fold": fold},
        )
        predictions["record_id"] = [ids[i] for i in test_idx]
        predictions["prediction_status"] = np.where(refusal == "", "ok", "not_applicable")
        predictions["prediction_refusal_reason"] = refusal
        prediction_tables.append(predictions)
        if progress_callback is not None:
            progress_callback(split_index, total)

    mean_prediction = np.divide(
        prediction_sum, prediction_count, out=np.full(n, np.nan), where=prediction_count > 0,
    )
    aggregate_metrics = qspr_metrics(y, mean_prediction)
    split_table = pd.DataFrame(rows)
    summary_rows = []
    for metric in ("R2", "RMSE", "MAE", "MAPE_percent"):
        values = pd.to_numeric(split_table[metric], errors="coerce").dropna()
        summary_rows.append({
            "metric": metric,
            "mean": float(values.mean()) if len(values) else np.nan,
            "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "min": float(values.min()) if len(values) else np.nan,
            "max": float(values.max()) if len(values) else np.nan,
        })

    aggregate_table = qspr_prediction_table(
        y_true=y,
        y_pred=mean_prediction,
        smiles=smiles,
        original_indices=valid_indices,
        dataset_label="repeated-kfold-mean",
    )
    aggregate_table["record_id"] = ids
    aggregate_table["prediction_count"] = prediction_count
    aggregate_table["prediction_coverage"] = prediction_count / n_repeats

    return {
        "method": "repeated_kfold",
        "model_name": model_name,
        "predicted_n": int(prediction_count.sum()),
        "refused_n": int(n * n_repeats - prediction_count.sum()),
        "coverage": float(prediction_count.sum() / (n * n_repeats)),
        "k": k,
        "n_repeats": n_repeats,
        "metrics": aggregate_metrics,
        "summary_table": pd.DataFrame(summary_rows),
        "split_table": split_table,
        "prediction_table": (
            pd.concat(prediction_tables, ignore_index=True)
            if prediction_tables else pd.DataFrame()
        ),
        "aggregate_prediction_table": aggregate_table,
        "y": y,
        "y_pred_cv_mean": mean_prediction,
    }


def murcko_scaffold_labels(smiles):
    """Group ring scaffolds and cluster acyclic structures by Morgan similarity."""
    if Chem is None or MurckoScaffold is None:
        raise ValueError("RDKit MurckoScaffold is not available.")
    labels = []
    acyclic = {}
    for index, value in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(value))
        if mol is None or not mol.GetNumAtoms():
            labels.append(f"invalid::{index}")
            continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol,
            includeChirality=False,
        )
        labels.append(scaffold if scaffold else ("acyclic::" + Chem.MolToSmiles(mol, canonical=True)))
    return np.asarray(labels, dtype=object)


def fixed_holdout_permutation_test(estimator, param_grid, X_train, y_train,
                                   groups, X_test, y_test, *, n_permutations=39,
                                   random_state=42, n_splits=3):
    """Tune within fixed training groups and evaluate against unchanged test targets."""
    y_train = _as_vector(y_train)
    y_test = _as_vector(y_test)
    X_train, X_test = _as_matrix(X_train), _as_matrix(X_test)
    if len(X_train) != len(y_train) or len(X_test) != len(y_test):
        raise ValueError("Features and observations must align in both partitions.")
    if n_permutations < 1:
        raise ValueError("At least one permutation is required.")
    inner = list(GroupKFold(n_splits=n_splits).split(X_train, y_train, groups))
    rng = np.random.default_rng(random_state)

    def evaluate(target):
        search = GridSearchCV(clone(estimator), param_grid, cv=inner,
                              scoring="neg_root_mean_squared_error",
                              n_jobs=1, error_score="raise")
        search.fit(X_train, target)
        prediction = np.asarray(search.predict(X_test), dtype=float).reshape(-1)
        if len(prediction) != len(y_test):
            raise ValueError("Predictions must align with the test observations.")
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite test predictions.")
        return {
            "predictions": prediction,
            "rmse": float(np.sqrt(np.mean((prediction - y_test)**2))),
            "parameters": search.best_params_,
        }

    observed = evaluate(y_train)
    trials = []
    for _ in range(n_permutations):
        mapping = rng.permutation(len(y_train))
        try:
            result = evaluate(y_train[mapping])
        except (ValueError, RuntimeError, ArithmeticError) as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        trials.append({"mapping": mapping, **result})

    null_scores = [result["rmse"] for result in trials if "rmse" in result]
    p_value = (
        (1 + sum(score <= observed["rmse"] for score in null_scores)) / (n_permutations + 1)
        if len(null_scores) == n_permutations else None
    )
    return {"observed": observed, "permutations": trials,
            "inner_splits": inner, "p_value": p_value}


def group_holdout_validation(
    X,
    y,
    model_name,
    groups,
    valid_indices=None,
    smiles=None,
    test_size=0.2,
    random_state=42,
    params=None,
    scale=True,
    group_label="group",
):
    """Validate transfer by holding out whole chemical groups."""
    X = _as_matrix(X)
    y = _as_vector(y)
    groups = np.asarray(groups, dtype=object)
    if len(y) != X.shape[0] or len(groups) != X.shape[0]:
        raise ValueError("X, y and groups must contain the same number of rows.")
    if len(np.unique(groups)) < 2:
        raise ValueError("At least two groups are required for group split.")

    n = len(y)
    valid_indices = _normalise_optional_list(valid_indices, n, default=None)
    smiles = _normalise_optional_list(smiles, n)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=float(test_size),
        random_state=int(random_state),
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    estimator = _make_pipeline(
        model_name,
        n_samples=len(train_idx),
        n_features=X.shape[1],
        params=params,
        scale=scale,
    )
    estimator.fit(X[train_idx], y[train_idx])
    y_pred_train = np.ravel(np.asarray(estimator.predict(X[train_idx]), dtype=float))
    y_pred_test = np.ravel(np.asarray(estimator.predict(X[test_idx]), dtype=float))

    train_table = _prediction_rows(
        y_true=y[train_idx],
        y_pred=y_pred_train,
        row_indices=train_idx,
        original_indices=[valid_indices[i] for i in train_idx],
        smiles=smiles,
        dataset_label="group-train",
        extra={group_label: groups[train_idx]},
    )
    test_table = _prediction_rows(
        y_true=y[test_idx],
        y_pred=y_pred_test,
        row_indices=test_idx,
        original_indices=[valid_indices[i] for i in test_idx],
        smiles=smiles,
        dataset_label="group-test",
        extra={group_label: groups[test_idx]},
    )

    return {
        "method": "group_holdout",
        "model_name": model_name,
        "model": estimator,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "groups": groups,
        "train_groups": sorted({str(groups[i]) for i in train_idx}),
        "test_groups": sorted({str(groups[i]) for i in test_idx}),
        "metrics_train": qspr_metrics(y[train_idx], y_pred_train),
        "metrics_test": qspr_metrics(y[test_idx], y_pred_test),
        "train_table": train_table,
        "test_table": test_table,
    }


def scaffold_holdout_validation(
    X,
    y,
    model_name,
    smiles,
    valid_indices=None,
    test_size=0.2,
    random_state=42,
    params=None,
    scale=True,
):
    """Group hold-out where groups are Bemis-Murcko scaffolds."""
    labels = murcko_scaffold_labels(smiles)
    return group_holdout_validation(
        X=X,
        y=y,
        model_name=model_name,
        groups=labels,
        valid_indices=valid_indices,
        smiles=smiles,
        test_size=test_size,
        random_state=random_state,
        params=params,
        scale=scale,
        group_label="scaffold",
    )


def learning_curve_validation(
    X,
    y,
    model_name,
    params=None,
    scale=True,
    k=5,
    train_sizes=None,
    random_state=42,
):
    """Calculate train/CV learning curves for RMSE and R2."""
    X = _as_matrix(X)
    y = _as_vector(y)
    if len(y) != X.shape[0]:
        raise ValueError("X and y contain different numbers of rows.")
    if len(y) < 5:
        raise ValueError("Learning curves require at least 5 compounds.")

    k = min(max(2, int(k)), len(y))
    if train_sizes is None:
        train_pool = len(y) - int(np.ceil(len(y) / k))
        min_fraction = min(1.0, max(0.2, 3.0 / max(train_pool, 1)))
        train_sizes = np.linspace(min_fraction, 1.0, 5)
    estimator = _make_pipeline(
        model_name,
        n_samples=max(2, len(y) - int(np.ceil(len(y) / k))),
        n_features=X.shape[1],
        params=params,
        scale=scale,
    )
    cv = KFold(n_splits=k, shuffle=True, random_state=int(random_state))

    sizes_abs, train_rmse_raw, test_rmse_raw = learning_curve(
        estimator=estimator,
        X=X,
        y=y,
        train_sizes=train_sizes,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        shuffle=True,
        random_state=int(random_state),
        error_score=np.nan,
    )
    _, train_r2, test_r2 = learning_curve(
        estimator=clone(estimator),
        X=X,
        y=y,
        train_sizes=train_sizes,
        cv=cv,
        scoring="r2",
        shuffle=True,
        random_state=int(random_state),
        error_score=np.nan,
    )

    table = pd.DataFrame({
        "train_size": sizes_abs,
        "train_rmse_mean": -np.nanmean(train_rmse_raw, axis=1),
        "train_rmse_std": np.nanstd(-train_rmse_raw, axis=1, ddof=1),
        "cv_rmse_mean": -np.nanmean(test_rmse_raw, axis=1),
        "cv_rmse_std": np.nanstd(-test_rmse_raw, axis=1, ddof=1),
        "train_r2_mean": np.nanmean(train_r2, axis=1),
        "train_r2_std": np.nanstd(train_r2, axis=1, ddof=1),
        "cv_r2_mean": np.nanmean(test_r2, axis=1),
        "cv_r2_std": np.nanstd(test_r2, axis=1, ddof=1),
    })
    interpretation = interpret_learning_curve_table(table, y=y)

    return {
        "method": "learning_curve",
        "model_name": model_name,
        "k": k,
        "table": table,
        "diagnosis": interpretation["primary_diagnosis"],
        "rmse_gap": interpretation["rmse_gap"],
        "interpretation": interpretation,
    }


def interpret_learning_curve_table(table, y=None):
    """Summarize learning-curve signals without treating heuristics as proof."""
    required = {
        "train_rmse_mean",
        "cv_rmse_mean",
        "cv_rmse_std",
    }
    if not isinstance(table, pd.DataFrame) or table.empty or not required.issubset(table.columns):
        raise ValueError("Learning-curve table is empty or incomplete.")

    usable = table.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["train_rmse_mean", "cv_rmse_mean"]
    )
    if usable.empty:
        raise ValueError("Learning-curve table contains no finite RMSE values.")

    if "train_size" in usable.columns:
        usable = usable.sort_values("train_size", kind="stable")
    final = usable.iloc[-1]
    train_rmse = float(final["train_rmse_mean"])
    cv_rmse = float(final["cv_rmse_mean"])
    cv_rmse_std = float(final.get("cv_rmse_std", np.nan))
    scale = max(abs(cv_rmse), np.finfo(float).eps)
    rmse_gap = float(cv_rmse - train_rmse)
    gap_fraction = float(max(rmse_gap, 0.0) / scale)
    cv_variation = float(cv_rmse_std / scale) if np.isfinite(cv_rmse_std) else np.nan

    improvement_fraction = np.nan
    if len(usable) >= 2:
        previous_cv = float(usable["cv_rmse_mean"].iloc[-2])
        previous_scale = max(abs(previous_cv), np.finfo(float).eps)
        improvement_fraction = float((previous_cv - cv_rmse) / previous_scale)

    target_std = np.nan
    if y is not None:
        y_values = np.asarray(y, dtype=float).reshape(-1)
        finite_y = y_values[np.isfinite(y_values)]
        if finite_y.size >= 2:
            target_std = float(np.std(finite_y, ddof=1))

    overfitting = bool(rmse_gap > 0.0 and gap_fraction >= 0.25)
    more_data_may_help = bool(
        np.isfinite(improvement_fraction) and improvement_fraction >= 0.05
    )
    curve_plateau = bool(
        np.isfinite(improvement_fraction) and abs(improvement_fraction) < 0.05
    )
    unstable_cv = bool(np.isfinite(cv_variation) and cv_variation >= 0.25)
    underfitting = bool(
        np.isfinite(target_std)
        and target_std > np.finfo(float).eps
        and train_rmse / target_std >= 0.75
        and cv_rmse / target_std >= 0.75
        and gap_fraction < 0.25
    )

    if underfitting:
        primary_diagnosis = "possible_underfitting"
    elif overfitting:
        primary_diagnosis = "possible_overfitting"
    elif more_data_may_help:
        primary_diagnosis = "more_data_may_help"
    elif curve_plateau:
        primary_diagnosis = "curve_plateau"
    elif np.isfinite(improvement_fraction):
        primary_diagnosis = "worsening_validation_error"
    else:
        primary_diagnosis = "insufficient_curve_points"

    return {
        "primary_diagnosis": primary_diagnosis,
        "train_rmse": train_rmse,
        "cv_rmse": cv_rmse,
        "cv_rmse_std": cv_rmse_std,
        "rmse_gap": rmse_gap,
        "gap_fraction": gap_fraction,
        "improvement_fraction": improvement_fraction,
        "cv_variation": cv_variation,
        "target_std": target_std,
        "signals": {
            "possible_overfitting": overfitting,
            "possible_underfitting": underfitting,
            "more_data_may_help": more_data_may_help,
            "curve_plateau": curve_plateau,
            "unstable_cv": unstable_cv,
        },
    }


def prediction_interval_holdout_coverage(
    X,
    y,
    model_name,
    valid_indices=None,
    smiles=None,
    test_size=0.2,
    confidence=0.90,
    calibration_cv=5,
    random_state=42,
    params=None,
    scale=True,
):
    """Calibrate conformal intervals on train OOF residuals and audit hold-out coverage."""
    X = _as_matrix(X)
    y = _as_vector(y)
    if len(y) != X.shape[0]:
        raise ValueError("X and y contain different numbers of rows.")
    alpha = float(1 - Decimal(str(confidence)))
    if not 0.0 < alpha < 1.0:
        raise ValueError("confidence must be between 0 and 1.")

    n = len(y)
    valid_indices = _normalise_optional_list(valid_indices, n, default=None)
    smiles = _normalise_optional_list(smiles, n)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=float(test_size),
        random_state=int(random_state),
    )
    structures = ["" if pd.isna(value) else str(value).strip() for value in smiles]
    groups = []
    for position, value in enumerate(structures):
        if not value:
            groups.append(f"row:{position}")
            continue
        mol = Chem.MolFromSmiles(str(value)) if Chem is not None else None
        structure = Chem.MolToSmiles(mol) if mol is not None else str(value).strip()
        groups.append(f"structure:{structure}")
    groups = np.asarray(groups)
    if len(set(groups)) < 3:
        raise ValueError("Prediction-interval validation requires at least three distinct groups.")
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    estimator = _make_pipeline(
        model_name,
        n_samples=len(train_idx),
        n_features=X.shape[1],
        params=params,
        scale=scale,
    )
    estimator.fit(X[train_idx], y[train_idx])
    point = np.ravel(np.asarray(estimator.predict(X[test_idx]), dtype=float))
    oof = uncertainty_oof_predictions(
        estimator,
        scaler=None,
        X=X[train_idx],
        y=y[train_idx],
        cv=int(calibration_cv),
        random_state=int(random_state),
        groups=groups[train_idx] if any(structures) else None,
    )
    residuals = oof - y[train_idx]
    interval = uncertainty_conformal_interval(point, residuals, alpha=alpha)
    inside = (y[test_idx] >= interval["lower"]) & (y[test_idx] <= interval["upper"])
    coverage = float(np.mean(inside)) if len(inside) else np.nan

    table = _prediction_rows(
        y_true=y[test_idx],
        y_pred=point,
        row_indices=test_idx,
        original_indices=[valid_indices[i] for i in test_idx],
        smiles=smiles,
        dataset_label="interval-holdout-test",
        extra={
            "conformal_lower": interval["lower"],
            "conformal_upper": interval["upper"],
            "inside_interval": inside,
        },
    )

    return {
        "method": "prediction_interval_holdout_coverage",
        "model_name": model_name,
        "confidence": float(confidence),
        "coverage": coverage,
        "coverage_gap": coverage - float(confidence),
        "radius": float(interval["radius"]),
        "calibration_status": interval["calibration_status"],
        "train_idx": train_idx,
        "test_idx": test_idx,
        "metrics_test": qspr_metrics(y[test_idx], point),
        "table": table,
        "oof_residuals": residuals,
        "split_grouping": "canonical_structure" if any(structures) else "row",
    }
