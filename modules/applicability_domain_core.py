
import logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)

def ad_build_williams_plot_df(
    y_true,
    y_pred,
    leverage,
    h_star
):
    """
    Формирует таблицу Williams Plot.
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    leverage = np.asarray(leverage, dtype=float)

    residuals = y_true - y_pred

    residual_std = np.std(residuals, ddof=1)

    standardized_residuals = (
        residuals / residual_std if np.isfinite(residual_std) and residual_std > 0
        else np.full_like(residuals, np.nan)
    )

    df = pd.DataFrame({
        "Experimental": y_true,
        "Predicted": y_pred,
        "Residual": residuals,
        "Standardized Residual": standardized_residuals,
        "Leverage h": leverage,
    })

    df["Outside AD"] = df["Leverage h"] > h_star

    standardized = df["Standardized Residual"]
    df["High Residual"] = (standardized.abs() > 3).astype("boolean").where(standardized.notna())

    df["Critical Point"] = (
        df["Outside AD"]
        & df["High Residual"]
    )

    return df
 
import matplotlib.pyplot as plt


def ad_make_williams_plot(
    williams_df,
    h_star
):
    """
    Williams plot.
    """

    fig, ax = plt.subplots(figsize=(7, 5))

    normal = williams_df[
        ~williams_df["Critical Point"]
    ]

    critical = williams_df[
        williams_df["Critical Point"]
    ]

    ax.scatter(
        normal["Leverage h"],
        normal["Standardized Residual"],
        alpha=0.7,
        s=35,
        label="Нормальные точки"
    )

    if len(critical) > 0:
        ax.scatter(
            critical["Leverage h"],
            critical["Standardized Residual"],
            s=60,
            marker="x",
            label="Критические точки"
        )

    ax.axvline(
        h_star,
        linestyle="--",
        linewidth=1.5,
        label=f"h* = {h_star:.3f}"
    )

    ax.axhline(
        3,
        linestyle="--",
        linewidth=1
    )

    ax.axhline(
        -3,
        linestyle="--",
        linewidth=1
    )

    ax.set_xlabel("Leverage h")
    ax.set_ylabel("Standardized residual")

    ax.set_title(
        "Williams Plot"
    )

    ax.set_xlabel(
        "Leverage h"
    )

    ax.set_ylabel(
        "Стандартизованный остаток"
    )

    ax.grid(True, alpha=0.3)

    ax.legend()

    fig.tight_layout()

    return fig 
 
 
def qspr_calculate_leverage_ad(X_train, X_query=None, desc_names=None):
    """Applicability Domain via leverage with rank-aware threshold."""
    X_train = np.asarray(X_train, dtype=float)
    if X_query is None:
        X_query = X_train
    else:
        X_query = np.asarray(X_query, dtype=float)
    if X_train.ndim != 2:
        raise ValueError("X_train must be a 2D matrix.")
    if X_query.ndim != 2:
        raise ValueError("X_query must be a 2D matrix.")
    n, p = X_train.shape
    if not np.isfinite(X_train).all():
        raise ValueError("Leverage AD requires finite descriptors.")
    if n < 2:
        raise ValueError("At least 2 training compounds are required for leverage AD.")
    if X_query.shape[1] != p:
        raise ValueError(
            f"X_query descriptor count ({X_query.shape[1]}) differs from X_train ({p})."
        )
    X_train_aug = np.column_stack([np.ones(n), X_train])
    X_query_aug = np.column_stack([np.ones(X_query.shape[0]), X_query])
    _, singular_values, right_vectors = np.linalg.svd(X_train_aug, full_matrices=False)
    tolerance = singular_values[0] * max(X_train_aug.shape) * np.finfo(float).eps
    retained = singular_values > tolerance
    rank = int(np.count_nonzero(retained))
    coordinates = (X_query_aug @ right_vectors[retained].T) / singular_values[retained]
    leverage = np.sum(coordinates**2, axis=1)
    p_eff = rank
    threshold = 3.0 * p_eff / n
    warnings = []
    if threshold >= 1.0:
        warnings.append("LEVERAGE_THRESHOLD_GE_1_NOT_INFORMATIVE")
    if rank < p + 1:
        warnings.append("DESCRIPTOR_MATRIX_RANK_DEFICIENT")
    # A pseudoinverse discards directions absent from the training span.
    basis = right_vectors[retained]
    residual = np.linalg.norm(X_query_aug - (X_query_aug @ basis.T) @ basis, axis=1)
    tolerance = 1e-8 * np.maximum(1.0, np.linalg.norm(X_query_aug, axis=1))
    status = ["NOT_ASSESSED" if not np.isfinite(h) else "IN_AD" if h <= threshold and r <= tol else "OUT_OF_AD"
              for h, r, tol in zip(leverage, residual, tolerance)]
    return {
        "leverage": leverage,
        "threshold": float(threshold),
        "p": int(p),
        "rank": int(rank),
        "p_eff": int(p_eff),
        "n": int(n),
        "status": status,
        "warnings": warnings,
        # Rank deficiency is reported separately. With a pseudoinverse and a
        # rank-aware threshold, it does not by itself make leverage unusable.
        "informative": bool(threshold < 1.0),
    }


def qspr_make_ad_table(
    X_train,
    smiles,
    y=None,
    original_indices=None,
    desc_names=None
):
    """
    Таблица Applicability Domain для обучающей выборки.
    """
    ad = qspr_calculate_leverage_ad(
        X_train=X_train,
        X_query=None,
        desc_names=desc_names
    )

    n = len(ad["leverage"])

    table = pd.DataFrame({
        "№": range(1, n + 1),
        "Leverage h": ad["leverage"],
        "Порог h*": ad["threshold"],
        "AD-статус": ad["status"],
    })

    if original_indices is not None:
        table.insert(1, "source_index", list(original_indices))

    if smiles is not None:
        insert_pos = 2 if original_indices is not None else 1
        table.insert(insert_pos, "SMILES", list(smiles))

    if y is not None:
        table["Значение свойства"] = np.asarray(y, dtype=float).reshape(-1)

    table["Надёжность по AD"] = table["AD-статус"].map({
        "IN_AD": "inside applicability domain",
        "OUT_OF_AD": "outside applicability domain"
    })
    table["AD informative"] = bool(ad.get("informative", True))
    table["AD warnings"] = "; ".join(ad.get("warnings", []))

    return table, ad

def qspr_count_outside_ad_for_model(model_data):
    """Считает число обучающих веществ вне leverage AD для сохранённой модели."""
    try:
        X_model = model_data.get("X_scaled", None)

        if X_model is None:
            return np.nan, np.nan

        ad = qspr_calculate_leverage_ad(X_train=X_model)
        leverage = np.asarray(ad["leverage"], dtype=float)
        threshold = float(ad["threshold"])
        n_out = int(np.sum(leverage > threshold))
        percent_out = n_out / len(leverage) * 100 if len(leverage) else np.nan
        return n_out, percent_out
    except Exception:
        logger.exception("Could not calculate leverage AD summary for the model.")
        return np.nan, np.nan    

def ad_williams_summary(
    williams_df
):
    return {
        "residual_assessed": int(williams_df["High Residual"].notna().sum()),
        "residual_unassessed": int(williams_df["High Residual"].isna().sum()),
        "total":
            len(williams_df),

        "outside_ad":
            int(
                williams_df["Outside AD"].sum()
            ),

        "high_residual":
            int(
                williams_df["High Residual"].sum()
            ),

        "critical":
            int(
                williams_df["Critical Point"].sum()
            ),
    }
