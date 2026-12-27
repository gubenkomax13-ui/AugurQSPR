#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Augur QSPR

Главный Streamlit-интерфейс.
Расчётные ядра вынесены в модули:
- modules/qspr_core.py
- modules/spectra_core.py
- modules/saod2_core.py

В этом файле находятся:
- загрузка данных;
- интерфейс выбора дескрипторов;
- интерфейс spectra_bank;
- интерфейс SAOD;
- интерфейс обучения/валидации QSPR-моделей.
"""

import os
import hashlib
import glob
import re
import sys
import json
import io
import importlib
import hashlib
import warnings
from datetime import datetime
from copy import deepcopy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from html import escape
import time

import streamlit as st
import streamlit.components.v1 as components
from modules.runtime_mode import qspr_runtime_mode as shared_qspr_runtime_mode

st.set_page_config(
    page_title="Augur QSPR",
    layout="wide",
)


def _repair_stale_streamlit_widget_state():
    """Drop orphaned internal Streamlit widget ids left after UI/env restarts."""
    try:
        from streamlit.runtime.state.session_state_proxy import get_session_state

        raw_state = getattr(get_session_state(), "_state", None)
        if raw_state is None:
            return

        for attr_name in ("_old_state", "_new_session_state"):
            state_dict = getattr(raw_state, attr_name, None)
            if not isinstance(state_dict, dict):
                continue

            for key in list(state_dict.keys()):
                if str(key).startswith("$$WIDGET_ID-"):
                    state_dict.pop(key, None)
    except Exception:
        pass


_repair_stale_streamlit_widget_state()


def _patch_streamlit_width_stretch_compat():
    """Streamlit 1.36 does not accept width='stretch'; map it to use_container_width."""
    for attr_name in ("dataframe", "data_editor"):
        original = getattr(st, attr_name, None)
        if original is None or getattr(original, "_augur_width_patch", False):
            continue

        def wrapper(*args, _original=original, **kwargs):
            if kwargs.get("width") == "stretch":
                kwargs.pop("width", None)
                kwargs.setdefault("use_container_width", True)
            return _original(*args, **kwargs)

        wrapper._augur_width_patch = True
        setattr(st, attr_name, wrapper)


_patch_streamlit_width_stretch_compat()


def gettext(key, **kwargs):
    return t(key, **kwargs)


def set_language(lang):
    return None


def t(key, **kwargs):
    fallback = {
        "install.title": "Augur QSPR installation",
        "install.missing_packages": "Missing or broken packages: {packages}",
        "install.numpy_conflict": "Installed NumPy version is outside the supported range.",
        "install.auto_install_disabled": (
            "Automatic package installation from the interface is disabled: it can break the environment "
            "and does not cover external dependencies such as Java for PaDEL, Julia for PySR, or xTB system libraries."
        ),
        "install.missing_required_command": "Install only the missing required packages:",
        "install.optional_extensions_command": "Optional extensions are installed separately when needed:",
        "install.requirements_files_hint": (
            "Use requirements.txt, requirements-local.txt, requirements-full.txt, "
            "or environment-local.yml for local/full installations "
            "from a terminal or deployment installer."
        ),
        "install.restart_required": (
            "After installing packages, restart the Streamlit/Python process so the app can load the new environment."
        ),
        "install.streamlit_missing_hint": (
            "If Streamlit itself is missing, run the external installer or install dependencies from the terminal."
        ),
    }.get(str(key), str(key))
    try:
        return fallback.format(**kwargs)
    except Exception:
        return fallback


def load_language(lang):
    return {}


def validate_translation_keys(root):
    return []

SUPPORTED_LANGS = ("ru", "en", "kk")
AUGUR_GITHUB_URL = "https://github.com/gubenkomax13-ui/AugurQSPR"
ONLINE_LOCK_MESSAGE = (
    "Эта функция показана как возможность полной локальной версии Augur QSPR, "
    "но в публичном онлайн-режиме она отключена для безопасности и стабильности."
)
ONLINE_MAX_UPLOAD_MB = 5
ONLINE_MAX_DATA_ROWS = 1000


def qspr_norm_column_name(name):
    text = str(name or "").strip().lower()
    text = re.sub(r"[\s\-\./\\]+", "_", text)
    text = re.sub(r"[^0-9a-zа-яё_]+", "", text)
    return text.strip("_")


def qspr_pick_columns_by_aliases(columns, aliases):
    aliases_norm = {qspr_norm_column_name(item) for item in aliases}
    exact = [col for col in columns if qspr_norm_column_name(col) in aliases_norm]
    contains = [
        col for col in columns
        if col not in exact
        and any(alias in qspr_norm_column_name(col) for alias in aliases_norm if len(alias) >= 4)
    ]
    return exact + contains


QSPR_SMILES_ALIASES = [
    "SMILES", "smiles", "canonical_smiles", "Canonical SMILES",
    "canonical_SMILES", "can_smiles", "mol_smiles", "input_smiles",
    "structure_smiles", "isomeric_smiles",
]

QSPR_PROPERTY_ALIASES = [
    "activity", "value", "property", "property_value", "response",
    "target", "y", "ic50", "ec50", "ki", "kd", "pic50", "pec50",
    "pki", "pkd", "affinity", "potency", "inhibition", "effect",
    "bp", "bp exp", "bp_exp", "boiling point", "boiling_point",
    "boilingpoint", "температура кипения", "темп кипения", "т кип",
    "свойство", "активность", "значение", "ответ",
]

QSPR_OPTIONAL_COLUMN_ALIASES = {
    "name": ["name", "compound_name", "molecule_name", "title", "название", "имя"],
    "compound_id": ["compound_id", "compoundid", "cid", "id", "mol_id", "molecule_id", "compound"],
    "series_id": ["series_id", "series", "chemical_series", "ряд", "серия"],
    "scaffold_id": ["scaffold_id", "scaffold", "core", "каркас", "скаффолд"],
    "assay_id": ["assay_id", "assay", "assay_name", "protocol", "method", "experiment", "context", "метод", "анализ"],
    "target_name": ["target_name", "target name", "biological_target", "protein", "gene", "мишень", "таргет"],
    "endpoint_type": ["endpoint_type", "endpoint", "activity_type", "standard_type", "measure", "тип_активности"],
    "activity_unit": ["activity_unit", "unit", "units", "standard_units", "standard_unit", "единица", "единицы"],
    "source": ["source", "dataset", "origin", "reference", "источник"],
    "batch": ["batch", "batch_id", "lot", "серия_измерений", "партия"],
    "reference_compound": ["reference_compound", "control", "standard_compound", "reference", "референс"],
}

QSPR_EXPERIMENT_CONTEXT_FIELDS = ["target_name", "endpoint_type", "activity_unit", "assay_id", "source", "batch"]
QSPR_UNIT_FACTORS_TO_MOLAR = {
    "m": 1.0,
    "mol_l": 1.0,
    "mol/l": 1.0,
    "molar": 1.0,
    "mm": 1e-3,
    "mmol_l": 1e-3,
    "mmol/l": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "umol_l": 1e-6,
    "umol/l": 1e-6,
    "nm": 1e-9,
    "nmol_l": 1e-9,
    "nmol/l": 1e-9,
    "pm": 1e-12,
    "pmol_l": 1e-12,
    "pmol/l": 1e-12,
}


QSPR_NO_ACTIVITY_TRANSFORM = "без преобразования"
QSPR_NEG_LOG10_TRANSFORM = "-log10(value в mol/L)"
QSPR_ALREADY_TRANSFORMED_ACTIVITY = "пользовательская уже преобразованная шкала"
QSPR_INTERPRET_HIGHER_ACTIVITY = "большее значение обычно соответствует большей активности"
QSPR_INTERPRET_LOWER_ACTIVITY = "меньшее значение обычно соответствует большей активности"
QSPR_INTERPRET_NUMERIC_ONLY = "направление активности неприменимо; анализировать только числовое изменение"


def qspr_infer_property_interpretation(property_col):
    norm = qspr_norm_column_name(property_col)
    compact = norm.replace("_", "")

    higher_markers = ["pic50", "pki", "pkd", "pec50"]
    lower_markers = ["ic50", "ki", "kd", "ec50"]
    physchem_markers = [
        "bp", "bpexp", "boilingpoint", "boilingtemperature",
        "mp", "mpexp", "meltingpoint", "density", "logp",
        "clogp", "solubility",
    ]

    if any(marker in compact for marker in higher_markers):
        return {
            "kind": "activity",
            "label": t("property_interpretation.label_activity"),
            "interpretation": QSPR_INTERPRET_HIGHER_ACTIVITY,
            "message": t("property_interpretation.message_higher_activity", col=property_col),
        }
    import re
    tokens = re.findall(r"[a-z]+[0-9]*|[0-9]+", norm.lower())
    if any(marker in tokens for marker in lower_markers):
        return {
            "kind": "activity",
            "label": t("property_interpretation.label_activity"),
            "interpretation": QSPR_INTERPRET_LOWER_ACTIVITY,
            "message": t("property_interpretation.message_lower_activity", col=property_col),
        }
    if any(marker in compact for marker in physchem_markers):
        return {
            "kind": "physchem",
            "label": t("property_interpretation.label_physchem"),
            "interpretation": QSPR_INTERPRET_NUMERIC_ONLY,
            "message": t("property_interpretation.message_physchem", col=property_col),
        }
    return {
        "kind": "numeric",
        "label": t("property_interpretation.label_numeric"),
        "interpretation": QSPR_INTERPRET_NUMERIC_ONLY,
        "message": t("property_interpretation.message_numeric"),
    }


def qspr_show_property_interpretation_block(property_col, key_prefix):
    info = qspr_infer_property_interpretation(property_col)
    st.subheader(t("property_interpretation.title"))
    st.markdown(t("property_interpretation.property_type", label=info["label"]))
    st.markdown(t("property_interpretation.selected_property", col=property_col))
    st.info(info["message"])
    if info["kind"] == "activity":
        st.caption(t("property_interpretation.auto_detected_caption"))

    interpretation = info["interpretation"]
    transform_mode = QSPR_NO_ACTIVITY_TRANSFORM

    with st.expander(t("property_interpretation.advanced_settings"), expanded=False):
        if info["kind"] == "activity":
            override = st.checkbox(
                t("property_interpretation.override_checkbox"),
                value=False,
                key=f"{key_prefix}_override_property_interpretation",
            )
            if override:
                interpretation = st.radio(
                    t("property_interpretation.interpretation_radio"),
                    [
                        QSPR_INTERPRET_HIGHER_ACTIVITY,
                        QSPR_INTERPRET_LOWER_ACTIVITY,
                        QSPR_INTERPRET_NUMERIC_ONLY,
                    ],
                    format_func=lambda value: {
                        QSPR_INTERPRET_HIGHER_ACTIVITY: t("property_interpretation.interpret_higher_activity"),
                        QSPR_INTERPRET_LOWER_ACTIVITY: t("property_interpretation.interpret_lower_activity"),
                        QSPR_INTERPRET_NUMERIC_ONLY: t("property_interpretation.interpret_numeric_only"),
                    }.get(value, value),
                    key=f"{key_prefix}_property_interpretation_override",
                )
            transform_mode = st.selectbox(
                t("property_interpretation.activity_transform"),
                [
                    QSPR_NO_ACTIVITY_TRANSFORM,
                    QSPR_NEG_LOG10_TRANSFORM,
                    QSPR_ALREADY_TRANSFORMED_ACTIVITY,
                ],
                format_func=lambda value: {
                    QSPR_NO_ACTIVITY_TRANSFORM: t("property_interpretation.transform_none"),
                    QSPR_NEG_LOG10_TRANSFORM: t("property_interpretation.transform_neg_log10"),
                    QSPR_ALREADY_TRANSFORMED_ACTIVITY: t("property_interpretation.transform_already"),
                }.get(value, value),
                key=f"{key_prefix}_activity_transform",
            )
        else:
            st.caption(t("property_interpretation.transform_hidden_caption"))

    return interpretation, transform_mode, info


def qspr_detect_optional_columns(df):
    if not isinstance(df, pd.DataFrame):
        return {}
    detected = {}
    for field, aliases in QSPR_OPTIONAL_COLUMN_ALIASES.items():
        matches = qspr_pick_columns_by_aliases(df.columns, aliases)
        if field == "source":
            matches = [col for col in matches if qspr_norm_column_name(col) not in {"source_index", "source_row"}]
        if matches:
            detected[field] = matches[0]
    return detected


def qspr_ensure_record_ids(df):
    if not isinstance(df, pd.DataFrame):
        return df
    out = df.copy()
    if "row_position" not in out.columns:
        out["row_position"] = np.arange(len(out), dtype=int)
    if "source_index" not in out.columns:
        out["source_index"] = list(out.index)
    if "source_row" not in out.columns:
        out["source_row"] = out["source_index"]
    if "record_id" not in out.columns:
        out["record_id"] = [
            f"record_{int(i) + 1:06d}"
            for i in range(len(out))
        ]
    if "compound_id" not in out.columns:
        out["compound_id"] = out["record_id"].astype(str)
    return out


def qspr_context_columns(df, detected=None):
    detected = detected or qspr_detect_optional_columns(df)
    context = {}
    for field in QSPR_EXPERIMENT_CONTEXT_FIELDS:
        if field not in detected or detected[field] not in df.columns:
            continue
        col = detected[field]
        context[field] = col
    return context


def qspr_context_diversity(df, context_cols):
    rows = []
    for field, col in context_cols.items():
        values = df[col].dropna().astype(str).str.strip()
        values = values[values != ""]
        unique_values = sorted(values.unique().tolist())
        if len(unique_values) > 1:
            rows.append({
                "context_field": field,
                "column": col,
                "unique_values": len(unique_values),
                "examples": "; ".join(unique_values[:8]),
            })
    return pd.DataFrame(rows)


def qspr_apply_context_selectors(df, context_cols, key_prefix):
    filtered = df.copy()
    selected = {}

    if not context_cols:
        return filtered, selected

    st.caption(t("common.experimental_context"))
    selector_cols = st.columns(2)
    for i, (field, col) in enumerate(context_cols.items()):
        values = (
            filtered[col]
            .dropna()
            .astype(str)
            .str.strip()
        )
        options = sorted([value for value in values.unique().tolist() if value])
        if not options:
            continue
        with selector_cols[i % 2]:
            choice = st.selectbox(
                f"{field}: {col}",
                ["Все значения"] + options,
                key=f"{key_prefix}_{field}_{qspr_norm_column_name(col)}",
            )
        if choice != "Все значения":
            filtered = filtered[filtered[col].astype(str).str.strip() == choice].copy()
            selected[field] = choice

    return filtered, selected


def qspr_make_experimental_group_key(df, context_cols):
    cols = [col for col in context_cols.values() if col in df.columns]
    if not cols:
        return pd.Series(["all"] * len(df), index=df.index)
    import json
    return df[cols].fillna("").astype(str).apply(lambda row: json.dumps(row.tolist(), ensure_ascii=False), axis=1)


def qspr_unit_factor_to_molar(unit):
    raw = str(unit or "").strip()
    norm = raw.lower().replace("µ", "u").replace("μ", "u")
    norm = norm.replace(" ", "").replace("·", "*")
    norm = norm.replace("mol/l", "mol/l")
    norm_key = qspr_norm_column_name(norm)
    for key, factor in QSPR_UNIT_FACTORS_TO_MOLAR.items():
        if qspr_norm_column_name(key) == norm_key or norm == key:
            return factor
    return None


def qspr_transform_activity_values(df, property_col, transform_mode, unit_col=None, constant_unit=None):
    out = df.copy()
    transform_mode_norm = str(transform_mode or "").strip()
    no_transform_modes = {
        QSPR_NO_ACTIVITY_TRANSFORM,
        QSPR_ALREADY_TRANSFORMED_ACTIVITY,
        "без преобразования",
        "пользовательская уже преобразованная шкала",
    }
    neg_log_modes = {
        QSPR_NEG_LOG10_TRANSFORM,
        "-log10(value в mol/L)",
    }
    if transform_mode_norm in no_transform_modes:
        return out, property_col, None
    if transform_mode_norm not in neg_log_modes:
        return out, property_col, None

    values = pd.to_numeric(
        out[property_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )

    if unit_col and unit_col in out.columns:
        units = out[unit_col].dropna().astype(str).str.strip()
        units = units[units != ""].unique().tolist()
        if len(units) != 1:
            raise ValueError("Для -log10 преобразования выберите одну экспериментальную группу с одной единицей активности.")
        unit = units[0]
    else:
        unit = constant_unit

    factor = qspr_unit_factor_to_molar(unit)
    if factor is None:
        raise ValueError(f"Неизвестная или неподдержанная единица активности для -log10: {unit}")

    molar_values = values * factor
    invalid = molar_values.notna() & (molar_values <= 0)
    if invalid.any():
        raise ValueError("-log10 преобразование невозможно для нулевых или отрицательных значений активности.")

    transformed_col = f"{property_col}__neg_log10_mol_l"
    out[transformed_col] = -np.log10(molar_values)
    return out, transformed_col, unit


def qspr_duplicate_policy_report(df, target_col, structure_col="_qspr_inchikey", context_cols=None):
    if df is None or df.empty or structure_col not in df.columns:
        return pd.DataFrame()

    context_cols = [col for col in (context_cols or []) if col in df.columns]
    rows = []
    work = df.copy()
    valid = work[structure_col].astype(str).str.strip() != ""

    for structure_key, group in work.loc[valid].groupby(structure_col, dropna=False):
        if len(group) <= 1:
            continue

        target_values = (
            pd.to_numeric(group[target_col], errors="coerce")
            if target_col in group.columns else pd.Series(dtype=float)
        )
        n_target_values = int(target_values.dropna().nunique())
        n_contexts = 1
        if context_cols:
            n_contexts = int(
                group[context_cols].fillna("").astype(str).agg(" | ".join, axis=1).nunique()
            )

        exact_cols = [
            col for col in group.columns
            if not str(col).startswith("_qspr_")
        ]
        n_exact_rows = int(group[exact_cols].drop_duplicates().shape[0]) if exact_cols else len(group)

        canonical_unique = int(group.get("_qspr_canonical_smiles", pd.Series(dtype=str)).astype(str).nunique())
        parent_unique = int(group.get("_qspr_parent_smiles", pd.Series(dtype=str)).astype(str).nunique())
        input_unique = int(group.get("_qspr_input_smiles", pd.Series(dtype=str)).astype(str).nunique())

        if n_contexts > 1:
            duplicate_type = "same_structure_different_experimental_context"
        elif n_target_values > 1:
            duplicate_type = "same_structure_different_property"
        elif n_exact_rows == 1:
            duplicate_type = "exact_duplicate"
        elif canonical_unique == 1 and parent_unique <= 1 and input_unique <= 1:
            duplicate_type = "same_structure_same_property"
        else:
            duplicate_type = "same_inchikey_different_representation"

        rows.append({
            "structure_key": structure_key,
            "n_records": int(len(group)),
            "duplicate_type": duplicate_type,
            "n_unique_property_values": n_target_values,
            "n_experimental_contexts": n_contexts,
            "n_canonical_smiles": canonical_unique,
            "n_parent_smiles": parent_unique,
            "n_input_smiles": input_unique,
            "row_indices": "; ".join(map(str, group.index.tolist()[:20])),
        })

    return pd.DataFrame(rows)


def qspr_apply_duplicate_policy(df, target_col, policy, context_cols=None):
    if df is None or df.empty or "_qspr_inchikey" not in df.columns:
        return df, pd.DataFrame()

    report = qspr_duplicate_policy_report(
        df,
        target_col=target_col,
        structure_col="_qspr_inchikey",
        context_cols=context_cols,
    )

    policy = str(policy or "").strip().lower()
    if policy in {"не удалять", "оставить все измерения", "keep_all"}:
        return df.copy(), report

    work = df.copy()
    valid = work["_qspr_inchikey"].astype(str).str.strip() != ""

    if policy in {"удалить только точные дубликаты", "exact"}:
        non_private_cols = [col for col in work.columns if not str(col).startswith("_qspr_")]
        if non_private_cols:
            work = work.drop_duplicates(subset=non_private_cols, keep="first")
        return work.reset_index(drop=True), report

    group_cols = ["_qspr_inchikey"]
    if policy in {"разделить по assay/context", "assay"}:
        group_cols.extend([col for col in (context_cols or []) if col in work.columns])

    passthrough = work.loc[~valid].copy()
    grouped = work.loc[valid].copy()
    rows = []

    for _, group in grouped.groupby(group_cols, dropna=False, sort=False):
        row = group.iloc[0].copy()
        if target_col in group.columns:
            values = pd.to_numeric(group[target_col], errors="coerce")
            if policy in {"усреднить", "mean"}:
                row[target_col] = float(values.mean()) if values.notna().any() else np.nan
            else:
                row[target_col] = float(values.median()) if values.notna().any() else np.nan
        row["_qspr_duplicate_records_merged"] = int(len(group))
        rows.append(row)

    collapsed = pd.DataFrame(rows)
    out = pd.concat([passthrough, collapsed], ignore_index=True, sort=False)
    return out.reset_index(drop=True), report


def _normalize_lang_code(value):
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""

    value = str(value or "").strip().lower()
    if not value:
        return None

    for item in value.split(","):
        code = item.split(";", 1)[0].strip().lower()
        base_code = code.split("-", 1)[0]
        if base_code in SUPPORTED_LANGS:
            return base_code

    return None


def _query_param_lang():
    try:
        return _normalize_lang_code(st.query_params.get("lang"))
    except Exception:
        return None


def _browser_lang():
    context = getattr(st, "context", None)
    if context is None:
        return None

    for attr_name in ("locale", "language"):
        lang = _normalize_lang_code(getattr(context, attr_name, None))
        if lang:
            return lang

    headers = getattr(context, "headers", {}) or {}
    try:
        accept_language = headers.get("accept-language") or headers.get("Accept-Language")
    except AttributeError:
        accept_language = None

    return _normalize_lang_code(accept_language)


def _remember_lang_in_url(lang):
    try:
        st.query_params["lang"] = lang
    except Exception:
        pass


def _qspr_bool_setting(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None

    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return None


def qspr_is_online_streamlit_version():
    return False


def qspr_runtime_mode():
    """The local-dev branch always runs as the full local application."""
    return "local"


def qspr_is_online_mode():
    return False


def qspr_online_lock_notice(feature_name=""):
    return None


def qspr_show_online_demo_notice():
    return None


query_lang = _query_param_lang()
if query_lang and st.session_state.get("lang") != query_lang:
    st.session_state.lang = query_lang
    st.session_state.lang_from_url = True
elif "lang" not in st.session_state:
    initial_lang = _browser_lang() or "ru"
    st.session_state.lang = initial_lang
    st.session_state.lang_auto_detected = initial_lang

set_language(st.session_state.lang)

translation_key_issues = validate_translation_keys(
    os.path.dirname(os.path.abspath(__file__))
)

# ------------------------------------------------------------------
# Проверка обязательных пакетов до тяжёлых импортов

FULL_REQUIRED_PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    "rdkit": "rdkit",
    "scikit-learn": "sklearn",
    "joblib": "joblib",
    "seaborn": "seaborn",
    "scipy": "scipy",
    "Pillow": "PIL",
    "openpyxl": "openpyxl",
}

REQUIRED_PACKAGES = FULL_REQUIRED_PACKAGES

OPTIONAL_PACKAGES = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "pysr": "pysr",
    "mordred": "mordred",
    "padelpy": "padelpy",
    "shap": "shap",
    "jcamp": "jcamp",
    "xtb": "xtb",
}


def classify_import_failure(import_name, exc):
    message = str(exc) or exc.__class__.__name__
    lower = message.lower()
    if importlib.util.find_spec(import_name) is None:
        return "not installed"
    if isinstance(exc, OSError):
        if any(token in lower for token in ["dll", "shared object", "cannot open", "library"]):
            return "runtime dependency missing"
        return "binary incompatibility"
    if any(token in lower for token in ["numpy.dtype size changed", "binary incompat", "abi"]):
        return "binary incompatibility"
    if isinstance(exc, ImportError):
        return "runtime dependency missing"
    return "import failed"


def check_packages(packages):
    missing = []
    diagnostics = []

    for pkg_key, pkg_info in packages.items():
        if isinstance(pkg_info, tuple):
            import_name = pkg_info[0]
        else:
            import_name = pkg_info

        try:
            importlib.import_module(import_name)
            diagnostics.append({
                "package": pkg_key,
                "import_name": import_name,
                "status": "ok",
                "details": "",
            })
        except ModuleNotFoundError as exc:
            status = "not installed" if getattr(exc, "name", "") == import_name else "runtime dependency missing"
            label = f"{pkg_key} ({status}: {exc})"
            missing.append(label)
            diagnostics.append({
                "package": pkg_key,
                "import_name": import_name,
                "status": status,
                "details": str(exc),
            })
        except Exception as exc:
            status = classify_import_failure(import_name, exc)
            label = f"{pkg_key} ({status}: {exc})"
            missing.append(label)
            diagnostics.append({
                "package": pkg_key,
                "import_name": import_name,
                "status": status,
                "details": str(exc),
            })

    return missing, diagnostics


missing_required, required_import_diagnostics = check_packages(REQUIRED_PACKAGES)

numpy_conflict = False
numpy_version_details = ""

xtb_python_available = False
xtb_python_status = {}

try:
    import numpy as _np_check

    try:
        from packaging.version import Version
        numpy_version = Version(str(_np_check.__version__))
        numpy_supported = Version("1.23") <= numpy_version < Version("3.0")
    except Exception:
        version_parts = str(_np_check.__version__).split(".")
        numpy_supported = (
            len(version_parts) >= 2
            and version_parts[0].isdigit()
            and version_parts[1].isdigit()
            and (
                (int(version_parts[0]) == 1 and int(version_parts[1]) >= 23)
                or int(version_parts[0]) == 2
            )
        )
    if not numpy_supported:
        numpy_conflict = True
        numpy_version_details = f"installed numpy={_np_check.__version__}; required >=1.23,<3.0"
        if "numpy" not in missing_required:
            missing_required.append("numpy")
except ImportError:
    numpy_conflict = True
    numpy_version_details = "numpy is not importable; required >=1.23,<3.0"
    if "numpy" not in missing_required:
        missing_required.append("numpy")

if missing_required or numpy_conflict:
    st.title(t('install.title'))

    if missing_required:
        st.error(t('install.missing_packages', packages=', '.join(missing_required)))
        failed_import_diagnostics = [
            row for row in required_import_diagnostics
            if row.get("status") != "ok"
        ]
        if failed_import_diagnostics:
            st.dataframe(
                failed_import_diagnostics,
                width="stretch",
                hide_index=True,
            )

    if numpy_conflict:
        st.error(t('install.numpy_conflict'))
        if numpy_version_details:
            st.code(numpy_version_details)

    st.warning(t("install.auto_install_disabled"))
    missing_required_packages = [
        str(item).split(" (", 1)[0]
        for item in missing_required
        if str(item).split(" (", 1)[0] != "numpy"
    ]
    if numpy_conflict and "numpy" not in missing_required_packages:
        missing_required_packages.append("numpy")
    if missing_required_packages:
        st.markdown(t("install.missing_required_command"))
        st.code(
            f"{sys.executable} -m pip install " + " ".join(missing_required_packages),
            language="bash",
        )
    st.markdown(t("install.optional_extensions_command"))
    st.code(
        f"{sys.executable} -m pip install xgboost lightgbm catboost\n"
        f"{sys.executable} -m pip install mordred padelpy shap jcamp\n"
        f"{sys.executable} -m pip install pysr xtb",
        language="bash",
    )
    st.info(t("install.requirements_files_hint"))

    st.warning(t("install.restart_required"))
    st.info(t("install.streamlit_missing_hint"))
    st.stop()

# ------------------------------------------------------------------
# Основные импорты

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from modules import applicability_domain_core
from modules import data_quality_core
from modules import descriptor_coverage_options
from modules.methodology_generator import generate_methodology_text
from modules.module_explain_ui import render_module_explanation
from modules.module_registry import module_overview_markdown
from modules.report_generator import generate_full_report
from modules.save_model_ui import render_verified_model_save
from modules.validation_ui import render_validation_section
from modules.error_analysis_ui import render_error_analysis_section
from modules.comparison_ui import render_model_comparison_section
from modules.diagnostics_ui import render_model_diagnostics_section
from modules.installation_diagnostics_ui import render_installation_diagnostics_section
from modules.training_ui import render_auto_selection_settings, render_training_section
from modules.report_ui import render_report_section
from modules.statistics_summary_ui import render_final_statistics_summary
from modules.chemical_diversity_ui import render_chemical_diversity_section
from modules.model_catalog import MODEL_GROUP_LINEAR, get_model_group, normalize_runtime_name
from modules.training_ui import MODEL_GROUP_TREE_ENSEMBLES
from modules.analysis_state import (
    ALGORITHM_VERSIONS,
    analysis_config_from_session,
    analysis_config_to_dict,
    analysis_result_hash,
    attach_result_cache_metadata,
    cached_result_is_current,
    dataset_signature,
    ensure_analysis_bundle,
    reset_analysis_nodes,
    sync_analysis_bundle_from_session,
    update_analysis_bundle,
)
from modules.system_error_log import log_exception as augur_log_exception
from modules.system_error_log import log_message as augur_log_message
from modules.i18n import (
    gettext,
    set_language,
    t,
    load_language,
    validate_translation_keys,
)

query_lang = _query_param_lang()
if query_lang and st.session_state.get("lang") != query_lang:
    st.session_state.lang = query_lang
    st.session_state.lang_from_url = True
elif "lang" not in st.session_state:
    initial_lang = _browser_lang() or "ru"
    st.session_state.lang = initial_lang
    st.session_state.lang_auto_detected = initial_lang

set_language(st.session_state.lang)

@st.cache_data(show_spinner=False)
def _cached_validate_translation_keys(project_root):
    return validate_translation_keys(project_root)


translation_key_issues = {}
if _qspr_bool_setting(os.environ.get("AUGUR_VALIDATE_TRANSLATIONS")):
    translation_key_issues = _cached_validate_translation_keys(
        os.path.dirname(os.path.abspath(__file__))
    )

warnings.filterwarnings(
    "ignore",
    message="`sklearn\\.utils\\.parallel\\.delayed` should be used with "
    "`sklearn\\.utils\\.parallel\\.Parallel`.*",
    category=UserWarning,
)


def _streamlit_table_value_to_text(value):
    if value is None:
        return value

    try:
        if pd.isna(value):
            return value
    except (TypeError, ValueError):
        pass

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        for encoding in ("utf-8", "cp1251"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                pass
        return raw.hex()

    return str(value)


def _streamlit_safe_table_data(data):
    if not isinstance(data, pd.DataFrame):
        return data

    safe = data.copy()

    for col in safe.columns:
        series = safe[col]
        if series.dtype != "object":
            continue

        non_null = series.dropna()
        if non_null.empty:
            continue

        type_names = {
            type(value).__name__
            for value in non_null.head(200).to_numpy(dtype=object)
        }
        has_bytes = any(
            isinstance(value, (bytes, bytearray, memoryview))
            for value in non_null.head(200).to_numpy(dtype=object)
        )

        if has_bytes or len(type_names) > 1:
            safe[col] = series.map(_streamlit_table_value_to_text)

    return safe


def _safe_histplot_legacy_unused(ax, data, bins=30, kde=False, **kwargs):
    """
    Безопасная гистограмма: очищает данные, ограничивает выбросы,
    строит через ax.hist с фиксированным числом бинов.
    """
    # Преобразуем в numpy массив и очищаем
    d = np.asarray(data)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return
    # Ограничиваем 1% и 99% перцентилями
    q01, q99 = np.percentile(d, [1, 99])
    if q99 > q01:
        d = d[(d >= q01) & (d <= q99)]
    if len(d) == 0:
        return
    # Строим гистограмму
    ax.hist(d, bins=bins, **kwargs)
    # Опционально добавляем KDE
    if kde:
        try:
            from scipy.stats import gaussian_kde
            kde_obj = gaussian_kde(d)
            x_grid = np.linspace(d.min(), d.max(), 200)
            # Масштабируем KDE к высоте гистограммы (приблизительно)
            bin_width = (d.max() - d.min()) / bins
            ax.plot(x_grid, kde_obj(x_grid) * len(d) * bin_width,
                    'r-', linewidth=2, label='KDE')
            ax.legend()
        except Exception as exc:
            return {"kde_status": "failed", "kde_reason": str(exc)}

def safe_histplot(
    ax,
    data,
    bins=30,
    kde=False,
    trim_extremes_only_for_plot=False,
    lower_percentile=1.0,
    upper_percentile=99.0,
    **kwargs,
):
    """Plot a histogram and return diagnostics about visual trimming and KDE."""
    result = {
        "n_input": 0,
        "n_plotted": 0,
        "trimmed_count": 0,
        "trimmed": False,
        "trim_range": None,
        "kde_status": "not_requested" if not kde else "not_run",
        "kde_reason": "",
    }
    d = np.asarray(data)
    d = d[np.isfinite(d)]
    result["n_input"] = int(len(d))
    if len(d) == 0:
        result["kde_status"] = "skipped"
        result["kde_reason"] = "no finite values"
        return result
    if trim_extremes_only_for_plot:
        q_low, q_high = np.percentile(d, [float(lower_percentile), float(upper_percentile)])
        if q_high > q_low:
            before_trim = len(d)
            d = d[(d >= q_low) & (d <= q_high)]
            result["trimmed"] = True
            result["trimmed_count"] = int(before_trim - len(d))
            result["trim_range"] = (float(q_low), float(q_high))
    if len(d) == 0:
        result["kde_status"] = "skipped"
        result["kde_reason"] = "all values hidden by visual trimming"
        return result
    result["n_plotted"] = int(len(d))
    ax.hist(d, bins=bins, **kwargs)
    if kde:
        try:
            from scipy.stats import gaussian_kde
            if len(d) < 2:
                raise ValueError("KDE requires at least two values")
            if np.nanstd(d) <= 1e-12:
                raise ValueError("KDE is undefined for nearly identical values")
            kde_obj = gaussian_kde(d)
            x_grid = np.linspace(d.min(), d.max(), 200)
            bin_width = (d.max() - d.min()) / bins
            ax.plot(x_grid, kde_obj(x_grid) * len(d) * bin_width,
                    'r-', linewidth=2, label='KDE')
            ax.legend()
            result["kde_status"] = "ok"
        except Exception as exc:
            result["kde_status"] = "failed"
            result["kde_reason"] = str(exc)
    return result


from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2, norm

from rdkit import Chem
try:
    from rdkit.Chem import Draw
    rdkit_draw_available = True
except Exception:
    Draw = None
    rdkit_draw_available = False
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import joblib

try:
    import shap

    shap_available = True
except Exception:
    shap_available = False

if translation_key_issues:
    with st.sidebar.expander(t("i18n.expander_title"), expanded=False):
        st.warning(t("i18n.missing_keys_warning"))
        for issue_lang, issue_keys in translation_key_issues.items():
            st.code(
                f"{issue_lang}: " + "\n".join(issue_keys),
                language=None,
            )

# ------------------------------------------------------------------
# Подключение модулей Augur QSPR

try:
    for _secret_key in [
        "AUGUR_SPECTRA_INDEX_URL",
        "AUGUR_SPECTRA_INDEX_FILE_ID",
        "AUGUR_SPECTRA_MANIFEST_URL",
        "AUGUR_SPECTRA_MANIFEST_FILE_ID",
        "AUGUR_SPECTRA_SEARCH_CACHE_URL",
        "AUGUR_SPECTRA_SEARCH_CACHE_FILE_ID",
        "AUGUR_SPECTRA_BANK_FOLDER_URL",
        "AUGUR_SPECTRA_BANK_FOLDER_ID",
        "AUGUR_GOOGLE_DRIVE_API_KEY",
    ]:
        try:
            _secret_value = st.secrets.get(_secret_key, "")
        except Exception:
            _secret_value = ""

        if _secret_value:
            os.environ.setdefault(_secret_key, str(_secret_value))

    from modules import descriptor_bank_core
    from modules import descriptor_importance_core
    from modules import error_analysis_core
    from modules import prognostic_model_core
    from modules import qspr_core
    from modules import saod2_core
    from modules import spectra_core as spectra_core_module
    from modules import structural_filter_core

    xtb_python_available = bool(getattr(qspr_core, "xtb_python_available", False))
    xtb_python_status = getattr(qspr_core, "xtb_python_status", {})

    SPECTRA_BANK_DIR = spectra_core_module.SPECTRA_BANK_DIR
    SPECTRA_IR_RAW_DIR = spectra_core_module.SPECTRA_IR_RAW_DIR
    SPECTRA_IR_PROCESSED_DIR = spectra_core_module.SPECTRA_IR_PROCESSED_DIR
    SPECTRA_MASS_RAW_DIR = spectra_core_module.SPECTRA_MASS_RAW_DIR
    SPECTRA_MASS_PROCESSED_DIR = spectra_core_module.SPECTRA_MASS_PROCESSED_DIR

    try:
        from modules import morfeus_descriptor_core
        morfeus_available, morfeus_import_error = morfeus_descriptor_core.morfeus_is_available()
    except Exception as morfeus_e:
        morfeus_descriptor_core = None
        morfeus_available = False
        morfeus_import_error = str(morfeus_e)

    try:
        from modules import dscribe_descriptor_core
        dscribe_available, dscribe_import_error = dscribe_descriptor_core.dscribe_is_available()
    except Exception as dscribe_e:
        dscribe_descriptor_core = None
        dscribe_available = False
        dscribe_import_error = str(dscribe_e)

except Exception as e:
    augur_log_exception(
        module="qspr_app",
        function="module_imports",
        exc=e,
        run_context={"augur_mode": os.environ.get("AUGUR_MODE", ""), "python": sys.version.split()[0]},
    )
    st.error(t('modules.import_error'))
    st.exception(e)
    st.stop()

# ------------------------------------------------------------------
# Константы приложения

RESULTS_DIR = "results"
DATA_BANK_FILE = "data_bank.csv"
DATA_BANK_DUPLICATE_POLICY_DEFAULT = "overwrite_new"
HELP_DIR = "help"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(HELP_DIR, exist_ok=True)

def load_help_markdown(filename):
    """
    Читает markdown-файл из папки help.
    """
    help_path = os.path.join(HELP_DIR, filename)

    if not os.path.exists(help_path):
        return t('help.file_not_found', path=help_path)

    with open(help_path, "r", encoding="utf-8") as f:
        return f.read()

# ------------------------------------------------------------------
# CSS

st.markdown(
    """
<style>
    button[data-testid="stTabButton"] {
        font-size: 22px !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
    }

    button[data-baseweb="tab"] {
        font-size: 22px !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
    }

    div[data-testid="stTabs"] button {
        font-size: 22px !important;
    }

    .stTabs [role="tab"] {
        font-size: 22px !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] {
        min-width: 320px !important;
        width: 320px !important;
    }

    section[data-testid="stSidebar"] > div {
        min-width: 320px !important;
        width: 320px !important;
    }

    /* Streamlit keeps the sidebar section in the DOM when collapsed. Do not
       let the expanded-width override leave a clipped strip on the canvas. */
    section[data-testid="stSidebar"][aria-expanded="false"],
    section[data-testid="stSidebar"][aria-expanded="false"] > div {
        min-width: 0 !important;
        width: 0 !important;
    }

    section[data-testid="stSidebar"] * {
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        word-break: normal !important;
    }

    section[data-testid="stSidebar"] button {
        min-height: auto !important;
        height: auto !important;
    }

    .tool-badge {
        display: inline-block;
        background: linear-gradient(90deg, #064e3b, #022c22);
        color: white;
        border: 1px solid #047857;
        border-radius: 999px;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 15px;
        margin-top: 14px;
        margin-bottom: 4px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.18);
        letter-spacing: 0.2px;
    }
    .label-tooltip {
        display: inline-block;
        font-size: 14px;
        font-weight: 700;
        margin-bottom: 6px;
        color: inherit;
        cursor: help;
        border-bottom: 1px dotted rgba(180, 180, 180, 0.8);
    }

    .label-tooltip:hover {
        color: #7dd3fc;
        border-bottom-color: #7dd3fc;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# UI helpers

def render_tool_badge(label=None):
    st.markdown(
        f'<div class="tool-badge">{escape(label or t("data_prep.tool_badge"))}</div>',
        unsafe_allow_html=True
    )


def show_molecule_viewer(data, target_col, smiles_col="SMILES"):
    """
    Просмотр молекулярных структур по SMILES.
    Показывает сетку молекул с подписями.
    """
    if data is None or data.empty:
        st.info(t('molecule_viewer.no_data'))
        return

    if smiles_col not in data.columns:
        st.warning(t('molecule_viewer.column_not_found', col=smiles_col))
        return

    with st.expander(t('molecule_viewer.title'), expanded=False):
        st.caption(t('molecule_viewer.caption'))

        max_available = len(data)

        st.write(t('molecule_viewer.molecules_count', count=max_available))

        if qspr_is_online_mode():
            st.info(t("molecule_viewer.online_manual_render_info"))
            if not st.button(
                t("molecule_viewer.online_render_button"),
                key="mol_view_online_render_button",
            ):
                return

        col_mol_1, col_mol_2, col_mol_3, col_mol_4 = st.columns(4)

        with col_mol_1:
            mol_page_options = [20] if qspr_is_online_mode() else [20, 50, 100, 200]
            n_show_mols = st.selectbox(
                t('molecule_viewer.molecules_per_page'),
                mol_page_options,
                index=0 if qspr_is_online_mode() else 2,
                key="mol_view_n_per_page",
            )

        with col_mol_2:
            total_pages = int(np.ceil(max_available / n_show_mols))

            page_number = st.number_input(t('molecule_viewer.page'), min_value=1, max_value=max(total_pages, 1), value=1, step=1, key="mol_view_page_number")

        with col_mol_3:
            mols_per_row = st.selectbox(t('molecule_viewer.molecules_per_row'), [3, 4, 5, 6], index=1, key="mol_view_per_row")

        with col_mol_4:
            sub_img_size = st.selectbox(t('molecule_viewer.image_size'), [t('molecule_viewer.size_small'), t('molecule_viewer.size_medium'), t('molecule_viewer.size_large')], index=1, key="mol_view_img_size")

        start_row = (int(page_number) - 1) * int(n_show_mols)
        end_row = min(start_row + int(n_show_mols), max_available)

        st.caption(t('molecule_viewer.range_info', start=start_row+1, end=end_row, total=max_available, page=page_number, pages=total_pages))

        size_map = {
            "Маленький": (180, 140),
            "Средний": (220, 180),
            "Крупный": (280, 220),
        }

        img_size = size_map.get(sub_img_size, (220, 180))

        show_invalid = st.checkbox(t('molecule_viewer.show_invalid'), value=False, key="mol_view_show_invalid")

        mols = []
        legends = []
        invalid_rows = []

        view_df = data.iloc[start_row:end_row].copy()

        for idx, row in view_df.iterrows():
            smiles = str(row.get(smiles_col, "")).strip()

            if not smiles or smiles.lower() in ["nan", "none"]:
                invalid_rows.append({
                    t('molecule_grid.table_row_number'): idx,
                    "SMILES": smiles
                })
                continue

            try:
                mol = Chem.MolFromSmiles(smiles)
            except Exception:
                mol = None

            if mol is None:
                invalid_rows.append({
                    t('molecule_grid.table_row_number'): idx,
                    "SMILES": smiles
                })
                continue

            mols.append(mol)

            legend_parts = [f"{idx}"]

            if target_col in row.index:
                value = row.get(target_col, "")
                legend_parts.append(f"{target_col}={value}")

            legends.append(" | ".join(legend_parts))

        if mols and Draw is None:
            st.warning(t("molecule_grid.rdkit_draw_missing"))
        elif mols:
            try:
                img = Draw.MolsToGridImage(
                    mols,
                    molsPerRow=int(mols_per_row),
                    subImgSize=img_size,
                    legends=legends,
                    useSVG=False
                )

                st.image(img)

            except Exception as e:
                st.error(t('molecule_viewer.build_error', error=e))
        else:
            st.warning(t('molecule_viewer.no_molecules'))

        if show_invalid:
            if invalid_rows:
                st.warning(t('molecule_viewer.invalid_count', count=len(invalid_rows)))
                st.dataframe(
                    pd.DataFrame(invalid_rows),
                    width="stretch",
                    hide_index=True
                )
            else:
                st.success(t('molecule_viewer.no_invalid'))

def show_molecule_grid_from_table(
    table_df,
    title=t('molecule_grid.default_title'),
    target_col=None,
    smiles_col="SMILES",
    max_molecules=50,
    key_prefix="mol_grid"
):
    """
    Показывает структуры молекул из любой таблицы, где есть колонка SMILES.
    Удобно для выбросов, подозрительных веществ и ошибок модели.
    """
    if table_df is None or table_df.empty:
        return

    if smiles_col not in table_df.columns:
        possible_smiles_cols = [
            "SMILES",
            "input_smiles",
            "Исходный SMILES",
            "canonical_smiles",
            "Канонический SMILES",
            "smiles_a",
            "smiles_b",
            "SMILES A",
            "SMILES B",
        ]

        found_smiles_col = None

        for candidate in possible_smiles_cols:
            if candidate in table_df.columns:
                found_smiles_col = candidate
                break

        if found_smiles_col is None:
            st.info(t('molecule_grid.smiles_required', cols=', '.join(possible_smiles_cols)))
            return

        smiles_col = found_smiles_col

    with st.expander(title, expanded=False):
        n_available = len(table_df)

        st.write(t('molecule_grid.compounds_count', count=n_available))

        col_1, col_2, col_3 = st.columns(3)

        with col_1:

            max_allowed = min(
                max_molecules,
                n_available
            )

            if max_allowed <= 1:

                n_show = 1

                st.write(t('molecule_grid.showing_one'))

            else:

                n_show = st.slider(
                    t('molecule_grid.how_many_structures'),
                    min_value=1,
                    max_value=max_allowed,
                    value=min(20, max_allowed),
                    step=1,
                    key=f"{key_prefix}_n_show"
                )

        with col_2:
            mols_per_row = st.selectbox(
                t('molecule_grid.molecules_per_row'),
                [3, 4, 5, 6],
                index=1,
                key=f"{key_prefix}_per_row"
            )

        with col_3:
            sub_img_size = st.selectbox(
                t('molecule_grid.image_size'),
                [t('molecule_grid.size_small'), t('molecule_grid.size_medium'), t('molecule_grid.size_large')],
                index=1,
                key=f"{key_prefix}_img_size"
            )

        size_map = {
            "Маленький": (180, 140),
            "Средний": (220, 180),
            "Крупный": (280, 220),
        }

        img_size = size_map.get(sub_img_size, (220, 180))

        mols = []
        legends = []
        invalid_rows = []

        view_df = table_df.head(n_show).copy()

        mol_counter = 0

        for idx, row in view_df.iterrows():
            raw_smiles = str(row.get(smiles_col, "")).strip()

            # В SAOD иногда в одной ячейке может быть несколько SMILES через ;
            smiles_list = [
                s.strip()
                for s in raw_smiles.replace("\n", ";").split(";")
                if s.strip()
            ]

            if not smiles_list:
                invalid_rows.append({
                    t('molecule_grid.index'): idx,
                    t('molecule_grid.smiles'): raw_smiles,
                    t('molecule_grid.reason_empty'): "пустая строка"
                })
                continue

            for smi_i, smiles in enumerate(smiles_list, start=1):
                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    invalid_rows.append({
                        t('molecule_grid.index'): idx,
                        t('molecule_grid.smiles'): smiles,
                        t('molecule_grid.reason_rdkit'): "RDKit не распознал SMILES"
                    })
                    continue

                mols.append(mol)
                mol_counter += 1

                legend_parts = []

                # Нормальная нумерация в подписи
                if "№" in row.index:
                    legend_parts.append(f"№{row['№']}")
                elif "Номер в исходной таблице" in row.index:
                    legend_parts.append(f"№{row['Номер в исходной таблице']}")
                elif "ID вещества" in row.index:
                    legend_parts.append(f"ID {row['ID вещества']}")
                elif "compound_id" in row.index:
                    legend_parts.append(f"ID {row['compound_id']}")
                else:
                    legend_parts.append(f"№{mol_counter}")

                # Если из одной ячейки получилось несколько SMILES
                if len(smiles_list) > 1:
                    legend_parts.append(f"mol {smi_i}")

                # Роль A/B для поломок правил
                if "Роль" in row.index:
                    legend_parts.append(str(row["Роль"]))
                elif "role" in row.index:
                    legend_parts.append(str(row["role"]))

                # Значение свойства — коротко, без длинного названия колонки
                if target_col is not None and target_col in row.index:
                    try:
                        value = float(row[target_col])
                        legend_parts.append(f"y={value:.2f}")
                    except Exception:
                        legend_parts.append(f"y={row[target_col]}")

                # Махаланобис
                if "Расстояние Махаланобиса" in row.index:
                    try:
                        legend_parts.append(f"MD={float(row['Расстояние Махаланобиса']):.2f}")
                    except Exception:
                        pass

                # Ошибка прогноза
                if "Ошибка" in row.index:
                    try:
                        legend_parts.append(f"err={float(row['Ошибка']):.2f}")
                    except Exception:
                        pass

                # SAOD-статус, если есть
                if "final_status" in row.index:
                    status_text = str(row["final_status"])
                    if len(status_text) > 18:
                        status_text = status_text[:18] + "..."
                    legend_parts.append(status_text)

                legends.append(" | ".join(legend_parts))

        if mols and Draw is None:
            st.warning(t("molecule_grid.rdkit_draw_missing"))
        elif mols:
            try:
                img = Draw.MolsToGridImage(
                    mols,
                    molsPerRow=int(mols_per_row),
                    subImgSize=img_size,
                    legends=legends,
                    useSVG=False
                )

                st.image(img)

            except Exception as e:
                st.error(t('molecule_grid.build_error', error=e))
        else:
            st.warning(t('molecule_grid.no_molecules'))

        if invalid_rows:
            st.warning(t('molecule_grid.invalid_count', count=len(invalid_rows)))
            st.dataframe(
                pd.DataFrame(invalid_rows),
                width="stretch",
                hide_index=True
            )
def show_dataset_change_report(
    before_df,
    after_df,
    target_col,
    smiles_col=None,
    title="📎 Эффект инструмента на датасет",
    removed_title="Удалённые / исключённые вещества",
    key_prefix="dataset_change"
):
    """
    Показывает отчёт до/после для инструмента, который меняет датасет:
    - сколько веществ было / осталось / удалено;
    - распределение свойства до и после;
    - boxplot до и после;
    - таблица удалённых веществ;
    - структуры удалённых веществ, если есть SMILES.
    """
    if before_df is None or after_df is None:
        return

    if before_df.empty:
        st.info(t('dataset_change.empty'))
        return

    if target_col not in before_df.columns:
        st.warning(t('dataset_change.target_not_found_original', col=target_col))
        return

    if target_col not in after_df.columns:
        st.warning(t('dataset_change.target_not_found_final', col=target_col))
        return

    before = before_df.copy().reset_index(drop=False).rename(columns={"index": "_original_index"})
    after = after_df.copy().reset_index(drop=False).rename(columns={"index": "_original_index"})

    before[target_col] = pd.to_numeric(
        before[target_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    after[target_col] = pd.to_numeric(
        after[target_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    n_before = len(before)
    n_after = len(after)
    n_removed = max(n_before - n_after, 0)
    keep_percent = n_after / n_before * 100 if n_before > 0 else 0.0

    st.subheader(title)

    col_1, col_2, col_3, col_4 = st.columns(4)

    with col_1:
        st.metric(t('dataset_change.initial_count'), n_before)

    with col_2:
        st.metric(t('dataset_change.remaining_count'), n_after)

    with col_3:
        st.metric(t('dataset_change.removed_count'), n_removed)

    with col_4:
        st.metric(t('dataset_change.kept_percent'), f"{keep_percent:.1f}%")

    before_values = before[target_col].dropna()
    after_values = after[target_col].dropna()

    if before_values.empty or after_values.empty:
        st.warning(t('dataset_change.insufficient_values'))
        return

    stats_before = before_values.describe()
    stats_after = after_values.describe()

    stats_compare = pd.DataFrame({
        t('dataset_change.param_count'): [
            t('dataset_change.stat_count'),
            t('dataset_change.stat_mean'),
            t('dataset_change.stat_std'),
            t('dataset_change.stat_min'),
            t('dataset_change.stat_25pct'),
            t('dataset_change.stat_median'),
            t('dataset_change.stat_75pct'),
            t('dataset_change.stat_max'),
        ],
        t('dataset_change.before'): [
            stats_before.get("count", np.nan),
            stats_before.get("mean", np.nan),
            stats_before.get("std", np.nan),
            stats_before.get("min", np.nan),
            stats_before.get("25%", np.nan),
            stats_before.get("50%", np.nan),
            stats_before.get("75%", np.nan),
            stats_before.get("max", np.nan),
        ],
        t('dataset_change.after'): [
            stats_after.get("count", np.nan),
            stats_after.get("mean", np.nan),
            stats_after.get("std", np.nan),
            stats_after.get("min", np.nan),
            stats_after.get("25%", np.nan),
            stats_after.get("50%", np.nan),
            stats_after.get("75%", np.nan),
            stats_after.get("max", np.nan),
        ],
    })

    stats_compare[t('dataset_change.change')] = stats_compare[t('dataset_change.after')] - stats_compare[t('dataset_change.before')]

    st.markdown(t('dataset_change.stats_title'))

    st.dataframe(
        stats_compare.round(4),
        width="stretch",
        hide_index=True
    )

    st.markdown(t('dataset_change.distribution_title'))

    col_hist_1, col_hist_2 = st.columns(2)

    with col_hist_1:
        fig_before, ax_before = plt.subplots(figsize=(5, 3.5))
        safe_histplot(ax_before, before_values, kde=True, color='steelblue', edgecolor='black', alpha=0.7)
        ax_before.set_title(t('dataset_change.hist_before', col=target_col))
        ax_before.set_xlabel(target_col)
        ax_before.set_ylabel(t('dataset_change.hist_count'))
        ax_before.grid(True, alpha=0.25)
        fig_before.tight_layout()
        st.pyplot(fig_before)

    with col_hist_2:
        fig_after, ax_after = plt.subplots(figsize=(5, 3.5))
        safe_histplot(ax_after, after_values, kde=True, color='steelblue', edgecolor='black', alpha=0.7)
        ax_after.set_title(t('dataset_change.hist_after', col=target_col))
        ax_after.set_xlabel(target_col)
        ax_after.set_ylabel(t('dataset_change.hist_count'))
        ax_after.grid(True, alpha=0.25)
        fig_after.tight_layout()
        st.pyplot(fig_after)

    st.markdown(t('dataset_change.boxplot_title'))

    # Series.attrs may contain nested DataFrames from the QC pipeline. Pandas
    # compares attrs during concat, which makes a DataFrame comparison
    # ambiguous. The boxplot only needs numeric values, so drop metadata here.
    before_box_values = pd.Series(before_values, copy=True)
    after_box_values = pd.Series(after_values, copy=True)
    before_box_values.attrs = {}
    after_box_values.attrs = {}

    compare_box_df = pd.DataFrame({
        target_col: pd.concat([before_box_values, after_box_values], ignore_index=True),
        t('dataset_change.state'): (
            [t('dataset_change.state_before')] * len(before_values)
            + [t('dataset_change.state_after')] * len(after_values)
        )
    })

    fig_box, ax_box = plt.subplots(figsize=(7, 3.5))
    sns.boxplot(
        data=compare_box_df,
        x=t('dataset_change.state'),
        y=target_col,
        ax=ax_box
    )
    ax_box.set_title(t('dataset_change.boxplot_title_compare', col=target_col))
    ax_box.grid(True, alpha=0.25)
    fig_box.tight_layout()
    st.pyplot(fig_box)

    # ------------------------------------------------------------
    # Таблица удалённых / исключённых веществ

    removed_df = pd.DataFrame()

    if "_original_index" in before.columns and "_original_index" in after.columns:
        after_indices = set(after["_original_index"].tolist())
        removed_df = before[~before["_original_index"].isin(after_indices)].copy()

    if removed_df.empty:
        st.success(t('dataset_change.no_removed'))
        return

    st.markdown(f"### {removed_title}")

    show_cols = []

    for col in [
        "_original_index",
        smiles_col,
        "SMILES",
        "smiles",
        "canonical_smiles",
        "name",
        "Name",
        "CAS",
        "cas",
        target_col,
        "SAOD_manual_decision",
        "SAOD_auto_recommendation",
        "final_status",
        "human_observation",
    ]:
        if col is not None and col in removed_df.columns and col not in show_cols:
            show_cols.append(col)

    removed_view = removed_df[show_cols].copy() if show_cols else removed_df.copy()

    if "_original_index" in removed_view.columns:
        removed_view = removed_view.rename(columns={"_original_index": t('dataset_change.original_index')})
        removed_view[t('dataset_change.original_index')] = removed_view[t('dataset_change.original_index')] + 1

    st.dataframe(
        removed_view.head(300),
        width="stretch",
        hide_index=True
    )

    csv_removed = qspr_core.qspr_csv_download_bytes(removed_view)

    st.download_button(
        t('dataset_change.download_removed'),
        csv_removed,
        f"{key_prefix}_removed_compounds.csv",
        "text/csv",
        key=f"{key_prefix}_download_removed"
    )

    # ------------------------------------------------------------
    # Структуры удалённых веществ

    smiles_for_removed = None

    possible_smiles_cols = [
        smiles_col,
        "SMILES",
        "smiles",
        "input_smiles",
        "canonical_smiles",
    ]

    for candidate in possible_smiles_cols:
        if candidate is not None and candidate in removed_df.columns:
            smiles_for_removed = candidate
            break

    if smiles_for_removed is not None:
        show_molecule_grid_from_table(
            table_df=removed_df,
            title=t('dataset_change.removed_structures_title'),
            target_col=target_col,
            smiles_col=smiles_for_removed,
            max_molecules=100,
            key_prefix=f"{key_prefix}_removed_structures"
        )

def incremental_to_numeric(series):
    """
    Безопасное преобразование в число.
    Поддерживает десятичную запятую.
    """
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )


def fit_incremental_contributions(
    data,
    target_col,
    increment_cols,
    use_intercept=True
):
    """
    Расчёт инкрементных вкладов методом наименьших квадратов.
    Аналог Excel-функции ЛИНЕЙН.

    Модель:
    y = b0 + a1*x1 + a2*x2 + ... + an*xn
    """
    if data is None or data.empty:
        raise ValueError(t('incremental.no_data'))

    if target_col not in data.columns:
        raise ValueError(t('incremental.target_not_found', col=target_col))

    if not increment_cols:
        raise ValueError(t('incremental.no_increments'))

    work = data.copy()
    work["row_position"] = np.arange(len(work), dtype=int)
    if "source_index" not in work.columns:
        work["source_index"] = list(data.index)

    work[target_col] = incremental_to_numeric(work[target_col])

    for col in increment_cols:
        if col not in work.columns:
            raise ValueError(t('incremental.increment_not_found', col=col))

        work[col] = incremental_to_numeric(work[col])

    valid_mask = work[target_col].notna()

    for col in increment_cols:
        valid_mask = valid_mask & work[col].notna()

    work_valid = work.loc[valid_mask].copy()

    if work_valid.empty:
        raise ValueError(t('incremental.empty_after_cleaning'))

    X = work_valid[increment_cols].values.astype(float)
    y = work_valid[target_col].values.astype(float)

    if len(y) <= len(increment_cols):
        raise ValueError(t('incremental.too_few_compounds'))

    model = LinearRegression(fit_intercept=use_intercept)
    model.fit(X, y)

    y_pred = np.ravel(model.predict(X))
    errors = y - y_pred

    metrics = qspr_core.qspr_metrics(y, y_pred)

    coef_table = pd.DataFrame({
        t('incremental.coef_table_group'): increment_cols,
        t('incremental.coef_table_contribution'): model.coef_,
        "coefficient_scale": "increment_feature_scale",
        "coefficient_note": (
            "Coefficients are valid for the feature scale used by this model. "
            "Do not publish as raw-unit descriptor equation unless inverse "
            "scaling is explicitly applied."
        ),
    })

    if use_intercept:
        intercept_row = pd.DataFrame({
            t('incremental.coef_table_group'): [t('incremental.intercept')],
            t('incremental.coef_table_contribution'): [model.intercept_],
            "coefficient_scale": ["intercept"],
            "coefficient_note": [""],
        })

        coef_table = pd.concat(
            [intercept_row, coef_table],
            ignore_index=True
        )

    result_table = work_valid.copy()
    result_table[t('incremental.result_predicted')] = y_pred
    result_table[t('incremental.result_error')] = errors
    result_table[t('incremental.result_abs_error')] = np.abs(errors)

    equation_parts = []

    if use_intercept:
        equation_parts.append(f"{model.intercept_:.6g}")

    for name, coef in zip(increment_cols, model.coef_):
        sign = "+" if coef >= 0 else "-"
        equation_parts.append(f"{sign} {abs(coef):.6g}·{name}")

    equation = f"{target_col} = " + " ".join(equation_parts)

    return {
        "model": model,
        "X": X,
        "y": y,
        "y_pred": y_pred,
        "errors": errors,
        "coef_table": coef_table,
        "result_table": result_table,
        "metrics": metrics,
        "equation": equation,
        "valid_indices": work_valid["row_position"].astype(int).tolist(),
        "row_positions": work_valid["row_position"].astype(int).tolist(),
        "source_indices": work_valid["source_index"].tolist(),
        "increment_cols": increment_cols,
        "target_col": target_col,
        "use_intercept": use_intercept
    }

def show_saod_molecule_grid(
    table_df,
    processed,
    title=t('saod_grid.default_title'),
    key_prefix="saod_molecules",
    max_molecules=100
):
    """
    Визуализация структур для SAOD-таблиц.
    Показывает структуры одной RDKit-сеткой с короткими подписями:
    ID/номер вещества + значение свойства.
    """
    if table_df is None or table_df.empty:
        return

    work = table_df.copy()

    # Добавляем SMILES, если в SAOD-таблице их нет.
    work = saod2_add_smiles_for_visualization(work, processed)

    if "SMILES" not in work.columns:
        st.info(t('saod_grid.no_smiles_column'))
        return

    # Подтягиваем служебные поля из processed, если возможно.
    if processed is not None and not processed.empty:
        proc = processed.copy()

        merge_key = None

        if "compound_id" in work.columns and "compound_id" in proc.columns:
            merge_key = "compound_id"
        elif "canonical_smiles" in work.columns and "canonical_smiles" in proc.columns:
            merge_key = "canonical_smiles"
        elif "inchikey" in work.columns and "inchikey" in proc.columns:
            merge_key = "inchikey"

        if merge_key is not None:
            useful_cols = [merge_key]

            for col in [
                "input_smiles",
                "canonical_smiles",
                "inchikey",
                "property_value",
                "compound_id",
                "name",
                "exact_pattern",
                "overall_checkability",
                "checkability_level",
                "final_status"
            ]:
                if col in proc.columns and col not in useful_cols:
                    useful_cols.append(col)

            proc_small = proc[useful_cols].drop_duplicates(
                subset=[merge_key],
                keep="first"
            )

            work = work.merge(
                proc_small,
                on=merge_key,
                how="left",
                suffixes=("", "_proc")
            )

    with st.expander(title, expanded=False):
        n_available = len(work)

        st.write(t('saod_grid.compounds_count', count=n_available))

        col_1, col_2, col_3 = st.columns(3)

        with col_1:
            n_show_max = min(max_molecules, n_available)

            if n_show_max > 1:
                n_show = st.slider(
                    t('saod_grid.how_many_structures'),
                    min_value=1,
                    max_value=n_show_max,
                    value=min(20, n_show_max),
                    step=1,
                    key=f"{key_prefix}_n_show"
                )
            else:
                n_show = max(0, n_show_max)
                st.metric(t('saod_grid.how_many_structures'), n_show)

        with col_2:
            mols_per_row = st.selectbox(
                t('saod_grid.molecules_per_row'),
                [3, 4, 5],
                index=1,
                key=f"{key_prefix}_per_row"
            )

        with col_3:
            sub_img_size = st.selectbox(
                t('saod_grid.image_size'),
                [t('saod_grid.size_small'), t('saod_grid.size_medium'), t('saod_grid.size_large')],
                index=1,
                key=f"{key_prefix}_img_size"
            )

        size_map = {
            "Маленький": (220, 200),
            "Средний": (280, 250),
            "Крупный": (340, 300),
        }

        img_size = size_map.get(sub_img_size, (280, 250))

        view_df = work.head(n_show).copy()

        mols = []
        legends = []
        invalid_rows = []

        for local_i, (idx, row) in enumerate(view_df.iterrows(), start=1):
            smiles = str(row.get("SMILES", "")).strip()

            if not smiles or smiles.lower() in ["nan", "none"]:
                invalid_rows.append({
                    t('saod_grid.index'): idx,
                    t('saod_grid.smiles'): smiles,
                    t('saod_grid.reason_empty'): "пустой SMILES"
                })
                continue

            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                invalid_rows.append({
                    t('saod_grid.index'): idx,
                    t('saod_grid.smiles'): smiles,
                    t('saod_grid.reason_rdkit'): "RDKit не распознал SMILES"
                })
                continue

            mols.append(mol)

            # Короткий номер вещества.
            if "compound_id" in row.index and pd.notna(row.get("compound_id")):
                number_text = f"ID {row.get('compound_id')}"
            elif "ID вещества" in row.index and pd.notna(row.get("ID вещества")):
                number_text = f"ID {row.get('ID вещества')}"
            elif "Номер в исходной таблице" in row.index and pd.notna(row.get("Номер в исходной таблице")):
                number_text = f"№ {row.get('Номер в исходной таблице')}"
            elif "row_index" in row.index and pd.notna(row.get("row_index")):
                number_text = f"№ {int(row.get('row_index')) + 1}"
            else:
                number_text = f"№ {local_i}"

            # Значение свойства.
            y_value = None

            for y_col in [
                "property_value",
                "property_value_proc",
                "Значение свойства",
                "BoilingPoint"
            ]:
                if y_col in row.index and pd.notna(row.get(y_col)):
                    y_value = row.get(y_col)
                    break

            if y_value is not None:
                try:
                    y_text = f"y={float(y_value):.2f}"
                except Exception:
                    y_text = f"y={y_value}"
            else:
                y_text = ""

            legend_parts = [number_text]

            if y_text:
                legend_parts.append(y_text)

            legends.append("  ".join(legend_parts))

        if mols and Draw is None:
            st.warning(t("molecule_grid.rdkit_draw_missing"))
        elif mols:
            try:
                img = Draw.MolsToGridImage(
                    mols,
                    molsPerRow=int(mols_per_row),
                    subImgSize=img_size,
                    legends=legends,
                    useSVG=False
                )

                st.image(img)

            except Exception as e:
                st.error(t('saod_grid.build_error', error=e))
        else:
            st.warning(t('saod_grid.no_molecules'))

        if invalid_rows:
            st.warning(t('saod_grid.invalid_count', count=len(invalid_rows)))
            st.dataframe(
                pd.DataFrame(invalid_rows),
                width="stretch",
                hide_index=True
            )

def saod2_add_smiles_for_visualization(table_df, processed):
    """
    Добавляет колонку SMILES в SAOD-таблицу для визуализации структур.
    Берёт SMILES из самой таблицы, а если их нет — подтягивает из processed.
    """
    if table_df is None or table_df.empty:
        return table_df

    out = table_df.copy()

    possible_existing = [
        "SMILES",
        "input_smiles",
        "canonical_smiles",
        "Исходный SMILES",
        "Канонический SMILES",
        "smiles_a",
        "smiles_b",
        "SMILES A",
        "SMILES B",
    ]

    for col in possible_existing:
        if col in out.columns:
            out["SMILES"] = out[col].astype(str)
            return out

    if processed is None or processed.empty:
        return out

    proc = processed.copy()

    smiles_source_col = None

    for col in ["input_smiles", "SMILES", "canonical_smiles"]:
        if col in proc.columns:
            smiles_source_col = col
            break

    if smiles_source_col is None:
        return out

    # Связь по compound_id
    if "compound_id" in out.columns and "compound_id" in proc.columns:
        proc_small = proc[["compound_id", smiles_source_col]].drop_duplicates(
            subset=["compound_id"],
            keep="first"
        )

        proc_small = proc_small.rename(columns={smiles_source_col: "SMILES"})

        out = out.merge(
            proc_small,
            on="compound_id",
            how="left"
        )

        return out

    # Связь по canonical_smiles
    if "canonical_smiles" in out.columns and "canonical_smiles" in proc.columns:
        proc_small = proc[["canonical_smiles", smiles_source_col]].drop_duplicates(
            subset=["canonical_smiles"],
            keep="first"
        )

        proc_small = proc_small.rename(columns={smiles_source_col: "SMILES"})

        out = out.merge(
            proc_small,
            on="canonical_smiles",
            how="left"
        )

        return out

    # Связь по inchikey
    if "inchikey" in out.columns and "inchikey" in proc.columns:
        proc_small = proc[["inchikey", smiles_source_col]].drop_duplicates(
            subset=["inchikey"],
            keep="first"
        )

        proc_small = proc_small.rename(columns={smiles_source_col: "SMILES"})

        out = out.merge(
            proc_small,
            on="inchikey",
            how="left"
        )

        return out

    return out

def qspr_standardize_molecule_dataset(
    input_df,
    smiles_col,
    target_col=None,
    remove_duplicates_by_inchikey=False
):
    """
    Стандартизация структур перед расчётом дескрипторов.

    Делает:
    - проверку SMILES;
    - выбор главного фрагмента;
    - очистку/нормализацию;
    - нейтрализацию зарядов;
    - canonical SMILES;
    - InChIKey;
    - диагностику смесей, неорганики, металлоорганики, полимерных/неполных записей;
    - удаление дубликатов по InChIKey.
    """
    if input_df is None or input_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    if smiles_col not in input_df.columns:
        raise ValueError(t('standardization.smiles_column_not_found', col=smiles_col))

    work = input_df.copy()
    work = qspr_core.qspr_rename_duplicate_columns(work)
    rows = []

    metal_atomic_numbers = {
        3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26,
        27, 28, 29, 30, 31, 37, 38, 39, 40, 41, 42, 43, 44,
        45, 46, 47, 48, 49, 50, 55, 56, 57, 72, 73, 74, 75,
        76, 77, 78, 79, 80, 81, 82, 83
    }

    chooser = rdMolStandardize.LargestFragmentChooser()
    normalizer = rdMolStandardize.Normalizer()
    uncharger = rdMolStandardize.Uncharger()

    for idx, row in work.iterrows():
        raw_smiles = str(row.get(smiles_col, "")).strip()

        result = row.to_dict()
        result["Номер исходной строки"] = idx + 1
        result["input_smiles"] = raw_smiles
        result["input_smiles_original"] = raw_smiles
        result["parent_smiles"] = ""
        result["standardized_smiles"] = ""
        result["canonical_smiles"] = ""
        result["inchikey"] = ""
        result["fragment_removed"] = False
        result["charge_changed"] = False
        result["standardization_changed_structure"] = False
        result["standardization_status"] = ""
        result["standardization_warnings"] = ""

        warnings = []

        if not raw_smiles or raw_smiles.lower() in ["nan", "none"]:
            result["standardization_status"] = "empty_smiles"
            rows.append(result)
            continue

        if "." in raw_smiles:
            warnings.append(t('standardization.warning_mix'))

        if "*" in raw_smiles or "[" in raw_smiles and "]n" in raw_smiles:
            warnings.append(t('standardization.warning_polymer'))

        try:
            mol = Chem.MolFromSmiles(raw_smiles, sanitize=True)

            if mol is None:
                result["standardization_status"] = "invalid_smiles"
                rows.append(result)
                continue

            try:
                Chem.SanitizeMol(mol)
            except Exception as e:
                result["standardization_status"] = f"valence_or_sanitize_error: {e}"
                rows.append(result)
                continue

            atom_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
            carbon_count = atom_nums.count(6)
            has_metal = any(num in metal_atomic_numbers for num in atom_nums)

            if carbon_count == 0:
                warnings.append(t('standardization.warning_inorganic'))

            if has_metal and carbon_count > 0:
                warnings.append(t('standardization.warning_organometallic'))

            elif has_metal:
                warnings.append(t('standardization.warning_metal'))

            input_canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            input_formal_charge = Chem.GetFormalCharge(mol)
            input_fragment_count = len(Chem.GetMolFrags(mol, asMols=False))

            try:
                parent_mol = chooser.choose(mol)
            except Exception:
                warnings.append(t('standardization.warning_fragment_fail'))
                parent_mol = mol

            parent_smiles = Chem.MolToSmiles(parent_mol, canonical=True)
            parent_formal_charge = Chem.GetFormalCharge(parent_mol)
            fragment_removed = (
                input_fragment_count > 1
                or parent_smiles != input_canonical_smiles
            )

            try:
                mol = rdMolStandardize.Cleanup(parent_mol)
            except Exception:
                warnings.append(t('standardization.warning_cleanup'))
                mol = parent_mol

            try:
                mol = normalizer.normalize(mol)
            except Exception:
                warnings.append(t('standardization.warning_normalization'))

            try:
                mol = uncharger.uncharge(mol)
            except Exception:
                warnings.append(t('standardization.warning_uncharge'))

            standardized_smiles = Chem.MolToSmiles(mol, canonical=False)
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            standardized_formal_charge = Chem.GetFormalCharge(mol)
            charge_changed = (
                input_formal_charge != parent_formal_charge
                or parent_formal_charge != standardized_formal_charge
            )
            standardization_changed_structure = (
                fragment_removed
                or charge_changed
                or canonical_smiles != input_canonical_smiles
            )

            try:
                inchikey = Chem.MolToInchiKey(mol)
            except Exception:
                inchikey = ""

            result["parent_smiles"] = parent_smiles
            result["standardized_smiles"] = standardized_smiles
            result["canonical_smiles"] = canonical_smiles
            result["inchikey"] = inchikey
            result["fragment_removed"] = bool(fragment_removed)
            result["charge_changed"] = bool(charge_changed)
            result["standardization_changed_structure"] = bool(standardization_changed_structure)
            result["standardization_status"] = "ok"
            result["standardization_warnings"] = "; ".join(warnings)

        except Exception as e:
            result["standardization_status"] = f"standardization_error: {e}"

        rows.append(result)

    standardized_df = pd.DataFrame(rows)

    duplicate_removed_df = pd.DataFrame()

    if (
        remove_duplicates_by_inchikey
        and "inchikey" in standardized_df.columns
        and not standardized_df.empty
    ):
        valid_inchikey_mask = standardized_df["inchikey"].astype(str).str.strip() != ""

        duplicate_mask = (
            valid_inchikey_mask
            & standardized_df.duplicated(subset=["inchikey"], keep="first")
        )

        duplicate_removed_df = standardized_df.loc[duplicate_mask].copy()
        standardized_df = standardized_df.loc[~duplicate_mask].copy()

    summary_df = pd.DataFrame([
        {t('standardization.summary_prompt'): t('standardization.summary_initial'), t('standardization.summary_value'): len(input_df)},
        {t('standardization.summary_prompt'): t('standardization.summary_success'), t('standardization.summary_value'): len(standardized_df)},
        {t('standardization.summary_prompt'): t('standardization.summary_invalid_smiles'), t('standardization.summary_value'): int((standardized_df["standardization_status"] != "ok").sum()) if not standardized_df.empty else 0},
        {t('standardization.summary_prompt'): t('standardization.summary_warnings'), t('standardization.summary_value'): int((standardized_df["standardization_warnings"].astype(str).str.strip() != "").sum()) if not standardized_df.empty else 0},
        {t('standardization.summary_prompt'): t('standardization.summary_duplicates'), t('standardization.summary_value'): len(duplicate_removed_df)},
    ])

    return standardized_df.reset_index(drop=True), duplicate_removed_df.reset_index(drop=True), summary_df

def qspr_classify_molecule_simple(mol):
    """
    Простая классификация вещества по основным структурным классам.
    Возвращает список классов: алканы, алкены, спирты, кислоты и т.п.
    """
    if mol is None:
        return [t('classify.invalid_structure')]

    classes = []

    atom_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]

    has_c = 6 in atom_nums
    has_h_only_elements = all(num in [1, 6] for num in atom_nums)

    metal_atomic_numbers = {
        3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26,
        27, 28, 29, 30, 31, 37, 38, 39, 40, 41, 42, 43, 44,
        45, 46, 47, 48, 49, 50, 55, 56, 57, 72, 73, 74, 75,
        76, 77, 78, 79, 80, 81, 82, 83
    }

    has_metal = any(num in metal_atomic_numbers for num in atom_nums)

    if not has_c:
        classes.append(t('classify.inorganic'))

    if has_metal and has_c:
        classes.append(t('classify.organometallic'))
    elif has_metal:
        classes.append(t('classify.metal_containing'))

    if "." in Chem.MolToSmiles(mol):
        classes.append(t('classify.mixture'))

    ring_info = mol.GetRingInfo()
    has_ring = ring_info.NumRings() > 0
    has_aromatic = any(atom.GetIsAromatic() for atom in mol.GetAtoms())

    has_double_cc = mol.HasSubstructMatch(Chem.MolFromSmarts("C=C"))
    has_triple_cc = mol.HasSubstructMatch(Chem.MolFromSmarts("C#C"))

    if has_h_only_elements:
        if not has_double_cc and not has_triple_cc and not has_aromatic:
            if has_ring:
                classes.append(t('classify.cycloalkanes'))
            else:
                classes.append(t('classify.alkanes'))
        if has_double_cc:
            classes.append(t('classify.alkenes'))
        if has_triple_cc:
            classes.append(t('classify.alkynes'))
        if has_aromatic:
            classes.append(t('classify.aromatic_hydrocarbons'))
    else:
        if has_aromatic:
            classes.append(t('classify.aromatic_compounds'))

    smarts_map = {
        t('classify.alcohols'): "[OX2H]",
        t('classify.phenols'): "c[OX2H]",
        t('classify.ethers'): "[OD2]([#6])[#6]",
        t('classify.aldehydes'): "[CX3H1](=O)[#6,#1]",
        t('classify.ketones'): "[#6][CX3](=O)[#6]",
        t('classify.carboxylic_acids'): "C(=O)[OX2H1]",
        t('classify.carboxylates'): "C(=O)[O-]",
        t('classify.esters'): "C(=O)O[#6]",
        t('classify.amides'): "C(=O)N",
        t('classify.amines'): "[NX3;H2,H1,H0;!$(NC=O)]",
        t('classify.nitriles'): "C#N",
        t('classify.nitro_compounds'): "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
        t('classify.halogenated'): "[F,Cl,Br,I]",
        t('classify.thiols'): "[SX2H]",
        t('classify.sulfides'): "[#6][SX2][#6]",
        t('classify.sulfones'): "S(=O)(=O)",
        t('classify.organophosphorus'): "P",
    }

    for class_name, smarts in smarts_map.items():
        patt = Chem.MolFromSmarts(smarts)
        if patt is not None and mol.HasSubstructMatch(patt):
            classes.append(class_name)

    if not classes:
        classes.append(t('classify.other_organic'))

    return sorted(set(classes))

def qspr_analyze_dataset_for_qspr(data, smiles_col, target_col):
    """
    Диагностика пригодности датасета перед QSPR:
    - целевое свойство;
    - SMILES;
    - дубликаты;
    - подозрительность целевой колонки;
    - классы веществ.
    """
    work = data.copy()
    work = qspr_core.qspr_rename_duplicate_columns(work)

    y = pd.to_numeric(
        work[target_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    n_total = len(work)
    n_y_valid = int(y.notna().sum())
    n_y_missing = int(y.isna().sum())
    n_y_unique = int(y.dropna().nunique())

    y_min = float(y.min()) if n_y_valid else np.nan
    y_median = float(y.median()) if n_y_valid else np.nan
    y_max = float(y.max()) if n_y_valid else np.nan
    y_range = y_max - y_min if n_y_valid else np.nan

    q1 = float(y.quantile(0.25)) if n_y_valid else np.nan
    q3 = float(y.quantile(0.75)) if n_y_valid else np.nan
    iqr = q3 - q1 if n_y_valid else np.nan

    mad = float(np.median(np.abs(y.dropna() - y_median))) if n_y_valid else np.nan

    if n_y_valid and np.isfinite(iqr) and iqr > 0:
        outlier_mask = (y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)
        n_iqr_outliers = int(outlier_mask.sum())
    else:
        n_iqr_outliers = 0

    smiles_raw = work[smiles_col].astype(str).fillna("").str.strip()
    n_smiles_empty = int((smiles_raw == "").sum())

    valid_mols = []
    canonical_smiles = []
    inchikeys = []
    class_rows = []
    invalid_smiles_rows = []

    for idx, smi in smiles_raw.items():
        mol = None

        if smi:
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None

        if mol is None:
            invalid_smiles_rows.append({
                t('analyze.original_row'): idx + 1,
                smiles_col: smi,
                target_col: y.loc[idx] if idx in y.index else np.nan,
            })
            canonical_smiles.append("")
            inchikeys.append("")
            continue

        valid_mols.append(mol)

        try:
            can_smi = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            can_smi = ""

        try:
            ik = Chem.MolToInchiKey(mol)
        except Exception:
            ik = ""

        canonical_smiles.append(can_smi)
        inchikeys.append(ik)

        for cls in qspr_classify_molecule_simple(mol):
            class_rows.append({
                t('analyze.class'): cls,
                t('analyze.original_row'): idx + 1
            })

    n_valid_mols = len(valid_mols)
    n_invalid_smiles = len(invalid_smiles_rows)

    temp = work.copy()
    temp["_qspr_canonical_smiles"] = canonical_smiles
    temp["_qspr_inchikey"] = inchikeys
    temp["_target_numeric"] = y

    valid_inchikey = temp["_qspr_inchikey"].astype(str).str.strip() != ""

    n_unique_structures = int(temp.loc[valid_inchikey, "_qspr_inchikey"].nunique())
    n_duplicate_structures = int(valid_inchikey.sum() - n_unique_structures)

    duplicate_summary = (
        temp.loc[valid_inchikey]
        .groupby("_qspr_inchikey")["_target_numeric"]
        .agg(
            n_records="size",
            n_unique_values=lambda x: x.dropna().nunique(),
            min_value="min",
            max_value="max"
        )
        .reset_index()
    )

    conflict_duplicates = duplicate_summary[
        (duplicate_summary["n_records"] > 1)
        & (duplicate_summary["n_unique_values"] > 1)
    ].copy()

    n_conflict_duplicates = len(conflict_duplicates)

    target_name_lower = str(target_col).lower()

    suspicious_target_reasons = []

    if any(x in target_name_lower for x in ["id", "index", "номер", "row", "line", "source_line"]):
        suspicious_target_reasons.append(t('analyze.suspicious_id_like'))

    if n_y_valid > 0:
        unique_ratio = n_y_unique / n_y_valid

        if unique_ratio > 0.95 and n_y_valid > 100:
            suspicious_target_reasons.append(t('analyze.suspicious_unique'))

        y_valid = y.dropna().reset_index(drop=True)

        if len(y_valid) > 10:
            diffs = y_valid.diff().dropna()
            monotonic_ratio = float((diffs > 0).mean())

            if monotonic_ratio > 0.90:
                suspicious_target_reasons.append(t('analyze.suspicious_monotonic'))

    if suspicious_target_reasons:
        target_status = t('analyze.status_warning')
        target_comment = "; ".join(suspicious_target_reasons)
    else:
        target_status = t('analyze.status_ok')
        target_comment = t('analyze.comment_ok')

    diagnostics_table = pd.DataFrame([
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_column'), t('analyze.diag_value'): target_col, t('analyze.diag_comment'): target_comment},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_status'), t('analyze.diag_value'): target_status, t('analyze.diag_comment'): target_comment},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_total_rows'), t('analyze.diag_value'): n_total, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_numeric_values'), t('analyze.diag_value'): n_y_valid, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_missing_values'), t('analyze.diag_value'): n_y_missing, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_unique_values'), t('analyze.diag_value'): n_y_unique, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_min'), t('analyze.diag_value'): round(y_min, 6) if np.isfinite(y_min) else "", t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_median'), t('analyze.diag_value'): round(y_median, 6) if np.isfinite(y_median) else "", t('analyze.diag_comment'): t('analyze.comment_robust')},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_max'), t('analyze.diag_value'): round(y_max, 6) if np.isfinite(y_max) else "", t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_range'), t('analyze.diag_value'): round(y_range, 6) if np.isfinite(y_range) else "", t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_iqr'), t('analyze.diag_value'): round(iqr, 6) if np.isfinite(iqr) else "", t('analyze.diag_comment'): t('analyze.comment_iqr')},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_mad'), t('analyze.diag_value'): round(mad, 6) if np.isfinite(mad) else "", t('analyze.diag_comment'): t('analyze.comment_mad')},
        {t('analyze.diag_section'): t('analyze.section_target'), t('analyze.diag_prompt'): t('analyze.diag_iqr_outliers'), t('analyze.diag_value'): n_iqr_outliers, t('analyze.diag_comment'): t('analyze.comment_preliminary')},
        {t('analyze.diag_section'): t('analyze.section_structures'), t('analyze.diag_prompt'): t('analyze.diag_nonempty_smiles'), t('analyze.diag_value'): n_total - n_smiles_empty, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_structures'), t('analyze.diag_prompt'): t('analyze.diag_valid_rdkit'), t('analyze.diag_value'): n_valid_mols, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_structures'), t('analyze.diag_prompt'): t('analyze.diag_invalid_smiles'), t('analyze.diag_value'): n_invalid_smiles, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_structures'), t('analyze.diag_prompt'): t('analyze.diag_unique_inchikey'), t('analyze.diag_value'): n_unique_structures, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_duplicates'), t('analyze.diag_prompt'): t('analyze.diag_duplicates_inchikey'), t('analyze.diag_value'): n_duplicate_structures, t('analyze.diag_comment'): ""},
        {t('analyze.diag_section'): t('analyze.section_duplicates'), t('analyze.diag_prompt'): t('analyze.diag_conflict_duplicates'), t('analyze.diag_value'): n_conflict_duplicates, t('analyze.diag_comment'): t('analyze.comment_conflict')},
    ])

    if class_rows:
        class_summary = (
            pd.DataFrame(class_rows)
            .groupby(t('analyze.class'))
            .size()
            .reset_index(name=t('analyze.count'))
            .sort_values(t('analyze.count'), ascending=False)
            .reset_index(drop=True)
        )
    else:
        class_summary = pd.DataFrame(columns=[t('analyze.class'), t('analyze.count')])

    invalid_smiles_df = pd.DataFrame(invalid_smiles_rows)

    return diagnostics_table, class_summary, invalid_smiles_df, conflict_duplicates

def qspr_make_dataset_passport(
    data,
    smiles_col,
    target_col,
    source_filename="",
    suspicious_iqr_multiplier=1.5
):
    """
    Формирует краткий паспорт датасета перед QSPR-моделированием.

    Возвращает:
    - passport_df: компактная таблица показателей;
    - suspicious_values_df: строки с подозрительными значениями свойства;
    - duplicate_structures_df: сводка дубликатов по InChIKey;
    - conflict_duplicates_df: одинаковые InChIKey с разными значениями свойства.
    """
    if data is None or data.empty:
        empty_passport = pd.DataFrame([
            {t('passport.prompt'): t('passport.status'), t('passport.value'): t('passport.dataset_empty'), t('passport.comment'): ""}
        ])
        return empty_passport, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    work = data.copy()
    work = qspr_core.qspr_rename_duplicate_columns(work)

    if smiles_col not in work.columns:
        raise ValueError(t('passport.smiles_column_not_found', col=smiles_col))

    if target_col not in work.columns:
        raise ValueError(t('passport.target_column_not_found', col=target_col))

    y = pd.to_numeric(
        work[target_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    n_rows = len(work)
    n_target_missing = int(y.isna().sum())
    n_target_valid = int(y.notna().sum())

    y_min = float(y.min()) if n_target_valid else np.nan
    y_max = float(y.max()) if n_target_valid else np.nan
    y_median = float(y.median()) if n_target_valid else np.nan

    q1 = float(y.quantile(0.25)) if n_target_valid else np.nan
    q3 = float(y.quantile(0.75)) if n_target_valid else np.nan
    iqr = q3 - q1 if n_target_valid else np.nan

    suspicious_values_df = pd.DataFrame()

    if n_target_valid and np.isfinite(iqr) and iqr > 0:
        low_limit = q1 - suspicious_iqr_multiplier * iqr
        high_limit = q3 + suspicious_iqr_multiplier * iqr

        suspicious_mask = (y < low_limit) | (y > high_limit)

        suspicious_values_df = work.loc[suspicious_mask].copy()
        suspicious_values_df[t('passport.original_row')] = suspicious_values_df.index + 1
        suspicious_values_df[t('passport.property_value')] = y.loc[suspicious_mask]
        suspicious_values_df[t('passport.reason')] = t('passport.iqr_reason', low=low_limit, high=high_limit)
    else:
        low_limit = np.nan
        high_limit = np.nan

    smiles_values = work[smiles_col].astype(str).fillna("").str.strip()

    n_empty_smiles = int((smiles_values == "").sum())

    canonical_smiles = []
    inchikeys = []
    invalid_rows = []

    for idx, smi in smiles_values.items():
        if not smi or smi.lower() in ["nan", "none"]:
            canonical_smiles.append("")
            inchikeys.append("")
            invalid_rows.append({
                t('passport.original_row'): idx + 1,
                smiles_col: smi,
                target_col: y.loc[idx] if idx in y.index else np.nan,
                t('passport.reason'): t('passport.empty_smiles')
            })
            continue

        try:
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            mol = None

        if mol is None:
            canonical_smiles.append("")
            inchikeys.append("")
            invalid_rows.append({
                t('passport.original_row'): idx + 1,
                smiles_col: smi,
                target_col: y.loc[idx] if idx in y.index else np.nan,
                t('passport.reason'): t('passport.rdkit_error')
            })
            continue

        try:
            canonical_smiles.append(Chem.MolToSmiles(mol, canonical=True))
        except Exception:
            canonical_smiles.append("")

        try:
            inchikeys.append(Chem.MolToInchiKey(mol))
        except Exception:
            inchikeys.append("")

    work["_passport_canonical_smiles"] = canonical_smiles
    work["_passport_inchikey"] = inchikeys
    work["_passport_target_numeric"] = y

    invalid_smiles_df = pd.DataFrame(invalid_rows)

    n_invalid_smiles = len(invalid_smiles_df)
    n_valid_smiles = n_rows - n_invalid_smiles

    valid_inchikey_mask = work["_passport_inchikey"].astype(str).str.strip() != ""

    n_unique_structures = int(
        work.loc[valid_inchikey_mask, "_passport_inchikey"].nunique()
    )

    n_duplicate_structures = int(valid_inchikey_mask.sum() - n_unique_structures)

    if valid_inchikey_mask.any():
        duplicate_structures_df = (
            work.loc[valid_inchikey_mask]
            .groupby("_passport_inchikey")["_passport_target_numeric"]
            .agg(
                n_records="size",
                n_unique_target_values=lambda x: x.dropna().nunique(),
                min_target="min",
                max_target="max"
            )
            .reset_index()
            .rename(columns={"_passport_inchikey": "InChIKey"})
        )

        duplicate_structures_df = duplicate_structures_df[
            duplicate_structures_df["n_records"] > 1
        ].copy()

        conflict_duplicates_df = duplicate_structures_df[
            duplicate_structures_df["n_unique_target_values"] > 1
        ].copy()
    else:
        duplicate_structures_df = pd.DataFrame()
        conflict_duplicates_df = pd.DataFrame()

    n_conflict_duplicates = len(conflict_duplicates_df)
    n_suspicious_values = len(suspicious_values_df)

    quality_warnings = []

    if n_invalid_smiles > 0:
        quality_warnings.append(t('passport.warning_invalid_smiles', count=n_invalid_smiles))

    if n_target_missing > 0:
        quality_warnings.append(t('passport.warning_missing_target', count=n_target_missing))

    if n_duplicate_structures > 0:
        quality_warnings.append(t('passport.warning_duplicates', count=n_duplicate_structures))

    if n_conflict_duplicates > 0:
        quality_warnings.append(t('passport.warning_conflict_duplicates', count=n_conflict_duplicates))

    if n_suspicious_values > 0:
        quality_warnings.append(t('passport.warning_suspicious_values', count=n_suspicious_values))

    target_name_lower = str(target_col).lower()

    if any(x in target_name_lower for x in ["id", "index", "номер", "row", "line", "source_line"]):
        quality_warnings.append(t('passport.warning_id_like'))

    if quality_warnings:
        quality_status = t('passport.status_warning')
        quality_comment = "; ".join(quality_warnings)
    else:
        quality_status = t('passport.status_ok')
        quality_comment = t('passport.comment_ok')

    passport_df = pd.DataFrame([
        {t('passport.prompt'): t('passport.file'), t('passport.value'): source_filename or t('passport.not_specified'), t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.rows'), t('passport.value'): n_rows, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.smiles_col'), t('passport.value'): smiles_col, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.valid_smiles'), t('passport.value'): n_valid_smiles, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.invalid_smiles'), t('passport.value'): n_invalid_smiles, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.empty_smiles_count'), t('passport.value'): n_empty_smiles, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.unique_structures'), t('passport.value'): n_unique_structures, t('passport.comment'): t('passport.comment_inchikey')},
        {t('passport.prompt'): t('passport.duplicates'), t('passport.value'): n_duplicate_structures, t('passport.comment'): t('passport.comment_duplicates_inchikey')},
        {t('passport.prompt'): t('passport.conflict_duplicates'), t('passport.value'): n_conflict_duplicates, t('passport.comment'): t('passport.comment_conflict')},
        {t('passport.prompt'): t('passport.target_property'), t('passport.value'): target_col, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.numeric_values'), t('passport.value'): n_target_valid, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.missing_values'), t('passport.value'): n_target_missing, t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.min'), t('passport.value'): round(y_min, 6) if np.isfinite(y_min) else "", t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.median'), t('passport.value'): round(y_median, 6) if np.isfinite(y_median) else "", t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.max'), t('passport.value'): round(y_max, 6) if np.isfinite(y_max) else "", t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.suspicious_count'), t('passport.value'): n_suspicious_values, t('passport.comment'): t('passport.comment_iqr_rule')},
        {t('passport.prompt'): t('passport.iqr_lower'), t('passport.value'): round(low_limit, 6) if np.isfinite(low_limit) else "", t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.iqr_upper'), t('passport.value'): round(high_limit, 6) if np.isfinite(high_limit) else "", t('passport.comment'): ""},
        {t('passport.prompt'): t('passport.final_status'), t('passport.value'): quality_status, t('passport.comment'): quality_comment},
    ])

    return (
        passport_df,
        suspicious_values_df.reset_index(drop=True),
        duplicate_structures_df.reset_index(drop=True),
        conflict_duplicates_df.reset_index(drop=True)
    )

def qspr_make_dataset_passport_excel(
    passport_df,
    diagnostics_df=None,
    molecule_class_summary=None,
    suspicious_values_df=None,
    duplicate_structures_df=None,
    conflict_duplicates_df=None,
    invalid_smiles_df=None
):
    """
    Excel-отчёт по исходному датасету.
    Первый лист — паспорт датасета.
    """
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        passport_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_passport'))

        if isinstance(diagnostics_df, pd.DataFrame) and not diagnostics_df.empty:
            diagnostics_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_diagnostics'))

        if isinstance(molecule_class_summary, pd.DataFrame) and not molecule_class_summary.empty:
            molecule_class_summary.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_classes'))

        if isinstance(suspicious_values_df, pd.DataFrame) and not suspicious_values_df.empty:
            suspicious_values_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_suspicious'))

        if isinstance(duplicate_structures_df, pd.DataFrame) and not duplicate_structures_df.empty:
            duplicate_structures_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_duplicates'))

        if isinstance(conflict_duplicates_df, pd.DataFrame) and not conflict_duplicates_df.empty:
            conflict_duplicates_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_conflict'))

        if isinstance(invalid_smiles_df, pd.DataFrame) and not invalid_smiles_df.empty:
            invalid_smiles_df.to_excel(writer, index=False, sheet_name=t('passport_excel.sheet_invalid'))

        for sheet_name, worksheet in writer.sheets.items():
            worksheet.freeze_panes = "A2"

            for column_cells in worksheet.columns:
                max_len = 0
                col_letter = column_cells[0].column_letter

                for cell in column_cells:
                    try:
                        value_len = len(str(cell.value))
                    except Exception:
                        value_len = 0

                    max_len = max(max_len, value_len)

                worksheet.column_dimensions[col_letter].width = min(max_len + 2, 55)

    output.seek(0)
    return output.getvalue()


def render_input_data_quality_control(
    data,
    smiles_col,
    target_col,
    context_cols=None,
    raw_target_values=None,
):
    """UI for mandatory source-data QC before descriptors/modeling."""
    st.header("🧾 Контроль качества исходных данных")
    render_tool_badge()
    st.caption(
        "Проверяет цензурированные значения, единицы, повторные измерения и выбросы. "
        "Строки не исключаются молча: каждое исключение попадает в export с причиной."
    )

    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        st.info("Нет данных для QC.")
        return data

    if st.session_state.get("data_quality_applied"):
        st.success("QC исходных данных уже применён к рабочему датасету.")
        return data

    context_cols = context_cols or {}
    unit_candidates = []
    detected_unit_col = context_cols.get("activity_unit")
    for col in data.columns:
        norm = qspr_norm_column_name(col)
        if col == detected_unit_col or norm in {
            "activity_unit",
            "unit",
            "units",
            "standard_unit",
            "standard_units",
            "единица",
            "единицы",
        }:
            unit_candidates.append(col)
    unit_candidates = list(dict.fromkeys(unit_candidates))

    with st.expander("⚙️ Настройки контроля качества исходных данных", expanded=False):
        st.markdown("**Правила обработки**")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            censored_policy_label = st.selectbox(
                "Цензурированные значения (<10, >1000)",
                ["исключить из моделирования", "оставить числовую границу и пометить"],
                index=0,
                key="data_quality_censored_policy_label",
                help=(
                    "Для строгой QSPR-оценки цензурированные значения лучше не смешивать "
                    "с точными измерениями без специальной модели цензуры."
                ),
            )
        with col_b:
            replicate_policy_label = st.selectbox(
                "Повторные измерения",
                ["объединить медианой", "объединить средним", "оставить все"],
                index=0,
                key="data_quality_replicate_policy_label",
            )
        with col_c:
            outlier_iqr_multiplier = st.number_input(
                "Порог IQR для научных экстремумов",
                min_value=1.0,
                max_value=10.0,
                value=3.0,
                step=0.5,
                key="data_quality_outlier_iqr_multiplier",
            )

        st.markdown("**Единицы измерения**")
        unit_col_options = ["не использовать колонку единиц"] + unit_candidates
        selected_unit_col = st.selectbox(
            "Колонка единиц",
            unit_col_options,
            index=unit_col_options.index(detected_unit_col) if detected_unit_col in unit_col_options else 0,
            key="data_quality_unit_col",
        )
        unit_col = None if selected_unit_col == "не использовать колонку единиц" else selected_unit_col
        col_u1, col_u2 = st.columns(2)
        with col_u1:
            convert_units = st.checkbox(
                "Автоматически конвертировать известные концентрационные единицы",
                value=bool(unit_col),
                key="data_quality_convert_units",
            )
        with col_u2:
            target_unit = st.selectbox(
                "Целевая единица после QC",
                data_quality_core.DISPLAY_UNITS,
                index=2,
                key="data_quality_target_unit",
                disabled=not convert_units,
            )

        st.markdown("**Технически невозможный диапазон**")
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            use_hard_min = st.checkbox("Задать нижнюю границу", value=False, key="data_quality_use_hard_min")
        with col_r2:
            technical_min = st.number_input("Нижняя граница", value=0.0, key="data_quality_hard_min", disabled=not use_hard_min)
        with col_r3:
            st.caption("Ниже границы — техническая ошибка, строка исключается с причиной.")
        col_r4, col_r5, col_r6 = st.columns(3)
        with col_r4:
            use_hard_max = st.checkbox("Задать верхнюю границу", value=False, key="data_quality_use_hard_max")
        with col_r5:
            technical_max = st.number_input("Верхняя граница", value=1_000_000.0, key="data_quality_hard_max", disabled=not use_hard_max)
        with col_r6:
            st.caption("IQR-выбросы не удаляются автоматически: они помечаются как научный экстремум.")

    censored_policy = "exclude" if censored_policy_label.startswith("исключить") else "keep_boundary"
    replicate_policy = {
        "объединить медианой": "median",
        "объединить средним": "mean",
        "оставить все": "keep_all",
    }.get(replicate_policy_label, "median")

    # QC is a mandatory preflight, not a separate user action.  Recalculate
    # automatically for a new dataset or whenever its QC rules are changed.
    qc_signature = json.dumps({
        "dataset": st.session_state.get("dataset_signature", ""),
        "rows": len(data),
        "smiles_col": str(smiles_col),
        "target_col": str(target_col),
        "unit_col": str(unit_col or ""),
        "target_unit": str(target_unit),
        "convert_units": bool(convert_units),
        "censored_policy": censored_policy,
        "replicate_policy": replicate_policy,
        "iqr_multiplier": float(outlier_iqr_multiplier),
        "technical_min": float(technical_min) if use_hard_min else None,
        "technical_max": float(technical_max) if use_hard_max else None,
    }, ensure_ascii=False, sort_keys=True)
    run_qc = st.session_state.get("data_quality_check_signature") != qc_signature

    if run_qc:
        st.caption("QC запускается автоматически. Изменение настроек пересчитывает его до применения датасета.")

    if run_qc:
        qc_input = data.copy()
        if raw_target_values is not None:
            try:
                qc_input[target_col] = list(raw_target_values)
            except Exception:
                qc_input[target_col] = raw_target_values
        try:
            result = data_quality_core.run_input_data_quality_control(
                qc_input,
                smiles_col=smiles_col,
                target_col=target_col,
                unit_col=unit_col,
                target_unit=target_unit,
                convert_units=bool(convert_units),
                censored_policy=censored_policy,
                replicate_policy=replicate_policy,
                context_cols=list((context_cols or {}).values()),
                outlier_iqr_multiplier=float(outlier_iqr_multiplier),
                technical_min=float(technical_min) if use_hard_min else None,
                technical_max=float(technical_max) if use_hard_max else None,
            )
            st.session_state.data_quality_result = result
            st.session_state.data_quality_summary_df = result.get("summary_df")
            st.session_state.data_quality_audit_df = result.get("audit_df")
            st.session_state.data_quality_excluded_df = result.get("excluded_df")
            st.session_state.data_quality_replicates_df = result.get("replicates_df")
            st.session_state.data_quality_conversions_df = result.get("conversions_df")
            st.session_state.data_quality_outliers_df = result.get("outliers_df")
            st.session_state.data_quality_check_signature = qc_signature
            add_log(
                "QC исходных данных выполнен",
                stage="data_quality",
                event="input_data_quality_checked",
                counts={
                    "rows_initial": len(qc_input),
                    "rows_cleaned": len(result.get("cleaned_df", pd.DataFrame())),
                    "rows_excluded": len(result.get("excluded_df", pd.DataFrame())),
                },
            )
        except Exception as exc:
            qspr_log_exception("qspr_app", "render_input_data_quality_control", exc)
            st.error(f"Ошибка QC исходных данных: {exc}")
            return data

    result = st.session_state.get("data_quality_result")
    if not isinstance(result, dict):
        st.info("QC готовится автоматически. Дождитесь результата проверки перед применением датасета.")
        return data

    summary_df = result.get("summary_df", pd.DataFrame())
    audit_df = result.get("audit_df", pd.DataFrame())
    excluded_df = result.get("excluded_df", pd.DataFrame())
    replicates_df = result.get("replicates_df", pd.DataFrame())
    conversions_df = result.get("conversions_df", pd.DataFrame())
    outliers_df = result.get("outliers_df", pd.DataFrame())
    cleaned_df = result.get("cleaned_df", pd.DataFrame())

    if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
        st.dataframe(summary_df, width="stretch", hide_index=True)

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.metric("Исключено", len(excluded_df) if isinstance(excluded_df, pd.DataFrame) else 0)
    with q2:
        st.metric("Конверсий единиц", len(conversions_df) if isinstance(conversions_df, pd.DataFrame) else 0)
    with q3:
        st.metric("Групп повторов", len(replicates_df) if isinstance(replicates_df, pd.DataFrame) else 0)
    with q4:
        st.metric("IQR-экстремумов", len(outliers_df) if isinstance(outliers_df, pd.DataFrame) else 0)

    tabs = st.tabs(["Журнал решений", "Исключённые строки", "Конверсии", "Повторы", "Выбросы"])
    tab_tables = [audit_df, excluded_df, conversions_df, replicates_df, outliers_df]
    tab_names = ["audit", "excluded", "conversions", "replicates", "outliers"]
    for tab, table, tab_name in zip(tabs, tab_tables, tab_names):
        with tab:
            if isinstance(table, pd.DataFrame) and not table.empty:
                st.dataframe(table.head(500), width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Скачать CSV",
                    qspr_core.qspr_csv_download_bytes(table),
                    file_name=f"input_data_quality_{tab_name}.csv",
                    mime="text/csv",
                    key=f"download_input_qc_{tab_name}",
                )
            else:
                st.caption("Нет записей.")

    apply_disabled = not isinstance(cleaned_df, pd.DataFrame) or cleaned_df.empty
    if st.button(
        "✅ Применить QC к рабочему датасету",
        type="primary",
        key="apply_input_data_quality_control",
        disabled=apply_disabled,
    ):
        reset_analysis_nodes(st.session_state, "dataset", SESSION_DEFAULTS)
        working_df = cleaned_df.copy()
        qc_helper_cols = [
            f"{target_col}__raw_before_qc",
            f"{target_col}__censor",
        ]
        working_df = working_df.drop(columns=qc_helper_cols, errors="ignore")
        st.session_state.data = qspr_ensure_record_ids(working_df).reset_index(drop=True)
        st.session_state.target_col = target_col
        st.session_state.smiles_col = smiles_col
        st.session_state.data_quality_applied = True
        st.session_state.data_quality_target_col = target_col
        st.session_state.data_quality_smiles_col = smiles_col
        st.session_state.data_quality_result = result
        st.session_state.data_quality_summary_df = summary_df
        st.session_state.data_quality_audit_df = audit_df
        st.session_state.data_quality_excluded_df = excluded_df
        st.session_state.data_quality_replicates_df = replicates_df
        st.session_state.data_quality_conversions_df = conversions_df
        st.session_state.data_quality_outliers_df = outliers_df
        st.session_state.data_source_note = (
            f"QC исходных данных применён: осталось {len(cleaned_df)} строк; "
            f"исключено {len(excluded_df) if isinstance(excluded_df, pd.DataFrame) else 0}."
        )
        st.session_state.dataset_signature = dataset_signature(
            st.session_state.data,
            file_name=st.session_state.get("uploaded_file_name", ""),
            file_size=st.session_state.get("uploaded_file_size", 0),
        )
        st.session_state.data_quality_check_signature = json.dumps({
            "dataset": st.session_state.dataset_signature,
            "rows": len(st.session_state.data),
            "smiles_col": str(smiles_col),
            "target_col": str(target_col),
            "unit_col": str(unit_col or ""),
            "target_unit": str(target_unit),
            "convert_units": bool(convert_units),
            "censored_policy": censored_policy,
            "replicate_policy": replicate_policy,
            "iqr_multiplier": float(outlier_iqr_multiplier),
            "technical_min": float(technical_min) if use_hard_min else None,
            "technical_max": float(technical_max) if use_hard_max else None,
        }, ensure_ascii=False, sort_keys=True)
        update_analysis_bundle(
            st.session_state,
            "dataset",
            {
                "signature": st.session_state.dataset_signature,
                "file_name": st.session_state.get("uploaded_file_name", ""),
                "file_size": int(st.session_state.get("uploaded_file_size", 0) or 0),
                "rows": int(len(st.session_state.data)),
                "columns": [str(col) for col in st.session_state.data.columns],
                "source": "input_data_quality_control",
            },
        )
        add_log(
            "QC исходных данных применён к рабочему датасету",
            stage="data_quality",
            event="input_data_quality_applied",
            counts={
                "rows_cleaned": len(st.session_state.data),
                "rows_excluded": len(excluded_df) if isinstance(excluded_df, pd.DataFrame) else 0,
            },
        )
        st.rerun()

    return data


@st.cache_data(show_spinner=False, max_entries=16)
def qspr_detect_data_leakage_columns(
    descriptor_cols,
    target_col,
    data=None,
    y=None,
    correlation_threshold=0.995,
    language_cache_key=None,
):
    """
    Ищет потенциальные колонки утечки данных.

    Проверяет:
    - имя дескриптора похоже на целевое свойство;
    - имя содержит target/experimental/source/value/property;
    - числовая колонка почти полностью совпадает с y;
    - числовая колонка почти идеально коррелирует с y.
    """
    descriptor_cols = [] if descriptor_cols is None else list(descriptor_cols)
    target_col = str(target_col)

    target_lower = target_col.lower().strip()

    def normalize_name(name):
        x = str(name).lower().strip()
        for ch in [" ", "_", "-", ".", "/", "\\", "(", ")", "[", "]", "{", "}", "%"]:
            x = x.replace(ch, "")
        return x

    def name_tokens(name):
        return {
            normalize_name(part)
            for part in re.split(r"[^0-9A-Za-zА-Яа-я]+", str(name).lower())
            if normalize_name(part)
        }

    def token_matches_name(token, col_norm, col_tokens):
        token_norm = normalize_name(token)
        if not token_norm:
            return False
        if len(token_norm) <= 3:
            return token_norm in col_tokens or col_norm == token_norm
        return token_norm in col_tokens or token_norm in col_norm

    target_norm = normalize_name(target_col)
    target_name_can_match_inside = len(target_norm) >= 3

    suspicious_tokens = [
        "target",
        "label",
        "property",
        "value",
        "source_value",
        "sourcevalue",
        "experimental",
        "experiment",
        "exp",
        "observed",
        "obs",
        "measured",
        "measurement",
        "real",
        "actual",
        "true",
        "truth",
        "response",
        "endpoint",
        "activity",
    ]

    # Property-specific names are suspicious only for the matching endpoint.
    # Otherwise ordinary molecular descriptors such as Mordred::Mp are falsely
    # treated as a copied target when modelling an unrelated property.
    target_property_tokens = []
    if any(marker in target_norm for marker in ["boil", "bp"]):
        target_property_tokens.extend(["boiling", "boilingpoint", "boil", "bp"])
    if any(marker in target_norm for marker in ["melt", "mp"]):
        target_property_tokens.extend(["melting", "meltingpoint", "mp"])
    if "logp" in target_norm:
        target_property_tokens.extend(["logp_exp", "logpexp"])
    if "solubility" in target_norm:
        target_property_tokens.extend(["solubility_exp", "solubilityexp"])
    suspicious_tokens.extend(target_property_tokens)

    target_parts = [
        p for p in target_lower
        .replace("-", "_")
        .replace(".", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .split("_")
        if len(p) >= 3
    ]

    rows = []
    y_series_for_leakage = None
    y_length_mismatch = False
    numeric_descriptor_cols = set()
    same_ratio_by_col = {}
    corr_by_col = {}
    if data is not None and y is not None:
        try:
            y_values = np.asarray(y).reshape(-1)
            if len(y_values) == len(data):
                y_series_for_leakage = pd.Series(y_values, index=data.index)
                if pd.api.types.is_numeric_dtype(y_series_for_leakage.dtype):
                    y_series_for_leakage = y_series_for_leakage.astype(float, copy=False)
                else:
                    y_series_for_leakage = pd.to_numeric(
                        y_series_for_leakage.astype(str).str.replace(",", ".", regex=False),
                        errors="coerce"
                    )
            else:
                y_length_mismatch = True
        except Exception:
            y_series_for_leakage = None

    if data is not None and y_series_for_leakage is not None:
        existing_cols = [col for col in descriptor_cols if col in data.columns]
        if existing_cols:
            try:
                descriptor_frame = data.loc[:, existing_cols]
                if all(
                    pd.api.types.is_numeric_dtype(dtype)
                    for dtype in descriptor_frame.dtypes
                ):
                    numeric_frame = descriptor_frame.astype(float, copy=False)
                else:
                    numeric_frame = descriptor_frame.apply(
                        lambda series: pd.to_numeric(
                            series.astype(str).str.replace(",", ".", regex=False),
                            errors="coerce",
                        )
                    )
                numeric_descriptor_cols = set(numeric_frame.columns)
                valid_target_mask = y_series_for_leakage.notna()
                if int(valid_target_mask.sum()) >= 5:
                    numeric_valid = numeric_frame.loc[valid_target_mask]
                    y_valid = y_series_for_leakage.loc[valid_target_mask].astype(float)
                    valid_counts = numeric_valid.notna().sum(axis=0)

                    same_matrix = np.isclose(
                        numeric_valid.to_numpy(dtype=float, copy=False),
                        y_valid.to_numpy(dtype=float).reshape(-1, 1),
                        rtol=1e-10,
                        atol=1e-12,
                        equal_nan=False,
                    )
                    same_counts = pd.Series(
                        same_matrix.sum(axis=0),
                        index=numeric_valid.columns,
                    )
                    same_ratios = same_counts.divide(valid_counts.replace(0, np.nan))
                    same_ratio_by_col = {
                        col: float(value)
                        for col, value in same_ratios.items()
                        if pd.notna(value) and int(valid_counts.get(col, 0)) >= 5
                    }

                    corr_series = numeric_valid.corrwith(
                        y_valid,
                        axis=0,
                        method="pearson",
                    )
                    corr_by_col = {
                        col: float(value)
                        for col, value in corr_series.items()
                        if pd.notna(value) and np.isfinite(value)
                    }
            except Exception:
                numeric_descriptor_cols = set()

    for col in descriptor_cols:
        col_str = str(col)
        col_lower = col_str.lower().strip()
        col_norm = normalize_name(col_str)
        col_token_set = name_tokens(col_str)

        explicit_reasons = []
        possible_reasons = []
        strong_predictor_reasons = []
        correlation_to_target = np.nan

        if col_str == target_col:
            explicit_reasons.append(t('data_leakage.reason_identical'))

        if col_lower == target_lower or col_norm == target_norm:
            explicit_reasons.append(t('data_leakage.reason_name_match'))

        if target_name_can_match_inside and target_norm in col_norm:
            possible_reasons.append(t('data_leakage.reason_contains_target'))

        for part in target_parts:
            if token_matches_name(part, col_norm, col_token_set):
                possible_reasons.append(t('data_leakage.reason_contains_part', part=part))

        for token in suspicious_tokens:
            if token_matches_name(token, col_norm, col_token_set):
                possible_reasons.append(t('data_leakage.reason_suspicious_token', token=token))

        explicit_name_tokens = {
            "y",
            "target",
            "targetcopy",
            "copyoftarget",
            "predictedy",
            "predy",
            "ypred",
            "yhat",
            "ytrue",
            "truey",
            "prediction",
            "predicted",
            "residual",
            "residuals",
            "error",
        }
        if col_norm in explicit_name_tokens:
            explicit_reasons.append("explicit target-derived column name")

        if y_length_mismatch:
            possible_reasons.append("target length does not match data rows; leakage correlation check skipped")

        if y_series_for_leakage is not None and col in numeric_descriptor_cols:
            try:
                same_ratio = same_ratio_by_col.get(col)
                if same_ratio is not None and same_ratio >= 0.98:
                    possible_reasons.append(t('data_leakage.reason_near_identical', ratio=same_ratio))

                corr = corr_by_col.get(col)
                if corr is not None:
                    correlation_to_target = float(corr)

                    if abs(float(corr)) >= correlation_threshold:
                        strong_predictor_reasons.append(t('data_leakage.reason_high_correlation', corr=float(corr)))

            except Exception:
                pass

        if explicit_reasons:
            leakage_class = "explicit_leakage"
            reasons = explicit_reasons + possible_reasons + strong_predictor_reasons
            recommendation = "remove_before_training"
        elif possible_reasons:
            leakage_class = "possible_leakage"
            reasons = possible_reasons + strong_predictor_reasons
            recommendation = "review_origin_before_training"
        elif strong_predictor_reasons:
            leakage_class = "strong_predictor"
            reasons = strong_predictor_reasons
            recommendation = "keep_if_physically_meaningful"
        else:
            leakage_class = ""
            reasons = []
            recommendation = ""

        if reasons:
            rows.append({
                t('data_leakage.col'): col_str,
                t('data_leakage.reasons'): "; ".join(sorted(set(reasons))),
                t('data_leakage.recommendation'): t('data_leakage.recommendation_text'),
                "leakage_class": leakage_class,
                "correlation_to_target": correlation_to_target,
                "recommended_action": recommendation,
            })

    return pd.DataFrame(rows)


def qspr_leakage_has_blockers(leakage_df):
    if leakage_df is None or not isinstance(leakage_df, pd.DataFrame) or leakage_df.empty:
        return False
    if "leakage_class" not in leakage_df.columns:
        return True
    blocking = {"explicit_leakage", "possible_leakage"}
    return bool(leakage_df["leakage_class"].astype(str).isin(blocking).any())


def qspr_show_data_leakage_warning(leakage_df, title=t('data_leakage.warning_title')):
    """
    Показывает предупреждение об утечке данных.
    """
    if leakage_df is None or not isinstance(leakage_df, pd.DataFrame) or leakage_df.empty:
        return False

    if qspr_leakage_has_blockers(leakage_df):
        st.warning(t('data_leakage.warning_text'))
    else:
        st.info(t("data_leakage.strong_predictor_info"))

    with st.expander(title, expanded=True):
        st.dataframe(
            leakage_df,
            width="stretch",
            hide_index=True
        )

    return True

def qspr_descriptor_name_match(name, contains=None, startswith=None, exact=None):
    """
    Проверяет, относится ли имя дескриптора к группе по простым правилам.
    """
    name_str = str(name)
    name_low = name_str.lower()

    contains = contains or []
    startswith = startswith or []
    exact = exact or []

    for x in exact:
        if name_str == x:
            return True

    for x in startswith:
        if name_str.startswith(x):
            return True

    for x in contains:
        if str(x).lower() in name_low:
            return True

    return False


def qspr_make_descriptor_groups(names, rules):
    """
    Делит список имён дескрипторов на группы.
    rules:
    {
        "Группа": {
            "contains": [...],
            "startswith": [...],
            "exact": [...]
        }
    }
    """
    names = list(names or [])
    groups = {}
    used = set()

    for group_name, rule in rules.items():
        selected = []

        for name in names:
            if qspr_descriptor_name_match(
                name,
                contains=rule.get("contains", []),
                startswith=rule.get("startswith", []),
                exact=rule.get("exact", [])
            ):
                selected.append(name)
                used.add(name)

        groups[group_name] = selected

    other = [name for name in names if name not in used]

    if other:
        groups[t('descriptor_groups.other')] = other

    return groups


def qspr_descriptor_group_checkboxes(
    title,
    groups,
    key_prefix,
    expanded=False
):
    """
    Рисует раскрывающийся список чекбоксов групп дескрипторов.
    Возвращает список выбранных имён дескрипторов.
    """
    selected_names = []

    total_count = sum(len(v) for v in groups.values())

    with st.expander(f"{title} ({total_count})", expanded=expanded):
        col_a, col_b = st.columns(2)

        with col_a:
            select_all = st.checkbox(
                t('descriptor_groups.select_all'),
                value=True,
                key=f"{key_prefix}_select_all"
            )

        with col_b:
            show_details = st.checkbox(
                t('descriptor_groups.show_details'),
                value=False,
                key=f"{key_prefix}_show_details"
            )

        for group_name, names in groups.items():
            if not names:
                continue

            use_group = st.checkbox(
                f"{group_name} ({len(names)})",
                value=select_all,
                key=f"{key_prefix}_{group_name}"
            )

            if use_group:
                selected_names.extend(names)

            if show_details:
                st.caption(", ".join([str(x) for x in names[:80]]))
                if len(names) > 80:
                    st.caption(t('descriptor_groups.more', count=len(names) - 80))

        st.caption(t('descriptor_groups.selected_count', selected=len(set(selected_names)), total=total_count))

    return sorted(set(selected_names))


def qspr_descriptor_group_selection_ui(mode, desc_lists):
    """
    UI выбора групп RDKit / Mordred / PaDEL под текущий режим расчёта.
    Возвращает allowed_rdkit_names, allowed_mordred_names, allowed_padel_names.

    Логика режимов:
    - RDKit: только RDKit-группы;
    - Mordred: RDKit + уникальные Mordred;
    - Умный: RDKit + уникальные Mordred + уникальные PaDEL;
    - max_coverage: RDKit + Mordred + all available PaDEL.
    """
    desc_lists = desc_lists or {}

    rdkit_all = desc_lists.get("rdkit_all", []) or []
    mordred_unique = desc_lists.get("mordred_unique", []) or []
    padel_unique = desc_lists.get("padel_unique", []) or []

    padel_all = (
        desc_lists.get("padel_all", [])
        or desc_lists.get("padel_descriptors_all", [])
        or desc_lists.get("padel_all_descriptors", [])
        or []
    )

    padel_fingerprints = desc_lists.get("padel_fingerprints", []) or []
    padel_1d2d = desc_lists.get("padel_1d2d", []) or []

    if mode == "max_coverage":
        if padel_all:
            padel_source_names = padel_all
            padel_source_label = t('descriptor_groups.padel_all_label',
                total=len(padel_all),
                fp=len(padel_fingerprints),
                desc=len(padel_1d2d)
            )
        else:
            padel_source_names = padel_unique
            padel_source_label = t('descriptor_groups.padel_unique_only_label',
                total=len(padel_unique)
            )
    else:
        padel_source_names = padel_unique
        padel_source_label = t('descriptor_groups.padel_unique_rdkit_mordred_label',
            total=len(padel_unique)
        )

    rdkit_rules = {
        t('descriptor_groups.rdkit_mass'): {
            "exact": [
                "MolWt",
                "HeavyAtomMolWt",
                "ExactMolWt",
                "NumValenceElectrons",
                "NumRadicalElectrons",
                "HeavyAtomCount",
            ],
            "contains": ["Wt", "AtomCount"]
        },
        t('descriptor_groups.rdkit_lipinski'): {
            "exact": [
                "TPSA",
                "NumHAcceptors",
                "NumHDonors",
                "NumRotatableBonds",
                "NHOHCount",
                "NOCount",
                "RingCount",
                "FractionCSP3",
            ],
            "contains": ["Lipinski"]
        },
        t('descriptor_groups.rdkit_logp'): {
            "exact": ["MolLogP", "MolMR"],
            "contains": ["Crippen"]
        },
        t('descriptor_groups.rdkit_estate'): {
            "contains": ["EState"]
        },
        t('descriptor_groups.rdkit_bcut'): {
            "startswith": ["BCUT2D"]
        },
        t('descriptor_groups.rdkit_autocorr'): {
            "startswith": ["AUTOCORR2D"]
        },
        t('descriptor_groups.rdkit_chi_kappa'): {
            "startswith": ["Chi", "Kappa"]
        },
        t('descriptor_groups.rdkit_peoe_vsa'): {
            "startswith": ["PEOE_VSA"]
        },
        t('descriptor_groups.rdkit_smr_vsa'): {
            "startswith": ["SMR_VSA"]
        },
        t('descriptor_groups.rdkit_slogp_vsa'): {
            "startswith": ["SlogP_VSA"]
        },
        t('descriptor_groups.rdkit_estate_vsa'): {
            "startswith": ["EState_VSA", "VSA_EState"]
        },
        t('descriptor_groups.rdkit_fragments'): {
            "startswith": ["fr_"]
        },
        t('descriptor_groups.rdkit_topological'): {
            "exact": [
                "BertzCT",
                "BalabanJ",
                "Ipc",
                "HallKierAlpha",
                "LabuteASA",
            ],
            "contains": ["qed"]
        },
    }

    mordred_rules = {
        t('descriptor_groups.mordred_constitutional'): {
            "contains": ["Atom", "Count", "Weight", "Constitutional"]
        },
        t('descriptor_groups.mordred_topological'): {
            "contains": [
                "Topo",
                "Wiener",
                "Zagreb",
                "Kappa",
                "Chi",
                "Balaban",
                "Walk",
                "Path",
                "Distance",
                "Matrix",
            ]
        },
        t('descriptor_groups.mordred_ring_aromatic'): {
            "contains": ["Ring", "Aromatic"]
        },
        t('descriptor_groups.mordred_charge_estate'): {
            "contains": ["Charge", "EState", "Polar", "TopoPSA", "HydrogenBond"]
        },
        t('descriptor_groups.mordred_logp'): {
            "contains": ["LogP", "SLogP", "LogS"]
        },
        t('descriptor_groups.mordred_bcut_autocorr'): {
            "contains": ["BCUT", "Autocorrelation"]
        },
        t('descriptor_groups.mordred_3d_geometry'): {
            "contains": [
                "MoRSE",
                "Moment",
                "Inertia",
                "PBF",
                "Geometrical",
                "Gravitational",
            ]
        },
        t('descriptor_groups.mordred_information'): {
            "contains": ["Information", "Complexity"]
        },
        t('descriptor_groups.mordred_volume_surface'): {
            "contains": ["Volume", "Vdw", "Surface", "Area"]
        },
    }

    padel_rules = {
        t('descriptor_groups.padel_fingerprints'): {
            "contains": ["FP", "Fingerprint", "PubchemFP", "SubFP", "KRF", "MACCS"]
        },
        t('descriptor_groups.padel_topological'): {
            "contains": ["Topo", "ETA", "ATSC", "AATS", "MATS", "GATS"]
        },
        t('descriptor_groups.padel_charge_estate'): {
            "contains": ["EState", "Estate", "Charge"]
        },
        t('descriptor_groups.padel_vsa_surface'): {
            "contains": ["VSA", "Surface", "TPSA"]
        },
        t('descriptor_groups.padel_bcut_burden'): {
            "contains": ["BCUT", "Burden"]
        },
        t('descriptor_groups.padel_acid_base'): {
            "contains": ["nAcid", "nBase", "HBD", "HBA", "RotB"]
        },
        t('descriptor_groups.padel_logp'): {
            "contains": ["LogP", "ALogP", "XLogP", "MLogP"]
        },
    }

    rdkit_groups = qspr_make_descriptor_groups(rdkit_all, rdkit_rules)
    mordred_groups = qspr_make_descriptor_groups(mordred_unique, mordred_rules)
    padel_groups = qspr_make_descriptor_groups(padel_source_names, padel_rules)

    use_rdkit = mode in {
        "rdkit_fast",
        "mordred",
        "mordred_padel_unique",
        "max_coverage",
    }

    use_mordred = mode in {
        "mordred",
        "mordred_padel_unique",
        "max_coverage",
    }

    use_padel = mode in {
        "mordred_padel_unique",
        "max_coverage",
    }

    st.markdown(t('descriptor_groups.molecular_groups_title'))

    allowed_rdkit_names = None
    allowed_mordred_names = None
    allowed_padel_names = None

    if use_rdkit:
        allowed_rdkit_names = qspr_descriptor_group_checkboxes(
            t('descriptor_groups.rdkit_checkbox_title'),
            rdkit_groups,
            key_prefix=f"rdkit_descriptor_groups_{mode}",
            expanded=False
        )

    if use_mordred:
        allowed_mordred_names = qspr_descriptor_group_checkboxes(
            t('descriptor_groups.mordred_checkbox_title'),
            mordred_groups,
            key_prefix=f"mordred_descriptor_groups_{mode}",
            expanded=False
        )

    if use_padel:
        if mode == "max_coverage" and not padel_all:
            st.warning(t('descriptor_groups.warning_max_accuracy_no_padel_all'))

        if mode == "mordred_padel_unique":
            st.info(t('descriptor_groups.info_smart_mode', count=len(padel_unique)))

        if mode == "max_coverage":
            st.info(t('descriptor_groups.info_max_accuracy_mode',
                total=len(padel_all),
                unique=len(padel_unique)
            ))

        allowed_padel_names = qspr_descriptor_group_checkboxes(
            padel_source_label,
            padel_groups,
            key_prefix=f"padel_descriptor_groups_{mode}",
            expanded=False
        )

    total_selected = 0

    for selected in [
        allowed_rdkit_names,
        allowed_mordred_names,
        allowed_padel_names,
    ]:
        if selected is not None:
            total_selected += len(selected)

    if total_selected == 0:
        st.warning(t('descriptor_groups.warning_no_groups_selected'))
    else:
        st.caption(t('descriptor_groups.caption_total_selected', count=total_selected))

    return allowed_rdkit_names, allowed_mordred_names, allowed_padel_names

def spectra_resolve_saved_files_from_message(result_row):
    """
    Пытается восстановить raw_file / processed_file по сообщению вида:
    'Спектр скачан и сохранён как IR_NIST_gas_XXXX_001'
    или
    'MoNA: масс-спектр скачан и сохранён как Mass_MASSBANK_gas_XXXX_001'

    Это нужно, если spectra_search_one_compound сообщает о сохранении,
    но не возвращает raw_file / processed_file.
    """
    import re
    import glob

    row = dict(result_row or {})

    raw_file = str(row.get("raw_file", "")).strip()
    processed_file = str(row.get("processed_file", "")).strip()

    if raw_file or processed_file:
        return row

    message = str(row.get("message", "")).strip()
    spectrum_type = str(row.get("spectrum_type", "")).strip()

    if not message:
        return row

    match = re.search(r"сохран[ёе]н(?:\s+как)?\s+([A-Za-z0-9_\-]+)", message)

    if not match:
        return row

    base_name = match.group(1).strip()

    if not base_name:
        return row

    candidate_dirs = []

    if spectrum_type == "IR":
        candidate_dirs.extend([
            SPECTRA_IR_RAW_DIR,
            SPECTRA_IR_PROCESSED_DIR,
        ])

    elif spectrum_type == "Mass":
        candidate_dirs.extend([
            SPECTRA_MASS_RAW_DIR,
            SPECTRA_MASS_PROCESSED_DIR,
        ])

    else:
        candidate_dirs.extend([
            SPECTRA_IR_RAW_DIR,
            SPECTRA_IR_PROCESSED_DIR,
            SPECTRA_MASS_RAW_DIR,
            SPECTRA_MASS_PROCESSED_DIR,
        ])

    found_raw = ""
    found_processed = ""

    for folder in candidate_dirs:
        if not os.path.isdir(folder):
            continue

        patterns = [
            os.path.join(folder, base_name + ".*"),
            os.path.join(folder, base_name + "_processed.*"),
            os.path.join(folder, "*" + base_name + "*"),
        ]

        for pattern in patterns:
            for path in glob.glob(pattern):
                norm_path = os.path.normpath(path)

                lower_path = norm_path.lower()

                if "raw_jdx" in lower_path and not found_raw:
                    found_raw = norm_path

                if "processed" in lower_path and not found_processed:
                    found_processed = norm_path

    if found_raw:
        row["raw_file"] = found_raw

    if found_processed:
        row["processed_file"] = found_processed

    return row

def _spectra_build_search_cache_lookup_legacy():
    """
    Быстро строит словари журнала уже проверенных спектров.

    Логика:
    если InChIKey + тип спектра уже встречались в журнале,
    значит это вещество уже проверялось и не должно повторно уходить
    во внешний поиск, даже если спектр тогда не был найден.
    """
    try:
        cache_df = spectra_core_module.spectra_load_search_cache()
    except Exception:
        cache_df = pd.DataFrame()

    lookup_by_inchikey = {}
    lookup_by_smiles = {}

    if cache_df is None or cache_df.empty:
        return lookup_by_inchikey, lookup_by_smiles

    work = cache_df.copy()

    required_cols = [
        "inchikey",
        "canonical_smiles",
        "spectrum_type",
        "final_status",
        "spectrum_status",
        "selected_source",
        "candidate_count",
        "spectrum_id",
        "raw_file",
        "processed_file",
        "message",
        "date_checked",
    ]

    for col in required_cols:
        if col not in work.columns:
            work[col] = ""

    work["inchikey"] = work["inchikey"].astype(str).str.strip()
    work["canonical_smiles"] = work["canonical_smiles"].astype(str).str.strip()
    work["_spectrum_type_norm"] = work["spectrum_type"].astype(str).apply(
        spectra_core_module.spectra_normalize_spectrum_type
    )

    # Более свежие записи должны перезаписывать старые.
    for _, row in work.iterrows():
        row_dict = row.to_dict()

        cache_type = str(row_dict.get("_spectrum_type_norm", "")).strip()
        cache_inchikey = str(row_dict.get("inchikey", "")).strip()
        cache_smiles = str(row_dict.get("canonical_smiles", "")).strip()

        if not row_dict.get("final_status", ""):
            row_dict["final_status"] = row_dict.get("spectrum_status", "")

        if cache_inchikey and cache_type:
            lookup_by_inchikey[(cache_inchikey, cache_type)] = row_dict

        if cache_smiles and cache_type:
            lookup_by_smiles[(cache_smiles, cache_type)] = row_dict

    return lookup_by_inchikey, lookup_by_smiles

def spectra_build_existing_bank_lookup():
    """
    Строит быстрые lookup-наборы по spectra_index.csv.

    Возвращает:
    - bank_by_inchikey: {(inchikey, spectrum_type): record}
    - bank_by_smiles: {(canonical_smiles, spectrum_type): record}

    Это отвечает на вопрос:
    есть ли уже спектр в локальной spectra_bank?
    """
    bank_by_inchikey = {}
    bank_by_smiles = {}

    try:
        index_df = spectra_core_module.spectra_load_index()
    except Exception:
        index_df = pd.DataFrame()

    if index_df is None or index_df.empty:
        return bank_by_inchikey, bank_by_smiles

    work = index_df.copy()

    required_cols = [
        "inchikey",
        "canonical_smiles",
        "spectrum_type",
        "active",
        "source",
        "source_database",
        "spectrum_id",
        "raw_file",
        "processed_file",
        "status",
    ]

    for col in required_cols:
        if col not in work.columns:
            work[col] = ""

    work["inchikey"] = work["inchikey"].astype(str).str.strip()
    work["canonical_smiles"] = work["canonical_smiles"].astype(str).str.strip()
    work["_spectrum_type_norm"] = work["spectrum_type"].astype(str).apply(
        spectra_core_module.spectra_normalize_spectrum_type
    )

    active_values = ["true", "1", "yes", "y", "да", "active", ""]

    work["_active_norm"] = (
        work["active"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(active_values)
    )

    work = work[work["_active_norm"]].copy()

    for _, row in work.iterrows():
        row_dict = row.to_dict()

        spectrum_type = str(row_dict.get("_spectrum_type_norm", "")).strip()
        inchikey = str(row_dict.get("inchikey", "")).strip()
        canonical_smiles = str(row_dict.get("canonical_smiles", "")).strip()

        if inchikey and spectrum_type:
            bank_by_inchikey[(inchikey, spectrum_type)] = row_dict

        if canonical_smiles and spectrum_type:
            bank_by_smiles[(canonical_smiles, spectrum_type)] = row_dict

    return bank_by_inchikey, bank_by_smiles


def spectra_build_search_cache_lookup():
    """
    Строит быстрые lookup-словари журнала проверенных спектров.

    Важная логика:
    если InChIKey + тип спектра уже есть в журнале,
    значит это вещество уже проверялось.

    Не важно, был ли спектр найден или нет.
    Не важно, какой набор источников был выбран.
    Повторно гонять внешний поиск не нужно.
    """
    cache_by_inchikey = {}
    cache_by_smiles = {}

    try:
        cache_df = spectra_core_module.spectra_load_search_cache()
    except Exception:
        cache_df = pd.DataFrame()

    if cache_df is None or cache_df.empty:
        return cache_by_inchikey, cache_by_smiles

    work = cache_df.copy()

    required_cols = [
        "inchikey",
        "canonical_smiles",
        "spectrum_type",
        "final_status",
        "spectrum_status",
        "selected_source",
        "candidate_count",
        "spectrum_id",
        "raw_file",
        "processed_file",
        "message",
        "date_checked",
    ]

    for col in required_cols:
        if col not in work.columns:
            work[col] = ""

    work["inchikey"] = work["inchikey"].astype(str).str.strip()
    work["canonical_smiles"] = work["canonical_smiles"].astype(str).str.strip()
    work["_spectrum_type_norm"] = work["spectrum_type"].astype(str).apply(
        spectra_core_module.spectra_normalize_spectrum_type
    )

    for _, row in work.iterrows():
        row_dict = row.to_dict()

        spectrum_type = str(row_dict.get("_spectrum_type_norm", "")).strip()
        inchikey = str(row_dict.get("inchikey", "")).strip()
        canonical_smiles = str(row_dict.get("canonical_smiles", "")).strip()

        if not row_dict.get("final_status", ""):
            row_dict["final_status"] = row_dict.get("spectrum_status", "")

        if inchikey and spectrum_type:
            cache_by_inchikey[(inchikey, spectrum_type)] = row_dict

        if canonical_smiles and spectrum_type:
            cache_by_smiles[(canonical_smiles, spectrum_type)] = row_dict

    return cache_by_inchikey, cache_by_smiles


def spectra_make_skipped_result_row(
    compound,
    spectrum_type,
    status,
    message,
    selected_source="",
    candidate_count=0,
    spectrum_id="",
    raw_file="",
    processed_file="",
):
    """
    Формирует строку результата для пропущенных задач:
    - уже есть в spectra_bank;
    - уже проверялось в журнале;
    - некорректная структура.
    """
    return {
        "source_line_number": compound.get(
            "source_line_number",
            compound.get("row_index", "")
        ),
        "compound_id": compound.get("compound_id", ""),
        "name": compound.get("name", ""),
        "cas": compound.get("cas", ""),
        "input_smiles": compound.get("input_smiles", ""),
        "canonical_smiles": compound.get("canonical_smiles", ""),
        "inchikey": compound.get("inchikey", ""),
        "structure_status": compound.get("structure_status", ""),
        "spectrum_type": spectra_core_module.spectra_normalize_spectrum_type(spectrum_type),
        "spectrum_status": status,
        "selected_source": selected_source,
        "candidate_count": candidate_count,
        "spectrum_id": spectrum_id,
        "raw_file": raw_file,
        "processed_file": processed_file,
        "message": message,
    }

LOG_STAGES = {
    "SYSTEM",
    "DATA_UPLOAD",
    "DATA_VALIDATION",
    "SAOD",
    "DESCRIPTORS",
    "FEATURE_SELECTION",
    "MODEL_TRAINING",
    "VALIDATION",
    "MODEL_COMPARISON",
    "Y_RANDOMIZATION",
    "BOOTSTRAP",
    "APPLICABILITY_DOMAIN",
    "RESIDUAL_DIAGNOSTICS",
    "DESCRIPTOR_IMPORTANCE",
    "PREDICTION",
    "UNCERTAINTY",
    "SPECTRAL_SEARCH",
    "REPORT",
    "EXPORT",
}

LOG_STAGE_ALIASES = {
    "system": "SYSTEM",
    "data_upload": "DATA_UPLOAD",
    "data_validation": "DATA_VALIDATION",
    "saod": "SAOD",
    "descriptor_calculation": "DESCRIPTORS",
    "descriptor_filtering": "FEATURE_SELECTION",
    "model_training": "MODEL_TRAINING",
    "model_validation": "VALIDATION",
    "model_comparison": "MODEL_COMPARISON",
    "error_analysis": "RESIDUAL_DIAGNOSTICS",
    "prediction": "PREDICTION",
    "applicability_domain": "APPLICABILITY_DOMAIN",
    "uncertainty": "UNCERTAINTY",
    "spectral_search": "SPECTRAL_SEARCH",
    "export": "EXPORT",
    "report": "REPORT",
}

LOG_LEVELS = {"INFO", "WARNING", "ERROR", "DEBUG"}


def _log_normalize_level(level):
    normalized = str(level or "INFO").upper().strip()
    return normalized if normalized in LOG_LEVELS else "INFO"


def _log_normalize_stage(stage):
    raw = str(stage or "SYSTEM").strip()
    alias = LOG_STAGE_ALIASES.get(raw.lower())
    if alias:
        return alias
    normalized = raw.upper()
    return normalized if normalized in LOG_STAGES else "SYSTEM"


def _log_compact_mapping(mapping):
    if not mapping:
        return ""
    parts = []
    for key, value in dict(mapping).items():
        if value is None or value == "":
            continue
        if isinstance(value, float):
            parts.append(f"{key}={value:.4g}")
        elif isinstance(value, dict):
            compact = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            if len(compact) > 180:
                compact = compact[:177] + "..."
            parts.append(f"{key}={compact}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _log_format_event(event, include_details=True):
    event_details = dict(event.get("details", {}) or {})
    for legacy_key in ("counts", "metrics", "context"):
        if event.get(legacy_key):
            event_details.update(dict(event.get(legacy_key, {})))
    detail_text = _log_compact_mapping(event_details) if include_details else ""
    suffix = f" ({detail_text})" if detail_text else ""
    event_time = event.get("time") or str(event.get("timestamp", ""))[-8:] or "--:--:--"
    return (
        f"[{event_time}] {_log_normalize_level(event.get('level'))} | "
        f"{_log_normalize_stage(event.get('stage'))} | {event.get('message', '')}{suffix}"
    )


def _analysis_config_hash(config_payload):
    payload = {
        "analysis_config": config_payload,
        "algorithm_versions": dict(ALGORITHM_VERSIONS),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8", errors="replace")
    ).hexdigest()


def _current_reproducibility_context(details=None):
    details = dict(details or {})
    config_payload = analysis_config_to_dict(analysis_config_from_session(st.session_state))
    desc_names = st.session_state.get("desc_names") or st.session_state.get("molecular_desc_names") or []
    data_obj = st.session_state.get("data")
    record_count = None
    try:
        if data_obj is not None:
            record_count = int(len(data_obj))
    except Exception:
        record_count = None
    descriptor_count = None
    try:
        descriptor_count = int(len(desc_names))
    except Exception:
        descriptor_count = None
    model_params = details.get("model_params", details.get("params", {}))
    return {
        "dataset_hash": st.session_state.get("dataset_signature", ""),
        "config_hash": _analysis_config_hash(config_payload),
        "random_seed": config_payload.get("random_seed"),
        "model_params": model_params if isinstance(model_params, dict) else {},
        "descriptor_count": descriptor_count,
        "record_count": record_count,
    }


def add_event_log(stage, message, level="info", details=None, event=None):
    """Adds one structured research-journal event."""
    if "logs" not in st.session_state:
        st.session_state.logs = []
    if "log_events" not in st.session_state:
        st.session_state.log_events = []

    level = _log_normalize_level(level)
    stage = _log_normalize_stage(stage)
    now = datetime.now()
    now_iso = now.isoformat(timespec="seconds")
    if not st.session_state.get("analysis_started_at"):
        st.session_state.analysis_started_at = now_iso
    st.session_state.analysis_finished_at = now_iso
    details_payload = dict(details or {})
    details_payload.setdefault("reproducibility", _current_reproducibility_context(details_payload))

    entry = {
        "timestamp": now_iso,
        "time": now.strftime("%H:%M:%S"),
        "stage": stage,
        "event": str(event or "event"),
        "level": level,
        "message": str(message),
        "details": details_payload,
    }
    st.session_state.log_events.append(entry)
    st.session_state.logs.append(_log_format_event(entry))

    if level in {"ERROR", "WARNING"}:
        augur_log_message(
            module="qspr_app",
            function="add_event_log",
            level=level,
            message=message,
            params={"stage": stage, "event": entry["event"], "details": entry["details"]},
            run_context={"augur_mode": os.environ.get("AUGUR_MODE", "")},
        )

    if len(st.session_state.log_events) > 500:
        st.session_state.log_events = st.session_state.log_events[-500:]
    if len(st.session_state.logs) > 500:
        st.session_state.logs = st.session_state.logs[-500:]

def render_spectra_search_results_if_available():
    results = st.session_state.get("spectra_search_results")
    if not isinstance(results, pd.DataFrame):
        return False

    search_results_df = results.copy()
    if search_results_df.empty:
        return False

    st.subheader(t('spectra.results_subheader'))

    status = st.session_state.get("spectra_search_status", "")
    if status == "stopped_by_user":
        st.info(t("spectra.search_stopped_by_user"))

    if is_admin() and st.button(t('spectra.clear_results_button'), key="clear_spectra_search_results_global"):
        del st.session_state.spectra_search_results
        st.session_state.pop("spectra_search_status", None)
        st.session_state.pop("spectra_search_total_tasks", None)
        st.rerun()

    if "spectrum_status" not in search_results_df.columns:
        st.warning(t('spectra.old_or_invalid_result'))
        st.dataframe(search_results_df, width="stretch")
        return True

    for col in [
        "spectrum_status",
        "spectrum_type",
        "inchikey",
        "canonical_smiles",
        "source_line_number",
        "name",
        "input_smiles",
        "_from_real_search",
    ]:
        if col not in search_results_df.columns:
            search_results_df[col] = False if col == "_from_real_search" else ""

    status_norm = search_results_df["spectrum_status"].astype(str).str.strip().str.lower()
    type_norm = search_results_df["spectrum_type"].astype(str).str.strip().apply(spectra_core_module.spectra_normalize_spectrum_type)
    real_search_mask = (
        search_results_df["_from_real_search"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "true", "yes", "y"])
    )
    summary_scope_mask = real_search_mask if bool(real_search_mask.any()) else pd.Series(True, index=search_results_df.index)
    found_mask = status_norm.isin(["found_downloaded", "already_in_bank"]) & summary_scope_mask
    found_ir_count = int((found_mask & (type_norm == "IR")).sum())
    found_mass_count = int((found_mask & (type_norm == "Mass")).sum())
    set_found_mask = status_norm.isin(["found_downloaded", "already_in_bank"])
    set_ir_count = int((set_found_mask & (type_norm == "IR")).sum())
    set_mass_count = int((set_found_mask & (type_norm == "Mass")).sum())
    set_total_spectra_count = set_ir_count + set_mass_count
    not_found_count = int((status_norm == "not_found_in_all_sources").sum())
    api_error_count = int(status_norm.isin(["api_error", "search_error", "download_error"]).sum())
    parse_error_count = int(status_norm.isin(["parse_error", "no_numeric_spectrum"]).sum())
    processed_count = int(len(search_results_df))
    total_expected = st.session_state.get("spectra_search_total_tasks")
    if total_expected is None:
        total_expected = processed_count

    last_row = search_results_df.iloc[-1]
    last_line = last_row.get("source_line_number", "")
    last_compound = (
        str(last_row.get("name", "")).strip()
        or str(last_row.get("canonical_smiles", "")).strip()
        or str(last_row.get("input_smiles", "")).strip()
        or "—"
    )

    summary_df = pd.DataFrame({
        "Показатель": [
            "Обработано / всего",
            "Найдено",
            "Не найдено",
            "Ошибки API",
            "Ошибки парсинга",
            "Последняя обработанная строка",
            "Последнее вещество",
        ],
        "Значение": [
            f"{processed_count} / {total_expected}",
            int(found_mask.sum()),
            not_found_count,
            api_error_count,
            parse_error_count,
            last_line,
            last_compound,
        ],
    })
    summary_df = pd.concat([
        summary_df.iloc[:2],
        pd.DataFrame({
            summary_df.columns[0]: ["Найдено IR", "Найдено Mass"],
            summary_df.columns[1]: [found_ir_count, found_mass_count],
        }),
        summary_df.iloc[2:],
    ], ignore_index=True)
    summary_df = pd.concat([
        summary_df.iloc[:4],
        pd.DataFrame({
            summary_df.columns[0]: [
                "Есть в наборе IR",
                "Есть в наборе Mass",
                "Всего спектров в наборе",
            ],
            summary_df.columns[1]: [
                set_ir_count,
                set_mass_count,
                set_total_spectra_count,
            ],
        }),
        summary_df.iloc[4:],
    ], ignore_index=True)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    search_results_df["_spectrum_status_norm"] = status_norm
    search_results_df["_spectrum_type_norm"] = (
        search_results_df["spectrum_type"]
        .astype(str)
        .str.strip()
        .apply(spectra_core_module.spectra_normalize_spectrum_type)
    )

    status_summary = (
        search_results_df
        .groupby("spectrum_status")
        .size()
        .reset_index(name=t('spectra.status_count'))
        .rename(columns={"spectrum_status": t('spectra.status_label')})
        .sort_values(t('spectra.status_count'), ascending=False)
    )
    st.dataframe(status_summary, width="stretch", hide_index=True)

    with st.expander(t('spectra.show_full_table_expander'), expanded=True):
        st.dataframe(
            search_results_df.drop(
                columns=["_from_real_search", "_from_real_search_bool"],
                errors="ignore",
            ),
            width="stretch",
            hide_index=True,
        )

    csv_search = search_results_df.drop(
        columns=[
            "_spectrum_status_norm",
            "_spectrum_type_norm",
            "_from_real_search",
            "_from_real_search_bool",
        ],
        errors="ignore",
    ).pipe(qspr_core.qspr_csv_download_bytes)
    st.download_button(
        t("spectra.download_current_results_csv"),
        csv_search,
        "spectra_search_results_current.csv",
        "text/csv",
        key="download_current_spectra_search_results",
    )
    return True

def add_log(
    message,
    level="INFO",
    *,
    stage="SYSTEM",
    event="event",
    details=None,
    counts=None,
    metrics=None,
    context=None,
    warnings=None,
    debug=None,
):
    """Compatibility wrapper for old add_log calls."""
    merged_details = {}
    for value in (details, counts, metrics, context):
        if value:
            merged_details.update(dict(value))
    if warnings:
        merged_details["warnings"] = "; ".join(map(str, warnings))
    if debug:
        merged_details.update({f"debug_{k}": v for k, v in dict(debug).items()})
    add_event_log(stage=stage, message=message, level=level, details=merged_details, event=event)


def log_streamlit_message(stage, message, level="warning", details=None, event=None):
    add_event_log(stage=stage, message=message, level=level, details=details, event=event)


def qspr_log_exception(module, function, exc, params=None):
    try:
        path = augur_log_exception(
            module=module,
            function=function,
            exc=exc,
            params=params or {},
            run_context={
                "augur_mode": os.environ.get("AUGUR_MODE", ""),
                "python": sys.version.split()[0],
            },
        )
        st.session_state["last_system_error_log"] = path
        return path
    except Exception:
        return ""


VALIDATION_LABELS_RU = {
    "excellent": "отличное",
    "good": "хорошее",
    "acceptable": "приемлемое",
    "weak": "слабое",
    "bad": "плохое",
    "unstable": "нестабильное",
    "undefined": "не определено",
}


def _safe_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _fmt_metric(value, digits=2):
    value = _safe_float(value)
    return "NA" if value is None else f"{value:.{digits}f}"


def _fmt_mean_std(mean_value, std_value, digits=2):
    return f"{_fmt_metric(mean_value, digits)}±{_fmt_metric(std_value, digits)}"


def interpret_validation_quality(
    r2=None,
    q2=None,
    rmse=None,
    mae=None,
    y_std=None,
    metric_std=None,
    method=None,
):
    score = _safe_float(q2 if q2 is not None else r2)
    rmse_value = _safe_float(rmse)
    y_std_value = _safe_float(y_std)
    metric_std_value = _safe_float(metric_std)
    reasons = []

    if score is None:
        label = "undefined"
        level = "warning"
        reasons.append("метрика R²/Q² не рассчитана")
    elif score >= 0.85 and (
        rmse_value is None or y_std_value in (None, 0) or rmse_value / y_std_value < 0.30
    ):
        label = "excellent"
        level = "info"
        reasons.append("R²/Q² >= 0.85")
    elif score >= 0.70:
        label = "good"
        level = "info"
        reasons.append("R²/Q² >= 0.70")
    elif score >= 0.50:
        label = "acceptable"
        level = "info"
        reasons.append("R²/Q² >= 0.50")
    elif score >= 0.30:
        label = "weak"
        level = "warning"
        reasons.append("R²/Q² < 0.50")
    else:
        label = "bad"
        level = "error"
        reasons.append("R²/Q² < 0.30")

    if rmse_value is not None and y_std_value not in (None, 0):
        rmse_ratio = rmse_value / y_std_value
        if rmse_ratio > 0.50:
            level = "warning" if level == "info" else level
            reasons.append("RMSE/std(y) > 0.50")
        if score is not None and score >= 0.85 and rmse_ratio >= 0.30 and label == "excellent":
            label = "good"
            reasons.append("RMSE/std(y) не подтверждает отличный результат")

    if metric_std_value is not None and metric_std_value > 0.20:
        label = "unstable"
        level = "warning"
        reasons.append("разброс метрики высокий")

    if method and str(method).lower().startswith("bootstrap") and metric_std_value is not None and metric_std_value > 0.15:
        label = "unstable"
        level = "warning"
        reasons.append("bootstrap показывает нестабильность")

    return {"label": label, "level": level, "reasons": reasons}


def validation_quality_text(quality):
    label = quality.get("label", "undefined") if isinstance(quality, dict) else "undefined"
    return VALIDATION_LABELS_RU.get(label, "не определено")


VALIDATION_NOT_RUN = "VALIDATION_NOT_RUN"
VALIDATION_FAILED = "VALIDATION_FAILED"
VALIDATION_PARTIAL = "VALIDATION_PARTIAL"
VALIDATION_COMPLETED = "VALIDATION_COMPLETED"
VALIDATION_ACCEPTABLE = "VALIDATION_ACCEPTABLE"


def qspr_validation_status(result):
    if not isinstance(result, dict) or not result:
        return VALIDATION_NOT_RUN
    if str(result.get("cv_status", "")).lower() == "failed":
        return VALIDATION_FAILED
    if str(result.get("status", "")).lower() in {"failed", "error"}:
        return VALIDATION_FAILED

    summary = result.get("summary", {})
    metrics_candidates = [
        result.get("metrics_test"),
        result.get("metrics"),
        result.get("cv_metrics"),
        summary if isinstance(summary, dict) else {},
        result,
    ]
    finite_scores = []
    for metrics in metrics_candidates:
        if not isinstance(metrics, dict):
            continue
        for key in (
            "R2",
            "Q2",
            "test_R2_mean",
            "test_r2_mean",
            "RMSE",
            "test_RMSE_mean",
            "test_rmse_mean",
            "MAE",
            "test_MAE_mean",
            "test_mae_mean",
        ):
            value = _safe_float(metrics.get(key))
            if value is not None:
                finite_scores.append((key, value))

    n_ok = result.get("n_ok", summary.get("n_ok") if isinstance(summary, dict) else None)
    n_failed = result.get("n_failed", summary.get("n_failed") if isinstance(summary, dict) else None)
    n_repeats = result.get("n_repeats", summary.get("n_repeats") if isinstance(summary, dict) else None)
    n_test = None
    for key in ("y_test", "test_indices", "test_smiles"):
        value = result.get(key)
        if value is not None:
            try:
                n_test = len(value)
                break
            except TypeError:
                pass
    if n_test is None and isinstance(summary, dict):
        n_test = summary.get("test_n") or summary.get("n_test")

    if n_ok is not None:
        try:
            if int(n_ok) <= 0:
                return VALIDATION_FAILED
        except (TypeError, ValueError):
            pass
    if not finite_scores:
        return VALIDATION_FAILED

    try:
        if n_test is not None and int(n_test) < 5:
            return VALIDATION_PARTIAL
    except (TypeError, ValueError):
        pass
    try:
        if n_failed is not None and int(n_failed) > 0:
            return VALIDATION_PARTIAL
    except (TypeError, ValueError):
        pass
    try:
        if n_repeats is not None and n_ok is not None and int(n_ok) < int(n_repeats):
            return VALIDATION_PARTIAL
    except (TypeError, ValueError):
        pass

    score_values = {
        key: value
        for key, value in finite_scores
        if "R2" in key.upper() or "Q2" in key.upper()
    }
    if score_values and max(score_values.values()) >= 0.50:
        return VALIDATION_ACCEPTABLE
    return VALIDATION_COMPLETED


def qspr_current_validation_hash(model_name, validation_settings):
    return analysis_result_hash(
        st.session_state,
        model_name,
        params=get_model_params_from_session(),
        validation_settings=validation_settings,
        X=st.session_state.get("X_all"),
        y=st.session_state.get("y_all"),
        desc_names=st.session_state.get("desc_names"),
        valid_indices=st.session_state.get("valid_indices"),
    )


def qspr_validation_result_is_current(model_name, result, expected_kind=None):
    if not isinstance(result, dict) or not result.get("config_hash"):
        return False
    validation_settings = result.get("validation_settings")
    if not isinstance(validation_settings, dict):
        return False
    if expected_kind is not None and validation_settings.get("kind") != expected_kind:
        return False
    return cached_result_is_current(
        result,
        qspr_current_validation_hash(model_name, validation_settings),
    )


def qspr_model_validation_status(model_name):
    statuses = []
    for store_name, expected_kind in (
        ("holdout_results_dict", "holdout"),
        ("kfold_results_dict", "kfold"),
        ("loo_results_dict", "loo"),
    ):
        result = st.session_state.get(store_name, {}).get(model_name)
        if qspr_validation_result_is_current(model_name, result, expected_kind):
            statuses.append(qspr_validation_status(result))
    ext_results = st.session_state.get("ext_validation_results_dict", {})
    ext_result = ext_results.get(model_name)
    if ext_result is None:
        ext_global = st.session_state.get("ext_validation_result")
        if isinstance(ext_global, dict) and ext_global.get("model_name") == model_name:
            ext_result = ext_global
    if qspr_validation_result_is_current(model_name, ext_result, "distance_holdout"):
        statuses.append(qspr_validation_status(ext_result))
    if VALIDATION_ACCEPTABLE in statuses:
        return VALIDATION_ACCEPTABLE
    if VALIDATION_COMPLETED in statuses:
        return VALIDATION_COMPLETED
    if VALIDATION_PARTIAL in statuses:
        return VALIDATION_PARTIAL
    if VALIDATION_FAILED in statuses:
        return VALIDATION_FAILED
    return VALIDATION_NOT_RUN


def log_validation_result(method, model_name, result, y_values=None, details=None):
    details = dict(details or {})
    y_array = np.asarray(y_values, dtype=float) if y_values is not None else np.asarray([], dtype=float)
    y_std = float(np.nanstd(y_array, ddof=1)) if len(y_array) > 1 else None

    if method == "holdout":
        metrics = result.get("metrics_test", {})
        quality = interpret_validation_quality(
            r2=metrics.get("R2"),
            rmse=metrics.get("RMSE"),
            mae=metrics.get("MAE"),
            y_std=y_std,
            method="Hold-out",
        )
        message = (
            f"Hold-out {model_name}: train={len(result.get('y_train', []))}, "
            f"test={len(result.get('y_test', []))}, R²test={_fmt_metric(metrics.get('R2'))}, "
            f"RMSEtest={_fmt_metric(metrics.get('RMSE'))}, MAEtest={_fmt_metric(metrics.get('MAE'))}; "
            f"качество {validation_quality_text(quality)}."
        )
        event = "holdout_completed"
    elif method == "kfold":
        metrics = result.get("metrics", {})
        errors = np.asarray(result.get("y", []), dtype=float) - np.asarray(result.get("y_pred_cv", []), dtype=float)
        error_std = float(np.nanstd(errors, ddof=1)) if len(errors) > 1 else None
        quality = interpret_validation_quality(
            q2=metrics.get("R2"),
            rmse=metrics.get("RMSE"),
            mae=metrics.get("MAE"),
            y_std=y_std,
            metric_std=details.get("metric_std"),
            method="K-Fold",
        )
        message = (
            f"{result.get('k', details.get('folds', 'K'))}-fold CV {model_name}: "
            f"Q²={_fmt_metric(metrics.get('R2'))}, RMSE={_fmt_metric(metrics.get('RMSE'))}, "
            f"MAE={_fmt_metric(metrics.get('MAE'))}, n={len(result.get('y', []))}; "
            f"качество {validation_quality_text(quality)}."
        )
        details["residual_std"] = error_std
        event = "kfold_completed"
    elif method == "loo":
        metrics = result.get("metrics", {})
        quality = interpret_validation_quality(
            q2=metrics.get("R2"),
            rmse=metrics.get("RMSE"),
            mae=metrics.get("MAE"),
            y_std=y_std,
            method="LOO",
        )
        message = (
            f"LOO {model_name}: Q²LOO={_fmt_metric(metrics.get('R2'))}, "
            f"RMSE={_fmt_metric(metrics.get('RMSE'))}, MAE={_fmt_metric(metrics.get('MAE'))}, "
            f"n={len(result.get('y', []))}; качество {validation_quality_text(quality)}."
        )
        event = "loo_completed"
    else:
        quality = {"level": "info", "label": "undefined", "reasons": []}
        message = f"{method} {model_name}: результат валидации сохранён; метрики недоступны для этого метода."
        event = "validation_completed"

    details.update({"model": model_name, "method": method, "quality": validation_quality_text(quality)})
    if quality.get("reasons"):
        details["quality_reasons"] = "; ".join(quality["reasons"])
    add_event_log("VALIDATION", message, level=quality.get("level", "info"), details=details, event=event)


def log_repeated_holdout_result(model_name, result):
    quality = interpret_validation_quality(
        r2=result.get("test_r2_mean"),
        rmse=result.get("test_rmse_mean"),
        metric_std=result.get("test_r2_std"),
        method="Repeated Hold-out",
    )
    message = (
        f"Repeated Hold-out {model_name}: {result.get('n_repeats')} повторов, "
        f"test={float(result.get('test_size', 0)):.0%}, "
        f"R²={_fmt_mean_std(result.get('test_r2_mean'), result.get('test_r2_std'))}, "
        f"RMSE={_fmt_mean_std(result.get('test_rmse_mean'), result.get('test_rmse_std'))}; "
        f"качество {validation_quality_text(quality)}."
    )
    add_event_log(
        "VALIDATION",
        message,
        level=quality["level"],
        event="repeated_holdout_completed",
        details={
            "model": model_name,
            "successful_repeats": result.get("n_ok"),
            "failed_repeats": result.get("n_failed"),
            "conclusion": result.get("conclusion"),
        },
    )


def log_bootstrap_result(model_name, result):
    summary = result.get("summary", {})
    config = analysis_config_from_session(st.session_state)
    p95_ratio_threshold = float(config.bootstrap_rmse_p95_ratio_threshold)
    quality = interpret_validation_quality(
        r2=summary.get("r2_oob_mean"),
        rmse=summary.get("rmse_oob_mean"),
        metric_std=summary.get("r2_oob_std"),
        method="Bootstrap",
    )
    iterations = result.get("iterations_table", pd.DataFrame())
    rmse_values = pd.to_numeric(iterations.get("RMSE OOB", pd.Series(dtype=float)), errors="coerce").dropna()
    p95_rmse = float(rmse_values.quantile(0.95)) if not rmse_values.empty else None
    median_rmse = float(rmse_values.median()) if not rmse_values.empty else None
    target_sd = _safe_float(summary.get("target_sd"))
    rmse_p95_increase = (
        p95_rmse - median_rmse
        if p95_rmse is not None and median_rmse is not None
        else None
    )
    rmse_p95_increase_target_sd_fraction = (
        rmse_p95_increase / target_sd
        if rmse_p95_increase is not None and target_sd not in (None, 0)
        else None
    )
    absolute_increase_threshold = 0.05 * target_sd if target_sd not in (None, 0) else None
    ratio_instability = (
        p95_rmse is not None
        and median_rmse not in (None, 0)
        and p95_rmse > p95_ratio_threshold * median_rmse
    )
    normalized_instability = (
        ratio_instability
        and (
            absolute_increase_threshold is None
            or (
                rmse_p95_increase is not None
                and rmse_p95_increase >= absolute_increase_threshold
            )
        )
    )
    result["quality_thresholds"] = {
        "bootstrap_rmse_p95_ratio_threshold": p95_ratio_threshold,
        "bootstrap_rmse_p95_absolute_increase_min_target_sd_fraction": 0.05,
        "indicator_type": "heuristic",
    }
    if normalized_instability:
        quality = {"label": "unstable", "level": "warning", "reasons": ["P95 RMSE сильно выше медианы"]}

    message = (
        f"Bootstrap {model_name}: {summary.get('n_iterations_requested')} итераций, "
        f"успешных {summary.get('n_iterations_successful')}, "
        f"OOB R²={_fmt_mean_std(summary.get('r2_oob_mean'), summary.get('r2_oob_std'))}, "
        f"RMSE={_fmt_mean_std(summary.get('rmse_oob_mean'), summary.get('rmse_oob_std'))}, "
        f"P95 RMSE={_fmt_metric(p95_rmse)}; результат {validation_quality_text(quality)}."
    )
    add_event_log(
        "BOOTSTRAP",
        message,
        level=quality["level"],
        event="bootstrap_completed",
        details={
            "model": model_name,
            "failed_iterations": summary.get("n_iterations_skipped_or_failed"),
            "mae_oob": _fmt_mean_std(summary.get("mae_oob_mean"), summary.get("mae_oob_std")),
            "quality_reasons": "; ".join(quality.get("reasons", [])),
            "indicator_type": "heuristic",
            "rmse_p95_ratio_threshold": p95_ratio_threshold,
            "rmse_p95": _fmt_metric(p95_rmse),
            "rmse_median": _fmt_metric(median_rmse),
            "rmse_p95_increase": _fmt_metric(rmse_p95_increase),
            "target_sd": _fmt_metric(target_sd),
            "rmse_p95_increase_target_sd_fraction": _fmt_metric(
                rmse_p95_increase_target_sd_fraction
            ),
        },
    )
    sync_analysis_bundle_from_session(st.session_state)


def log_y_randomization_result(model_name, result):
    summary = result.get("summary", {})
    config = analysis_config_from_session(st.session_state)
    q2_gap_threshold = float(config.y_randomization_q2_gap_threshold)
    original_q2 = _safe_float(summary.get("original_q2"))
    mean_perm = _safe_float(summary.get("mean_q2_permuted"))
    std_perm = _safe_float(summary.get("std_q2_permuted"))
    p_value = _safe_float(summary.get("p_value"))
    gap = original_q2 - mean_perm if original_q2 is not None and mean_perm is not None else None
    gap_indicator = gap is None or gap < q2_gap_threshold or (std_perm is not None and gap < std_perm)
    p_value_supports_model = (
        p_value is not None
        and p_value <= 0.05
        and original_q2 is not None
        and mean_perm is not None
        and original_q2 > mean_perm
    )
    risky = not p_value_supports_model
    level = "warning" if risky else "info"
    result["quality_thresholds"] = {
        "y_randomization_q2_gap_threshold": q2_gap_threshold,
        "primary_decision": "empirical_p_value",
        "indicator_type": "heuristic",
    }
    status = "возможна случайная корреляция" if risky else "риск случайной корреляции низкий"
    message = (
        f"Y-randomization {model_name}: {summary.get('n_permutations')} перестановок, "
        f"Q² исходной модели={_fmt_metric(original_q2)}, "
        f"Q² случайных моделей={_fmt_mean_std(mean_perm, std_perm)}; {status}."
    )
    add_event_log(
        "Y_RANDOMIZATION",
        message,
        level=level,
        event="y_randomization_completed",
        details={
            "model": model_name,
            "validation_method": summary.get("validation_method"),
            "q2_gap": _fmt_metric(gap),
            "p_value": _fmt_metric(p_value, digits=3),
            "q2_permuted_ci95_low": _fmt_metric(summary.get("q2_permuted_ci95_low")),
            "q2_permuted_ci95_high": _fmt_metric(summary.get("q2_permuted_ci95_high")),
            "successful_permutations": summary.get("n_permutations_successful"),
            "failed_permutations": summary.get("n_permutations_failed"),
            "conclusion": summary.get("conclusion"),
            "primary_decision": "empirical_p_value",
            "gap_indicator_flag": bool(gap_indicator),
            "gap_indicator_type": "heuristic",
            "q2_gap_threshold": q2_gap_threshold,
        },
    )
    sync_analysis_bundle_from_session(st.session_state)


def build_log_txt():
    events = st.session_state.get("log_events", [])
    exported_at = datetime.now().isoformat(timespec="seconds")
    started_at = st.session_state.get("analysis_started_at") or ""
    finished_at = st.session_state.get("analysis_finished_at") or ""
    lines = [
        "Augur QSPR — журнал исследования",
        f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "Режим: QSPR-моделирование свойств молекул",
        "",
    ]
    if len(lines) >= 2:
        lines.pop(1)
    lines.extend([
        f"analysis_started_at: {started_at or 'not recorded'}",
        f"analysis_finished_at: {finished_at or 'not recorded'}",
        f"log_exported_at: {exported_at}",
        "",
    ])

    if events:
        lines.extend(_log_format_event(event, include_details=True) for event in events)
    else:
        lines.append("Журнал пуст.")

    return "\n".join(lines) + "\n"


def show_logs():
    if "logs" in st.session_state and st.session_state.logs:
        st.subheader(t('logs.title'))

        events = st.session_state.get("log_events", [])
        if events:
            visible_events = [
                event for event in events
                if _log_normalize_level(event.get("level")) != "DEBUG"
            ][-20:]
            for event in visible_events:
                line = _log_format_event(event, include_details=False)
                level = _log_normalize_level(event.get("level"))
                if level == "ERROR":
                    st.error(line)
                elif level == "WARNING":
                    st.warning(line)
                else:
                    st.caption(line)
        else:
            for log in st.session_state.logs[-20:]:
                st.caption(log)

        st.download_button(
            t("logs.download_log_txt"),
            build_log_txt().encode("utf-8"),
            "log.txt",
            "text/plain",
            key="download_research_log_txt",
        )
    else:
        st.info(t('logs.empty'))

def load_markdown_help(help_path):
    if not os.path.exists(help_path):
        return t('help.file_not_found', path=help_path)

    try:
        with open(help_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return t('help.read_error', path=help_path, error=e)


def show_markdown_help(title, help_path, expanded=False):
    with st.expander(title, expanded=expanded):
        st.markdown(load_markdown_help(help_path))


def get_user_role():
    return "local"


def is_admin():
    return True


def is_user():
    return False


def log_access_control(feature):
    return None


def show_admin_only_notice(feature):
    return None


def render_admin_login_controls():
    st.session_state.admin_authenticated = True
    return


def show_compact_matplotlib_plot(fig, width=850, dpi=140):
    """
    Показывает matplotlib-график контролируемого размера.
    """
    current_w, current_h = fig.get_size_inches()
    aspect = current_h / current_w if current_w > 0 else 0.7

    new_w_inch = width / dpi
    new_h_inch = new_w_inch * aspect

    fig.set_size_inches(new_w_inch, new_h_inch)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)

    st.image(buf, width=width)
    plt.close(fig)


def spectral_selection_reason_to_text(reason):
    """
    Человекочитаемое объяснение причины выбора спектра.
    """
    reason = str(reason).strip()

    if reason == "selected_gas_by_priority":
        return t('spectra.reason_gas_priority')
    if reason == "selected_only_gas":
        return t('spectra.reason_only_gas')
    if reason.startswith("gas_not_available_selected_"):
        phase = reason.replace("gas_not_available_selected_", "")
        return t('spectra.reason_gas_not_available', phase=phase)
    if reason.startswith("selected_from_manual_phases_"):
        phase = reason.replace("selected_from_manual_phases_", "")
        return t('spectra.reason_manual_phases', phase=phase)
    if reason.startswith("selected_any_active_"):
        phase = reason.replace("selected_any_active_", "")
        return t('spectra.reason_any_active', phase=phase)
    if reason.lower() in ["", "nan", "none", "unknown"]:
        return t('spectra.reason_unknown')

    return reason


def spectral_selection_reason_to_ru(reason):
    return spectral_selection_reason_to_text(reason)


def qspr_connect_spectral_descriptors_to_session(
    current_df,
    target_col,
    smiles_col_current,
    spectral_df,
    use_molecular_for_qspr=False
):
    """
    Подключает рассчитанные спектральные дескрипторы к QSPR-модулю.
    """
    if spectral_df is None or not isinstance(spectral_df, pd.DataFrame) or spectral_df.empty:
        raise ValueError(t('spectra.no_spectral_data'))

    spectral_work = spectral_df.copy()

    sparring_cols = [
        c for c in spectral_work.columns
        if str(c).startswith("spectral_sparring_")
        or str(c).startswith("SPEC_spectral_sparring_")
    ]

    if sparring_cols:
        id_cols = [
            c for c in [
                "row_index",
                "compound_id",
                "name",
                "input_smiles",
                "canonical_smiles",
                "inchikey",
                "spectrum_type",
                "spectrum_id",
            ]
            if c in spectral_work.columns
        ]

        st.session_state.spectral_sparring_control_df = spectral_work[
            id_cols + sparring_cols
        ].copy()

        spectral_work = spectral_work.drop(columns=sparring_cols, errors="ignore")
    else:
        st.session_state.spectral_sparring_control_df = pd.DataFrame()

    bundle = qspr_core.qspr_build_descriptor_matrix_from_sources(
        current_df=current_df,
        target_col=target_col,
        use_molecular=use_molecular_for_qspr,
        molecular_desc_df=st.session_state.get("df_desc"),
        molecular_valid_indices=st.session_state.get("valid_indices"),
        use_spectral=True,
        spectral_desc_df=spectral_work,
        smiles_col=smiles_col_current,
        restrict_to_spectral_subset=True,
    )

    store_descriptor_bundle(
        bundle,
        bundle["report"]["descriptor_source"]
    )

    st.session_state.descriptor_source_mode = t('spectra.source_mode_calc')
    st.session_state.descriptor_calculation_mode = "spectral_or_combined"

    st.session_state.desc_calculated = True
    st.session_state.X_all = bundle["X_all"]
    st.session_state.y_all = bundle["y_all"]
    st.session_state.valid_indices = bundle["valid_indices"]
    st.session_state.row_positions = bundle.get("row_positions", bundle["valid_indices"])
    st.session_state.source_indices = bundle.get("source_indices", [])
    st.session_state.record_ids_current = bundle.get("record_ids", [])
    st.session_state.desc_names = bundle["desc_names"]
    st.session_state.df_desc = bundle["df_desc"]
    st.session_state.descriptor_quality_df = bundle.get("descriptor_quality", pd.DataFrame())
    source_code = descriptor_source_code(bundle["report"]["descriptor_source"])
    st.session_state.custom_descriptor_source = source_code
    st.session_state.descriptor_source_code = source_code
    st.session_state.descriptor_source_label = str(
        bundle["report"].get("descriptor_source_label", source_code)
    )
    st.session_state.descriptor_source_type = descriptor_source_type(source_code)
    st.session_state.custom_descriptors_used = (
        st.session_state.descriptor_source_type != DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR
    )

    st.session_state.spectral_qspr_match_info = bundle.get(
        "match_info",
        pd.DataFrame()
    )

    excluded_text = ""

    if sparring_cols:
        excluded_text = t('spectra.sparring_excluded_text', cols=', '.join(sparring_cols))

    st.session_state.qspr_descriptor_matrix_ready_message = (
        t('spectra.matrix_ready_message',
            rows=bundle['X_all'].shape[0],
            cols=bundle['X_all'].shape[1],
            source=bundle['report']['descriptor_source']
        ) + excluded_text
    )

    structural_filter_core.qspr_show_descriptor_meaning_table(
        desc_names=bundle["desc_names"],
        title=t('spectra.descriptor_meanings_title'),
        status_label=t('spectra.status_calculated_included'),
        expanded=False,
        key_prefix="spectral_descriptor_meanings"
    )

    add_log(
        t('spectra.log_matrix_connected',
            source=bundle['report']['descriptor_source'],
            rows=bundle['X_all'].shape[0],
            cols=bundle['X_all'].shape[1],
            sparring_count=len(sparring_cols)
        )
    )

    return bundle


def _qspr_descriptor_table_row_positions(work, source_name):
    if work is None or not isinstance(work, pd.DataFrame) or work.empty:
        return pd.Series(dtype="Int64")
    positions = None
    for column in ("_original_index", "row_index", "row_position"):
        if column not in work:
            continue
        values = pd.to_numeric(work[column], errors="coerce")
        if not np.isfinite(values).all() or not values.ge(0).all() or not values.mod(1).eq(0).all() or not values.is_unique:
            raise ValueError(f"{source_name} descriptor table contains invalid {column} values.")
        values = values.astype(int)
        if positions is not None and not positions.equals(values):
            raise ValueError(f"{source_name} descriptor table contains inconsistent row positions.")
        positions = values
    return positions if positions is not None else pd.Series(np.arange(len(work), dtype=int), index=work.index)


def qspr_descriptor_row_set(df, source_name):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return set()

    try:
        positions = _qspr_descriptor_table_row_positions(df.copy(), source_name)
    except Exception:
        return set()

    return {
        int(pos)
        for pos in positions
        if pd.notna(pos)
    }


def qspr_spectral_ready_defaults_for_type(spectrum_type_name):
    spectrum_type_name = spectra_core_module.spectra_normalize_spectrum_type(spectrum_type_name)

    if spectrum_type_name == "Mass":
        return {
            "wn_min": 1,
            "wn_max": 300,
            "wn_step": 1,
            "normalization": "sum",
            "invert_signal": False,
            "binary_window": 2,
            "binary_threshold": 0.10,
            "numeric_window": 10,
            "svd_components": 20,
            "axis_label": t("spectra_desc.axis_label_mass"),
            "window_unit": t("spectra_desc.window_unit_mass"),
        }

    return {
        "wn_min": 550,
        "wn_max": 3798,
        "wn_step": 4,
        "normalization": "sum",
        "invert_signal": False,
        "binary_window": 20,
        "binary_threshold": 0.10,
        "numeric_window": 100,
        "svd_components": 20,
        "axis_label": t("spectra_desc.axis_label_ir"),
        "window_unit": t("spectra_desc.window_unit_ir"),
    }


def qspr_prepare_spectral_df_for_merge(df, spectrum_type_name):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()

    key_cols = [
        c for c in [
            "row_index",
            "compound_id",
            "name",
            "input_smiles",
            "canonical_smiles",
            "inchikey",
        ]
        if c in df.columns
    ]
    descriptor_prefixes = (
        f"{spectrum_type_name}_GRID_",
        f"{spectrum_type_name}_BIN_",
        f"{spectrum_type_name}_BAND_",
        f"{spectrum_type_name}_SVD_",
    )
    rename_cols = {
        col: f"{spectrum_type_name}_{col}"
        for col in df.columns
        if col not in key_cols
        and not any(str(col).startswith(prefix) for prefix in descriptor_prefixes)
    }

    return df.rename(columns=rename_cols)


def qspr_add_spectral_sparring_columns(descriptors_df):
    if descriptors_df is None or not isinstance(descriptors_df, pd.DataFrame) or descriptors_df.empty:
        return descriptors_df
    if "inchikey" not in descriptors_df.columns:
        return descriptors_df

    molwt_rows = []

    for _, row_desc in descriptors_df.iterrows():
        smi = str(row_desc.get("canonical_smiles", "")).strip()
        molwt = np.nan
        exact_molwt = np.nan

        try:
            mol = Chem.MolFromSmiles(smi)

            if mol is not None:
                from rdkit.Chem import Descriptors

                molwt = float(Descriptors.MolWt(mol))
                exact_molwt = float(Descriptors.ExactMolWt(mol))
        except Exception:
            pass

        molwt_rows.append({
            "inchikey": row_desc.get("inchikey", ""),
            "spectral_sparring_MolWt": molwt,
            "spectral_sparring_ExactMolWt": exact_molwt,
        })

    molwt_df = pd.DataFrame(molwt_rows)

    return descriptors_df.merge(
        molwt_df,
        on="inchikey",
        how="left",
    )


def qspr_comparison_spectral_positions(frame, source):
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return set()
    try:
        positions = frame["row_position"] if "row_position" in frame else _qspr_descriptor_table_row_positions(frame, source)
        return descriptor_coverage_options.spectral_available_positions(frame, positions)
    except (TypeError, ValueError, KeyError) as exc:
        st.warning(t("descriptor_coverage.compare_error", source=source, error=str(exc)))
        return None


def qspr_auto_calculate_spectral_descriptors_for_dataset(
    current_df,
    smiles_col_current,
    progress_callback=None,
):
    descriptor_spectrum_selection = str(
        st.session_state.get("spectral_descriptor_type", "IR")
    ).strip() or "IR"
    descriptor_spectrum_types = (
        ["IR", "Mass"]
        if descriptor_spectrum_selection == "IR + Mass"
        else [descriptor_spectrum_selection]
    )
    descriptor_spectrum_label = (
        "IR + Mass"
        if len(descriptor_spectrum_types) > 1
        else spectra_core_module.spectra_normalize_spectrum_type(descriptor_spectrum_types[0])
    )

    phase_mode_label = str(st.session_state.get("spectral_phase_mode_label", "")).strip()
    phase_mode_map = {
        t("spectra_desc.phase_prefer_gas"): "prefer_gas",
        t("spectra_desc.phase_only_gas"): "only_gas",
        t("spectra_desc.phase_any_active"): "any",
        t("spectra_desc.phase_manual"): "manual",
    }
    spectral_phase_mode = phase_mode_map.get(phase_mode_label, "only_gas")
    allowed_phases_for_desc = ["gas"] if spectral_phase_mode == "only_gas" else None
    if spectral_phase_mode == "any":
        spectral_phase_mode = "manual"
        allowed_phases_for_desc = None
    elif spectral_phase_mode == "manual":
        phase_checkbox_options = [
            "gas",
            "liquid",
            "solid",
            "solution",
            "film",
            "kbr",
            "nujol",
            "unknown",
        ]
        allowed_phases_for_desc = [
            phase_value
            for phase_value in phase_checkbox_options
            if bool(st.session_state.get(f"spectral_allowed_phase_checkbox_{phase_value}_manual", False))
        ]
        if not allowed_phases_for_desc:
            allowed_phases_for_desc = ["gas"]

    selected_sources_for_desc = st.session_state.get("spectral_selected_sources_for_desc", None)
    selected_intensity_types_for_desc = st.session_state.get("spectral_selected_intensity_types_for_desc", None)
    if selected_sources_for_desc == ["unknown"]:
        selected_sources_for_desc = None
    if selected_intensity_types_for_desc == ["unknown"]:
        selected_intensity_types_for_desc = None
    experimental_only_for_desc = bool(st.session_state.get("spectral_experimental_only_for_desc", True))
    prefer_quantitative_for_desc = bool(st.session_state.get("spectral_prefer_quantitative_for_desc", False))

    selected_descriptor_configs = []

    for spectrum_type_name in descriptor_spectrum_types:
        prefix_label = spectra_core_module.spectra_normalize_spectrum_type(spectrum_type_name)
        defaults = qspr_spectral_ready_defaults_for_type(prefix_label)
        key_prefix = prefix_label.lower()

        cfg = {
            "spectrum_type": prefix_label,
            "wn_min": int(st.session_state.get(f"{key_prefix}_desc_axis_min", defaults["wn_min"])),
            "wn_max": int(st.session_state.get(f"{key_prefix}_desc_axis_max", defaults["wn_max"])),
            "wn_step": int(st.session_state.get(f"{key_prefix}_desc_axis_step", defaults["wn_step"])),
            "normalization": str(st.session_state.get(f"{key_prefix}_desc_normalization", defaults["normalization"])),
            "invert_signal": bool(st.session_state.get(f"{key_prefix}_desc_invert_signal", defaults["invert_signal"])),
            "use_grid": bool(st.session_state.get(f"{key_prefix}_ready_desc_use_grid", True)),
            "use_binary": bool(st.session_state.get(f"{key_prefix}_ready_desc_use_binary", True)),
            "use_bands": bool(st.session_state.get(f"{key_prefix}_ready_desc_use_bands", True)),
            "use_svd": bool(st.session_state.get(f"{key_prefix}_ready_desc_use_svd", True)),
            "binary_window": int(st.session_state.get(f"{key_prefix}_desc_binary_window", defaults["binary_window"])),
            "binary_threshold": float(st.session_state.get(f"{key_prefix}_desc_binary_threshold", defaults["binary_threshold"])),
            "numeric_window": int(st.session_state.get(f"{key_prefix}_desc_numeric_window", defaults["numeric_window"])),
            "svd_components": int(st.session_state.get(f"{key_prefix}_desc_svd_components", defaults["svd_components"])),
            "axis_label": defaults["axis_label"],
        }
        selected_descriptor_configs.append(cfg)

    def run_one_spectral_descriptor_builder(cfg):
        def update_typed_progress(current, total, stage, payload):
            if progress_callback is None:
                return
            payload = dict(payload or {})
            payload["spectrum_type"] = cfg["spectrum_type"]
            progress_callback(current, total, stage, payload)

        return spectra_core_module.spectral_build_descriptors_for_dataset(
            input_df=current_df,
            smiles_col=smiles_col_current,
            spectrum_type=cfg["spectrum_type"],
            wn_min=cfg["wn_min"],
            wn_max=cfg["wn_max"],
            step=cfg["wn_step"],
            normalization=cfg["normalization"],
            invert_signal=cfg["invert_signal"],
            use_grid=cfg["use_grid"],
            use_binary_fp=cfg["use_binary"],
            use_binned_numeric=cfg["use_bands"],
            binary_window=cfg["binary_window"],
            binary_threshold=cfg["binary_threshold"],
            numeric_window=cfg["numeric_window"],
            use_svd=cfg["use_svd"],
            svd_components=cfg["svd_components"],
            spectrum_phase_mode=spectral_phase_mode,
            allowed_phases=allowed_phases_for_desc,
            allowed_sources=selected_sources_for_desc,
            allowed_intensity_types=selected_intensity_types_for_desc,
            prefer_quantitative=prefer_quantitative_for_desc,
            experimental_only=experimental_only_for_desc,
            progress_callback=update_typed_progress,
        )

    st.session_state.descriptor_comparison_spectral_parts = {}
    if len(selected_descriptor_configs) == 1:
        descriptors_df, spectral_report = run_one_spectral_descriptor_builder(
            selected_descriptor_configs[0]
        )
        st.session_state.descriptor_comparison_spectral_parts[selected_descriptor_configs[0]["spectrum_type"]] = qspr_comparison_spectral_positions(descriptors_df, selected_descriptor_configs[0]["spectrum_type"])
    else:
        partial_results = []
        partial_reports = {}

        for cfg in selected_descriptor_configs:
            part_df, part_report = run_one_spectral_descriptor_builder(cfg)
            st.session_state.descriptor_comparison_spectral_parts[cfg["spectrum_type"]] = qspr_comparison_spectral_positions(part_df, cfg["spectrum_type"])
            partial_reports[cfg["spectrum_type"]] = part_report
            partial_results.append(
                (
                    cfg["spectrum_type"],
                    qspr_prepare_spectral_df_for_merge(part_df, cfg["spectrum_type"]),
                )
            )

        key_cols = [
            "row_index",
            "compound_id",
            "name",
            "input_smiles",
            "canonical_smiles",
            "inchikey",
        ]
        descriptors_df = None

        for _, part_df in partial_results:
            if part_df is None or part_df.empty:
                descriptors_df = pd.DataFrame()
                break

            merge_keys = [
                c for c in key_cols
                if c in part_df.columns
                and (
                    descriptors_df is None
                    or c in descriptors_df.columns
                )
            ]

            if descriptors_df is None:
                descriptors_df = part_df.copy()
            else:
                descriptors_df = descriptors_df.merge(
                    part_df,
                    on=merge_keys,
                    how="inner",
                )

        if descriptors_df is None:
            descriptors_df = pd.DataFrame()

        first_report = next(iter(partial_reports.values()), {})
        spectral_report = {
            "total_compounds": int(first_report.get("total_compounds", len(current_df))),
            "with_spectrum": int(len(descriptors_df)),
            "without_spectrum": max(
                int(first_report.get("total_compounds", len(current_df))) - int(len(descriptors_df)),
                0,
            ),
            "parse_errors": sum(int(r.get("parse_errors", 0)) for r in partial_reports.values()),
            "used_spectra": [],
            "used_phases": {},
            "spectrum_selection_reasons": {},
            "descriptor_cache_hits": sum(int(r.get("descriptor_cache_hits", 0)) for r in partial_reports.values()),
            "descriptor_cache_misses": sum(int(r.get("descriptor_cache_misses", 0)) for r in partial_reports.values()),
            "ready_descriptor_mode": False,
            "combined_spectrum_types": list(partial_reports.keys()),
            "combined_intersection_only": True,
            "partial_reports": partial_reports,
            "spectra_bank_status": first_report.get("spectra_bank_status", {}),
        }

        for spectrum_type_name, part_report in partial_reports.items():
            spectral_report["used_spectra"].extend(part_report.get("used_spectra", []))

            for phase_key, phase_count in part_report.get("used_phases", {}).items():
                spectral_report["used_phases"][f"{spectrum_type_name}: {phase_key}"] = int(phase_count)

            for reason_key, reason_count in part_report.get("spectrum_selection_reasons", {}).items():
                spectral_report["spectrum_selection_reasons"][f"{spectrum_type_name}: {reason_key}"] = int(reason_count)

    add_sparring_columns = bool(
        st.session_state.get(
            f"{spectra_core_module.spectra_normalize_spectrum_type(descriptor_spectrum_types[0]).lower()}_desc_add_sparring_columns",
            True,
        )
    )
    if add_sparring_columns and descriptors_df is not None and not descriptors_df.empty:
        descriptors_df = qspr_add_spectral_sparring_columns(descriptors_df)
        spectral_report["sparring_columns_added"] = True
        spectral_report["sparring_columns"] = [
            "spectral_sparring_MolWt",
            "spectral_sparring_ExactMolWt",
        ]
    else:
        spectral_report["sparring_columns_added"] = False

    primary_config = selected_descriptor_configs[0]
    spectral_report["descriptor_method_mode"] = str(
        st.session_state.get("spectral_descriptor_method_mode", t("spectra_desc.mode_vazhev"))
    )
    spectral_report["descriptor_spectrum_type"] = descriptor_spectrum_label
    spectral_report["descriptor_type_configs"] = {
        cfg["spectrum_type"]: cfg for cfg in selected_descriptor_configs
    }
    spectral_report["axis_min"] = float(primary_config["wn_min"])
    spectral_report["axis_max"] = float(primary_config["wn_max"])
    spectral_report["axis_step"] = float(primary_config["wn_step"])
    spectral_report["axis_label"] = primary_config["axis_label"]
    spectral_report["normalization"] = primary_config["normalization"]
    spectral_report["invert_signal"] = bool(primary_config["invert_signal"])
    spectral_report["descriptor_input_mode"] = "spectra_bank_processed"

    st.session_state.spectral_descriptors_df = descriptors_df
    st.session_state.spectral_descriptors_report = spectral_report
    st.session_state.keep_spectra_expander_open = True

    if descriptors_df is not None and isinstance(descriptors_df, pd.DataFrame) and not descriptors_df.empty:
        st.session_state.spectral_descriptors_saved_path = spectra_core_module.spectral_save_descriptors(
            descriptors_df,
            spectrum_type=descriptor_spectrum_label,
        )

    return descriptors_df, spectral_report


def qspr_build_descriptor_coverage_table(
    current_df,
    target_col,
    smiles_col,
    selected_sources,
    source_row_sets,
    final_valid_indices,
):
    selected_sources = dict(selected_sources or {})
    source_row_sets = {
        str(name): {int(pos) for pos in rows}
        for name, rows in dict(source_row_sets or {}).items()
    }
    final_rows = {int(pos) for pos in list(final_valid_indices or [])}
    rows = []

    for row_position, (_, source_row) in enumerate(current_df.reset_index(drop=False).iterrows()):
        reasons = []
        out = {
            "row_position": int(row_position),
            "source_index": source_row.get("source_index", source_row.get("index", row_position)),
            "name": source_row.get("name", source_row.get("Name", "")),
            "SMILES": source_row.get(smiles_col, ""),
            "InChIKey": source_row.get("inchikey", source_row.get("InChIKey", "")),
        }

        target_value = pd.to_numeric(
            pd.Series([source_row.get(target_col, np.nan)]),
            errors="coerce",
        ).iloc[0]
        if pd.isna(target_value):
            reasons.append(t("descriptor_coverage.reason_target_missing"))

        for source_name, selected in selected_sources.items():
            col_name = str(source_name)
            if selected:
                has_source = int(row_position) in source_row_sets.get(col_name, set())
                out[col_name] = (
                    t("descriptor_coverage.status_ok")
                    if has_source
                    else t("descriptor_coverage.status_missing")
                )
                if not has_source:
                    reasons.append(t("descriptor_coverage.reason_source_missing", source=col_name))
            else:
                out[col_name] = t("descriptor_coverage.status_not_selected")

        final_col = t("descriptor_coverage.final_column")
        included = int(row_position) in final_rows
        out[final_col] = (
            t("descriptor_coverage.status_included")
            if included
            else t("descriptor_coverage.status_excluded")
        )
        out[t("descriptor_coverage.reason_column")] = (
            "; ".join(reasons)
            if reasons
            else (
                t("descriptor_coverage.reason_passed")
                if included
                else t("descriptor_coverage.reason_filtered")
            )
        )
        rows.append(out)

    return pd.DataFrame(rows)


def qspr_descriptor_coverage_summary(coverage_df):
    if coverage_df is None or not isinstance(coverage_df, pd.DataFrame) or coverage_df.empty:
        return pd.DataFrame()

    final_col = t("descriptor_coverage.final_column")
    reason_col = t("descriptor_coverage.reason_column")
    skipped_cols = {
        "row_position",
        "source_index",
        "name",
        "SMILES",
        "InChIKey",
        final_col,
        reason_col,
    }
    selected_cols = [
        col for col in coverage_df.columns
        if col not in skipped_cols
        and not coverage_df[col].astype(str).eq(t("descriptor_coverage.status_not_selected")).all()
    ]

    total_rows = len(coverage_df)
    summary_rows = [
        {
            t("descriptor_coverage.summary_source"): t("descriptor_coverage.summary_total"),
            t("descriptor_coverage.summary_rows"): int(total_rows),
            t("descriptor_coverage.summary_percent"): 100.0 if total_rows else 0.0,
        }
    ]

    for col in selected_cols:
        ok_count = int(coverage_df[col].astype(str).eq(t("descriptor_coverage.status_ok")).sum())
        summary_rows.append({
            t("descriptor_coverage.summary_source"): str(col),
            t("descriptor_coverage.summary_rows"): ok_count,
            t("descriptor_coverage.summary_percent"): (ok_count / total_rows * 100.0) if total_rows else 0.0,
        })

    included_count = int(
        coverage_df[final_col].astype(str).eq(t("descriptor_coverage.status_included")).sum()
    )
    summary_rows.append({
        t("descriptor_coverage.summary_source"): t("descriptor_coverage.summary_intersection"),
        t("descriptor_coverage.summary_rows"): included_count,
        t("descriptor_coverage.summary_percent"): (included_count / total_rows * 100.0) if total_rows else 0.0,
    })

    return pd.DataFrame(summary_rows)


def qspr_store_descriptor_coverage(current_df, target_col, smiles_col, selected_sources, source_row_sets, bundle):
    coverage_df = qspr_build_descriptor_coverage_table(
        current_df=current_df,
        target_col=target_col,
        smiles_col=smiles_col,
        selected_sources=selected_sources,
        source_row_sets=source_row_sets,
        final_valid_indices=bundle.get("valid_indices", []),
    )
    st.session_state.descriptor_coverage_df = coverage_df
    st.session_state.descriptor_coverage_summary_df = qspr_descriptor_coverage_summary(coverage_df)
    return coverage_df


def qspr_filter_bundle_to_required_descriptor_rows(bundle, selected_sources, source_row_sets):
    required_sets = [
        {int(pos) for pos in source_row_sets.get(source_name, set())}
        for source_name, selected in dict(selected_sources or {}).items()
        if selected
    ]

    if not required_sets:
        return bundle

    required_rows = set.intersection(*required_sets) if required_sets else set()
    valid_indices = [int(pos) for pos in list(bundle.get("valid_indices", []))]
    keep_positions = [
        i for i, row_position in enumerate(valid_indices)
        if row_position in required_rows
    ]

    if not keep_positions:
        raise ValueError(t("descriptor_coverage.error_no_full_intersection"))

    if len(keep_positions) == len(valid_indices):
        return bundle

    filtered = dict(bundle)
    filtered["df_desc"] = bundle["df_desc"].iloc[keep_positions].reset_index(drop=True)
    filtered["X_all"] = np.asarray(bundle["X_all"])[keep_positions]
    filtered["y_all"] = np.asarray(bundle["y_all"])[keep_positions]
    filtered["valid_indices"] = [valid_indices[i] for i in keep_positions]
    row_positions_source = list(bundle.get("row_positions", valid_indices))
    filtered["row_positions"] = [
        row_positions_source[i]
        for i in keep_positions
    ]

    if "canonical_smiles" in bundle:
        filtered["canonical_smiles"] = [bundle["canonical_smiles"][i] for i in keep_positions]
    if "source_indices" in bundle:
        source_indices_source = list(bundle.get("source_indices", []))
        filtered["source_indices"] = [
            source_indices_source[i]
            for i in keep_positions
            if i < len(source_indices_source)
        ]

    if "record_ids" in bundle:
        record_ids_source = list(bundle.get("record_ids", []))
        filtered["record_ids"] = [
            record_ids_source[i]
            for i in keep_positions
            if i < len(record_ids_source)
        ]

    filtered_report = dict(bundle.get("report", {}))
    filtered_report["rows_before_required_descriptor_filter"] = int(len(valid_indices))
    filtered_report["rows_after_required_descriptor_filter"] = int(len(keep_positions))
    filtered_report["rows_removed_by_required_descriptor_filter"] = int(len(valid_indices) - len(keep_positions))
    filtered["report"] = filtered_report

    return filtered


def qspr_make_morfeus_bundle_from_dataframe(morfeus_df, target_col):
    """
    Делает bundle из morfeus-таблицы в формате, совместимом со store_descriptor_bundle().
    """
    if morfeus_df is None or not isinstance(morfeus_df, pd.DataFrame) or morfeus_df.empty:
        raise ValueError(t('morfeus.bundle_empty'))

    work = morfeus_df.copy()
    work = qspr_core.qspr_rename_duplicate_columns(work)

    if target_col not in work.columns:
        raise ValueError(t('morfeus.bundle_target_missing', col=target_col))

    work["_original_index"] = _qspr_descriptor_table_row_positions(
        work,
        "Morfeus",
    )
    work["row_position"] = work["_original_index"]

    if "morfeus_status" in work.columns:
        status_counts = work["morfeus_status"].astype(str).value_counts().to_dict()
        work = work[work["morfeus_status"].astype(str) == "ok"].copy()
    else:
        status_counts = {}

    if work.empty:
        raise ValueError(t('morfeus.bundle_no_ok_rows', statuses=status_counts))

    service_cols = {
        "row_index",
        "row_position",
        "_original_index",
        "compound_id",
        "input_smiles",
        "morfeus_status",
        "morfeus_error",
        "morfeus_traceback",
        "morfeus_3d_status",
        "morfeus_3d_message",
        "morfeus_sasa_status",
        "morfeus_dispersion_status",
        "morfeus_xtb_status",
        target_col,
    }

    descriptor_cols = [
        c for c in work.columns
        if str(c).startswith("morfeus_")
        and c not in service_cols
        and not str(c).endswith("_setting")
    ]

    work[target_col] = work[target_col].map(lambda value: data_quality_core.parse_target_value(value)).map(
        lambda parsed: parsed.value if not parsed.censor else np.nan
    )

    for col in descriptor_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    descriptor_cols = [
        col for col in descriptor_cols
        if work[col].notna().any()
    ]

    if not descriptor_cols:
        raise ValueError(t('morfeus.bundle_all_descriptors_empty', statuses=status_counts))

    valid_mask = work[target_col].notna()
    valid_mask = valid_mask & work[descriptor_cols].notna().any(axis=1)

    work = work.loc[valid_mask].copy()

    if work.empty:
        raise ValueError(t('morfeus.bundle_no_valid_rows', statuses=status_counts))

    # Preserve missing values for the imputer fitted inside each training fold.
    df_desc = work[descriptor_cols].copy()

    return {
        "X_all": df_desc.values.astype(float),
        "y_all": work[target_col].values.astype(float),
        "valid_indices": work["_original_index"].astype(int).tolist(),
        "desc_names": descriptor_cols,
        "df_desc": df_desc.reset_index(drop=True),
        "report": {
            "descriptor_source": "morfeus_3d_descriptors",
            "morfeus_status_counts": status_counts,
            "n_morfeus_valid_rows": len(work),
            "n_morfeus_descriptors": len(descriptor_cols),
        }
    }

def qspr_append_morfeus_to_bundle(base_bundle, morfeus_df, target_col):
    """
    Добавляет morfeus-дескрипторы к уже рассчитанному bundle.
    Сопоставляет исходные индексы и проверяет структуры и целевые значения.
    """
    if base_bundle is None:
        return qspr_make_morfeus_bundle_from_dataframe(morfeus_df, target_col)

    morfeus_bundle = qspr_make_morfeus_bundle_from_dataframe(
        morfeus_df=morfeus_df,
        target_col=target_col
    )

    base_desc = base_bundle["df_desc"].copy()
    base_desc["_original_index"] = list(base_bundle["valid_indices"])
    base_desc[target_col] = list(base_bundle["y_all"])

    morfeus_desc = morfeus_bundle["df_desc"].copy()
    morfeus_desc["_original_index"] = list(morfeus_bundle["valid_indices"])

    overlap = set(base_bundle["desc_names"]) & set(morfeus_bundle["desc_names"])
    if overlap:
        raise ValueError(f"Descriptor sources contain overlapping feature names: {sorted(overlap)}")

    merged = base_desc.merge(
        morfeus_desc,
        on="_original_index",
        validate="one_to_one",
        how="inner"
    )

    if merged.empty:
        raise ValueError(t('morfeus.append_merge_failed'))

    desc_names = list(base_bundle["desc_names"]) + list(morfeus_bundle["desc_names"])
    desc_names = [c for c in desc_names if c in merged.columns]

    y = merged[target_col].values.astype(float)
    X = merged[desc_names].values.astype(float)

    source_a = base_bundle.get("report", {}).get("descriptor_source", "base")
    source_label = f"{source_a}_plus_morfeus"

    return {
        "X_all": X,
        "y_all": y,
        "valid_indices": merged["_original_index"].astype(int).tolist(),
        "desc_names": desc_names,
        "df_desc": merged[desc_names].reset_index(drop=True),
        "report": {
            "descriptor_source": source_label,
            "n_objects": len(merged),
            "n_descriptors": len(desc_names),
            "morfeus_report": morfeus_bundle.get("report", {}),
            "base_report": base_bundle.get("report", {}),
        }
    }

def qspr_make_dscribe_bundle_from_dataframe(dscribe_df, target_col):
    """
    Делает bundle из DScribe-таблицы в формате, совместимом со store_descriptor_bundle().
    """
    if dscribe_df is None or not isinstance(dscribe_df, pd.DataFrame) or dscribe_df.empty:
        raise ValueError(t('dscribe.bundle_empty'))

    work = dscribe_df.copy()
    work = qspr_core.qspr_rename_duplicate_columns(work)

    if target_col not in work.columns:
        raise ValueError(t('dscribe.bundle_target_missing', col=target_col))

    work["_original_index"] = _qspr_descriptor_table_row_positions(
        work,
        "DScribe",
    )
    work["row_position"] = work["_original_index"]

    if "dscribe_status" in work.columns:
        status_counts = work["dscribe_status"].astype(str).value_counts().to_dict()
        work = work[work["dscribe_status"].astype(str) == "ok"].copy()
    else:
        status_counts = {}

    if work.empty:
        raise ValueError(t('dscribe.bundle_no_ok_rows', statuses=status_counts))

    service_cols = {
        "row_index",
        "row_position",
        "_original_index",
        "compound_id",
        "input_smiles",
        "dscribe_status",
        "dscribe_error",
        "dscribe_traceback",
        "dscribe_3d_status",
        "dscribe_3d_message",
        "dscribe_coulomb_status",
        "dscribe_max_atoms",
        target_col,
    }

    descriptor_cols = [
        c for c in work.columns
        if str(c).startswith("dscribe_")
        and c not in service_cols
        and not str(c).endswith("_setting")
    ]

    work[target_col] = work[target_col].map(lambda value: data_quality_core.parse_target_value(value)).map(
        lambda parsed: parsed.value if not parsed.censor else np.nan
    )

    for col in descriptor_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    descriptor_cols = [
        col for col in descriptor_cols
        if work[col].notna().any()
    ]

    if not descriptor_cols:
        raise ValueError(t('dscribe.bundle_all_descriptors_empty', statuses=status_counts))

    valid_mask = work[target_col].notna()
    valid_mask = valid_mask & work[descriptor_cols].notna().any(axis=1)

    work = work.loc[valid_mask].copy()

    if work.empty:
        raise ValueError(t('dscribe.bundle_no_valid_rows', statuses=status_counts))

    # Preserve missing values for the imputer fitted inside each training fold.
    df_desc = work[descriptor_cols].copy()

    return {
        "X_all": df_desc.values.astype(float),
        "y_all": work[target_col].values.astype(float),
        "valid_indices": work["_original_index"].astype(int).tolist(),
        "desc_names": descriptor_cols,
        "df_desc": df_desc.reset_index(drop=True),
        "report": {
            "descriptor_source": "dscribe_atomistic_descriptors",
            "dscribe_status_counts": status_counts,
            "n_dscribe_valid_rows": len(work),
            "n_dscribe_descriptors": len(descriptor_cols),
        }
    }

def qspr_append_dscribe_to_bundle(base_bundle, dscribe_df, target_col):
    """
    Добавляет DScribe-дескрипторы к уже рассчитанному bundle.
    Сопоставляет исходные индексы и проверяет структуры и целевые значения.
    """
    if base_bundle is None:
        return qspr_make_dscribe_bundle_from_dataframe(dscribe_df, target_col)

    dscribe_bundle = qspr_make_dscribe_bundle_from_dataframe(
        dscribe_df=dscribe_df,
        target_col=target_col
    )

    base_desc = base_bundle["df_desc"].copy()
    base_desc["_original_index"] = list(base_bundle["valid_indices"])
    base_desc[target_col] = list(base_bundle["y_all"])

    dscribe_desc = dscribe_bundle["df_desc"].copy()
    dscribe_desc["_original_index"] = list(dscribe_bundle["valid_indices"])

    overlap = set(base_bundle["desc_names"]) & set(dscribe_bundle["desc_names"])
    if overlap:
        raise ValueError(f"Descriptor sources contain overlapping feature names: {sorted(overlap)}")

    merged = base_desc.merge(
        dscribe_desc,
        on="_original_index",
        validate="one_to_one",
        how="inner"
    )

    if merged.empty:
        raise ValueError(t('dscribe.append_merge_failed'))

    desc_names = list(base_bundle["desc_names"]) + list(dscribe_bundle["desc_names"])
    desc_names = [c for c in desc_names if c in merged.columns]

    y = merged[target_col].values.astype(float)
    X = merged[desc_names].values.astype(float)

    source_a = base_bundle.get("report", {}).get("descriptor_source", "base")
    source_label = f"{source_a}_plus_dscribe"

    return {
        "X_all": X,
        "y_all": y,
        "valid_indices": merged["_original_index"].astype(int).tolist(),
        "desc_names": desc_names,
        "df_desc": merged[desc_names].reset_index(drop=True),
        "report": {
            "descriptor_source": source_label,
            "n_objects": len(merged),
            "n_descriptors": len(desc_names),
            "dscribe_report": dscribe_bundle.get("report", {}),
            "base_report": base_bundle.get("report", {}),
        }
    }

def qspr_make_xtb_bundle_from_dataframe(xtb_df, target_col):
    """
    Делает bundle из xTB-таблицы в формате, совместимом со store_descriptor_bundle().

    Логика:
    - берем только строки xtb_status == complete (или legacy ok);
    - целевое свойство должно быть числовым;
    - xTB-дескрипторы переводим в числа;
    - полностью пустые xTB-колонки удаляем;
    - строка сохраняется только при достаточной полноте xTB-дескрипторов.
    """
    if xtb_df is None or not isinstance(xtb_df, pd.DataFrame) or xtb_df.empty:
        raise ValueError(t('xtb.bundle_empty'))

    work = xtb_df.copy()

    if "_original_index" not in work.columns and "row_position" not in work.columns:
        raise ValueError(t('xtb.bundle_no_original_index'))
    work["_original_index"] = _qspr_descriptor_table_row_positions(work, "xTB")
    work["row_position"] = work["_original_index"]

    if target_col not in work.columns:
        raise ValueError(t('xtb.bundle_target_missing', col=target_col))

    if "xtb_status" not in work.columns:
        raise ValueError(t('xtb.bundle_no_status'))

    xtb_service_cols = {
        "xtb_status",
        "xtb_charge_status",
        "xtb_error",
        "xtb_message",
        "xtb_gradient_norm",
        "xtb_descriptor_n_expected",
        "xtb_descriptor_n_observed",
        "xtb_frontier_orbital_assignment_status",
        "xtb_formal_charge_rdkit",
        "xtb_requested_charge",
        "xtb_uhf",
        "xtb_multiplicity",
        "xtb_electron_count",
        "xtb_electronic_structure_type",
    }
    descriptor_cols = [
        c for c in work.columns
        if str(c).startswith("xtb_") and c != target_col and c not in xtb_service_cols
        and not str(c).endswith("_setting")
    ]

    if not descriptor_cols:
        raise ValueError(t('xtb.bundle_no_descriptors'))

    status_counts = (
        work["xtb_status"]
        .astype(str)
        .value_counts(dropna=False)
        .to_dict()
    )

    status_normalized = work["xtb_status"].astype(str).str.lower().str.strip()
    work = work[status_normalized.isin(["complete", "ok"])].copy()

    if work.empty:
        raise ValueError(t('xtb.bundle_no_ok_rows', statuses=status_counts))

    work[target_col] = work[target_col].map(lambda value: data_quality_core.parse_target_value(value)).map(
        lambda parsed: parsed.value if not parsed.censor else np.nan
    )

    for col in descriptor_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    descriptor_cols = [
        col for col in descriptor_cols
        if work[col].notna().any()
    ]

    if not descriptor_cols:
        raise ValueError(t('xtb.bundle_all_descriptors_empty', statuses=status_counts))

    completeness_source = work.get(
        "descriptor_completeness",
        pd.Series(np.nan, index=work.index),
    )
    completeness = pd.to_numeric(
        completeness_source,
        errors="coerce",
    )
    if not isinstance(completeness, pd.Series):
        completeness = pd.Series(completeness, index=work.index)
    if completeness.isna().all():
        completeness = work[descriptor_cols].notna().mean(axis=1)
    min_completeness = float(getattr(qspr_core, "XTB_MODEL_MIN_COMPLETENESS", 0.75))
    valid_mask = work[target_col].notna()
    valid_mask = valid_mask & completeness.ge(min_completeness)

    work = work.loc[valid_mask].copy()

    if work.empty:
        raise ValueError(t('xtb.bundle_no_valid_rows', statuses=status_counts))

    # Preserve missing values for the imputer fitted inside each training fold.
    df_desc = work[descriptor_cols].copy()

    return {
        "X_all": df_desc.values.astype(float),
        "y_all": work[target_col].values.astype(float),
        "valid_indices": work["_original_index"].astype(int).tolist(),
        "desc_names": descriptor_cols,
        "df_desc": df_desc.reset_index(drop=True),
        "report": {
            "descriptor_source": "xtb_quantum_descriptors",
            "xtb_status_counts": status_counts,
            "xtb_min_descriptor_completeness": min_completeness,
            "n_xtb_valid_rows": len(work),
            "n_xtb_descriptors": len(descriptor_cols),
        }
    }

def qspr_append_xtb_to_bundle(base_bundle, xtb_df, target_col, merge_policy="inner"):
    """
    Добавляет xTB-дескрипторы к уже рассчитанному molecular bundle.
    Сопоставляет исходные индексы и проверяет структуры и целевые значения.
    """
    if base_bundle is None:
        return qspr_make_xtb_bundle_from_dataframe(xtb_df, target_col)

    from rdkit import Chem

    xtb_bundle = qspr_make_xtb_bundle_from_dataframe(xtb_df, target_col)
    base_rows = pd.Index(base_bundle["valid_indices"])
    xtb_rows = pd.Index(xtb_bundle["valid_indices"])
    if not base_rows.is_unique or base_rows.hasnans:
        raise ValueError("Molecular row positions must be present and unique.")
    base_row_count = len(base_rows)
    xtb_valid_row_count = len(xtb_rows)
    merge_policy = str(merge_policy or "inner").strip().lower()
    if merge_policy not in {"inner", "left"}:
        raise ValueError(f"Unsupported descriptor merge policy: {merge_policy}")

    # xTB positions can be local to a separately sampled or reordered frame.
    meta = xtb_df.set_index(_qspr_descriptor_table_row_positions(xtb_df, "xTB")).loc[xtb_rows]
    if "source_indices" in base_bundle and "source_index" in meta:
        source = pd.Index(base_bundle["source_indices"])
        incoming = pd.Index(meta["source_index"])
        if len(source) != len(base_rows):
            raise ValueError("Molecular source indices do not match row count.")
        if source.is_unique and not source.hasnans and not incoming.hasnans:
            if not incoming.is_unique:
                raise ValueError("Ambiguous xTB source identifiers.")
            # Source identifiers take precedence over local positions.
            locations = source.get_indexer(incoming)
            xtb_rows = pd.Index([base_rows[k] if k >= 0 else None for k in locations])
        else:
            for pos, label in zip(xtb_rows, incoming):
                if pos in base_rows and source[base_rows.get_loc(pos)] != label:
                    raise ValueError("Inconsistent xTB source index at shared position.")

    shared = xtb_rows.isin(base_rows)
    row_ids = xtb_rows[shared]
    offsets = base_rows.get_indexer(row_ids)
    if "canonical_smiles" in base_bundle and "SMILES" in meta:
        for offset, smiles in zip(offsets, meta.loc[shared, "SMILES"]):
            mol = Chem.MolFromSmiles(str(smiles).strip())
            if mol is None or Chem.MolToSmiles(mol) != base_bundle["canonical_smiles"][offset]:
                raise ValueError("xTB and molecular structures disagree for a shared row.")
    if not np.array_equal(np.asarray(base_bundle["y_all"])[offsets], xtb_bundle["y_all"][shared]):
        raise ValueError("xTB and molecular target values disagree for a shared row.")
    base_desc = base_bundle["df_desc"].set_axis(base_rows)
    xtb_desc = xtb_bundle["df_desc"].loc[shared].set_axis(row_ids)
    if target_col in base_bundle["desc_names"] or target_col in xtb_bundle["desc_names"]:
        raise ValueError("Target column conflicts with a descriptor name.")
    base_desc[target_col] = base_bundle["y_all"]

    overlap = set(base_bundle["desc_names"]) & set(xtb_bundle["desc_names"])
    if overlap:
        raise ValueError(f"Descriptor sources contain overlapping feature names: {sorted(overlap)}")

    merged = base_desc.join(xtb_desc, how=merge_policy, validate="one_to_one")
    merged["_original_index"] = merged.index
    if merged.empty:
        raise ValueError(t('xtb.append_merge_failed'))

    desc_names = list(base_bundle["desc_names"]) + list(xtb_bundle["desc_names"])

    merged[target_col] = qspr_core.qspr_to_numeric(merged[target_col])

    for col in desc_names:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    valid_mask = merged[target_col].notna()
    valid_mask = valid_mask & merged[desc_names].notna().any(axis=1)

    merged = merged.loc[valid_mask].copy()

    if merged.empty:
        raise ValueError(t('xtb.append_no_valid_rows'))

    # Fit all missing-value statistics inside the training fold.
    kept = base_rows.get_indexer(merged.index)
    metadata = {}
    for field in ("record_ids", "source_indices", "row_positions", "canonical_smiles"):
        if field in base_bundle:
            values = list(base_bundle[field])
            if len(values) != len(base_rows):
                raise ValueError(f"{field} must align with molecular rows.")
            metadata[field] = [values[k] for k in kept]
    for field in ("rdkit_charge_diagnostics", "descriptor_quality",
                  "mordred_descriptor_errors", "padel_descriptor_warnings"):
        table = base_bundle.get(field)
        if isinstance(table, pd.DataFrame):
            if "row_position" in table:
                table = table.loc[table["row_position"].isin(merged.index)]
            metadata[field] = table.reset_index(drop=True)
    return {
        **metadata,
        "descriptor_provenance": qspr_core.qspr_descriptor_provenance_table(desc_names),
        "X_all": merged[desc_names].values.astype(float),
        "y_all": merged[target_col].values.astype(float),
        "valid_indices": merged["_original_index"].astype(int).tolist(),
        "desc_names": desc_names,
        "df_desc": merged[desc_names].reset_index(drop=True),
        "report": {
            "descriptor_source": "molecular_plus_xtb",
            "molecular_rows_before_xtb_join": int(base_row_count),
            "xtb_valid_rows_before_join": int(xtb_valid_row_count),
            "rows_after_xtb_join": int(len(merged)),
            "rows_lost_by_xtb_join": int(max(0, base_row_count - len(merged))),
            "xtb_matched_positions": row_ids.astype(int).tolist(),
            "rows_after_xtb_inner_join": len(row_ids),
            "rows_lost_by_xtb_inner_join": base_row_count - len(row_ids),
            "xtb_join_type": merge_policy,
            "descriptor_merge_policy": merge_policy.upper(),
        }
    }

def get_model_params_from_session():
    """Параметры моделей из session_state для qspr_core."""
    return {
        "random_seed": st.session_state.get("random_seed", 42),
        "pls_components": st.session_state.get("pls_components", 2),
        "ridge_alpha": st.session_state.get("ridge_alpha", 1.0),
        "lasso_alpha": st.session_state.get("lasso_alpha", 0.01),
        "elastic_alpha": st.session_state.get("elastic_alpha", 0.01),
        "elastic_l1_ratio": st.session_state.get("elastic_l1_ratio", 0.5),
        "rf_n_estimators": st.session_state.get("rf_n_estimators", 300),
        "xgb_n_estimators": st.session_state.get("xgb_n_estimators", 300),
        "xgb_learning_rate": st.session_state.get("xgb_learning_rate", 0.05),
        "xgb_max_depth": st.session_state.get("xgb_max_depth", 4),
        "lightgbm_n_estimators": st.session_state.get("lightgbm_n_estimators", 300),
        "lightgbm_learning_rate": st.session_state.get("lightgbm_learning_rate", 0.05),
        "lightgbm_num_leaves": st.session_state.get("lightgbm_num_leaves", 31),
        "catboost_iterations": st.session_state.get("catboost_iterations", 300),
        "catboost_learning_rate": st.session_state.get("catboost_learning_rate", 0.05),
        "catboost_depth": st.session_state.get("catboost_depth", 6),
        "stacking_cv": st.session_state.get("stacking_cv", 5),
        "stacking_passthrough": st.session_state.get("stacking_passthrough", False),
        "svr_c": st.session_state.get("svr_c", 10.0),
        "svr_epsilon": st.session_state.get("svr_epsilon", 0.1),
        "svr_gamma": st.session_state.get("svr_gamma", "scale"),
        "gpr_alpha": st.session_state.get("gpr_alpha", 0.000001),
        "gpr_length_scale": st.session_state.get("gpr_length_scale", 1.0),
        "gpr_noise_level": st.session_state.get("gpr_noise_level", 0.1),
        "knn_n_neighbors": st.session_state.get("knn_n_neighbors", 5),
        "knn_weights": st.session_state.get("knn_weights", "distance"),
        "cart_max_depth": st.session_state.get("cart_max_depth", 5),
        "cart_min_samples_leaf": st.session_state.get("cart_min_samples_leaf", 2),
        "mars_degree": st.session_state.get("mars_degree", 2),
        "mars_alpha": st.session_state.get("mars_alpha", 1.0),
        "spline_n_knots": st.session_state.get("spline_n_knots", 5),
        "spline_degree": st.session_state.get("spline_degree", 3),
        "spline_alpha": st.session_state.get("spline_alpha", 1.0),
        "gam_n_splines": st.session_state.get("gam_n_splines", 6),
        "gam_degree": st.session_state.get("gam_degree", 3),
        "gam_alpha": st.session_state.get("gam_alpha", 1.0),
        "gep_population_size": st.session_state.get("gep_population_size", 500),
        "gep_generations": st.session_state.get("gep_generations", 20),
        "gep_max_depth": st.session_state.get("gep_max_depth", 4),
        "gp_population_size": st.session_state.get("gp_population_size", 500),
        "gp_generations": st.session_state.get("gp_generations", 20),
        "gp_max_depth": st.session_state.get("gp_max_depth", 4),
        "pysr_niterations": st.session_state.get("pysr_niterations", 40),
        "pysr_populations": st.session_state.get("pysr_populations", 8),
        "pysr_maxsize": st.session_state.get("pysr_maxsize", 20),
        "voting_rf_weight": st.session_state.get("voting_rf_weight", 1.0),
        "voting_extra_trees_weight": st.session_state.get("voting_extra_trees_weight", 1.0),
        "voting_ridge_weight": st.session_state.get("voting_ridge_weight", 1.0),
        "et_n_estimators": st.session_state.get("et_n_estimators", 300),
        "et_max_depth": st.session_state.get("et_max_depth", None),
        "et_min_samples_split": st.session_state.get("et_min_samples_split", 2),
        "et_min_samples_leaf": st.session_state.get("et_min_samples_leaf", 1),
        "et_max_features": st.session_state.get("et_max_features", "sqrt"),
    }


QSPR_IS_CLOUD_RUNTIME = (
    os.environ.get("AUGUR_QSPR_CLOUD_GUARD", "").lower() in {"1", "true", "yes", "y"}
    or os.getcwd().replace("\\", "/").startswith("/mount/src/")
    or os.path.abspath(__file__).replace("\\", "/").startswith("/mount/src/")
)
QSPR_LOO_MAX_SAMPLES = int(os.environ.get("AUGUR_QSPR_LOO_MAX_SAMPLES", "150"))
QSPR_LOO_HEAVY_MAX_SAMPLES = int(os.environ.get("AUGUR_QSPR_LOO_HEAVY_MAX_SAMPLES", "40"))
QSPR_ALLOW_EXPENSIVE_LOO = os.environ.get("AUGUR_QSPR_ALLOW_EXPENSIVE_LOO", "").lower() in {
    "1",
    "true",
    "yes",
    "y",
}
QSPR_LOO_HEAVY_MODELS = {
    "Random Forest",
    "Extra Trees",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLP Regression",
    "Gaussian Process Regression (GPR)",
    "AdaBoost Regressor",
    "HistGradientBoosting Regressor",
    "Stacking",
    "Voting Regressor",
    "GEP Symbolic Regression",
    "Genetic Programming Regression",
    "PySR",
}


def qspr_loo_skip_reason(model_name, n_samples):
    if QSPR_ALLOW_EXPENSIVE_LOO or not QSPR_IS_CLOUD_RUNTIME:
        return None

    model_key = normalize_runtime_name(model_name)

    if int(n_samples) > QSPR_LOO_MAX_SAMPLES:
        return t(
            "loo_guard.skip_general",
            n=int(n_samples),
            limit=QSPR_LOO_MAX_SAMPLES,
        )

    if model_key in QSPR_LOO_HEAVY_MODELS and int(n_samples) > QSPR_LOO_HEAVY_MAX_SAMPLES:
        return t(
            "loo_guard.skip_heavy",
            model=model_name,
            n=int(n_samples),
            limit=QSPR_LOO_HEAVY_MAX_SAMPLES,
        )

    return None


def qspr_metric_from_result(result, metric_name, metrics_key="metrics"):
    """Безопасно достаёт метрику из результата валидации."""
    if result is None:
        return np.nan

    metrics = result.get(metrics_key, {}) if isinstance(result, dict) else {}

    try:
        value = metrics.get(metric_name, np.nan)
        return float(value)
    except Exception:
        return np.nan


def qspr_model_group_for_name(model_name, model_groups=None):
    """Находит группу модели по её названию."""
    catalog_group = get_model_group(model_name)
    if catalog_group:
        return catalog_group

    if model_groups is None:
        try:
            model_groups = qspr_core.qspr_available_model_options()
        except Exception:
            model_groups = {}

    for group_name, models in model_groups.items():
        if model_name in models:
            return group_name

    return ""


def qspr_make_model_comment(row):
    """Короткий экспертный комментарий к строке сравнения моделей."""
    comments = []

    trained_r2 = row.get("Train R²", np.nan)
    holdout_r2 = row.get("Hold-out R²", np.nan)
    kfold_q2 = row.get("K-Fold Q²", np.nan)
    loo_q2 = row.get("LOO Q²", np.nan)
    rmse = row.get("RMSE", np.nan)
    outside_ad = row.get("Вне AD", np.nan)

    if pd.isna(holdout_r2) and pd.isna(kfold_q2) and pd.isna(loo_q2):
        comments.append(t('model_comment.no_validation'))

    cv_values = [v for v in [kfold_q2, loo_q2] if pd.notna(v)]

    if cv_values:
        best_cv = max(cv_values)
        if best_cv >= 0.75:
            comments.append(t('model_comment.cv_strong'))
        elif best_cv >= 0.50:
            comments.append(t('model_comment.cv_moderate'))
        elif best_cv >= 0.20:
            comments.append(t('model_comment.cv_weak'))
        else:
            comments.append(t('model_comment.cv_random'))

    if pd.notna(trained_r2) and pd.notna(kfold_q2):
        if trained_r2 - kfold_q2 > 0.30:
            comments.append(t('model_comment.overfitting'))

    if pd.notna(trained_r2) and pd.notna(loo_q2):
        if trained_r2 - loo_q2 > 0.30 and t('model_comment.overfitting') not in comments:
            comments.append(t('model_comment.overfitting'))

    if pd.notna(outside_ad) and outside_ad > 0:
        outside_ad_count = int(outside_ad)
        comments.append(t(
            'model_comment.outside_ad',
            n=outside_ad_count,
            count=outside_ad_count
        ))

    if pd.notna(rmse):
        comments.append(t('model_comment.rmse_in_rating'))

    if not comments:
        comments.append(t('model_comment.default'))

    return "; ".join(comments)


def qspr_build_model_comparison_table():
    """Формирует сводную таблицу сравнения обученных и валидированных моделей."""
    trained = st.session_state.get("trained_models", {}) or {}
    holdouts = st.session_state.get("holdout_results_dict", {}) or {}
    kfolds = st.session_state.get("kfold_results_dict", {}) or {}
    loos = st.session_state.get("loo_results_dict", {}) or {}

    model_names = sorted(set(trained.keys()) | set(holdouts.keys()) | set(kfolds.keys()) | set(loos.keys()))

    rows = []

    for name in model_names:
        model_data = trained.get(name, {}) or {}
        hold = holdouts.get(name)
        kfold = kfolds.get(name)
        loo = loos.get(name)
        if not qspr_validation_result_is_current(name, hold, "holdout"):
            hold = None
        if not qspr_validation_result_is_current(name, kfold, "kfold"):
            kfold = None
        if not qspr_validation_result_is_current(name, loo, "loo"):
            loo = None

        n_out_ad, pct_out_ad = applicability_domain_core.qspr_count_outside_ad_for_model(model_data) if model_data else (np.nan, np.nan)

        candidate_rmse = [
            qspr_metric_from_result(hold, "RMSE", metrics_key="metrics_test"),
            qspr_metric_from_result(kfold, "RMSE"),
            qspr_metric_from_result(loo, "RMSE"),
        ]
        candidate_mae = [
            qspr_metric_from_result(hold, "MAE", metrics_key="metrics_test"),
            qspr_metric_from_result(kfold, "MAE"),
            qspr_metric_from_result(loo, "MAE"),
        ]

        rmse_available = [x for x in candidate_rmse if pd.notna(x)]
        mae_available = [x for x in candidate_mae if pd.notna(x)]

        row = {
            t('comparison.model'): name,
            t('comparison.group'): qspr_model_group_for_name(name),
            "Train R²": float(model_data.get("metrics", {}).get("R2", np.nan)) if model_data else np.nan,
            "Hold-out R²": qspr_metric_from_result(hold, "R2", metrics_key="metrics_test"),
            "K-Fold Q²": qspr_metric_from_result(kfold, "R2"),
            "LOO Q²": qspr_metric_from_result(loo, "R2"),
            "RMSE": float(np.nanmean(rmse_available)) if rmse_available else np.nan,
            "MAE": float(np.nanmean(mae_available)) if mae_available else np.nan,
            t('comparison.outside_ad'): n_out_ad,
            t('comparison.outside_ad_percent'): pct_out_ad,
            t('comparison.checks'): ", ".join([
                label for label, res in [
                    ("Hold-out", hold),
                    ("K-Fold", kfold),
                    ("LOO", loo),
                ]
                if res is not None
            ]) or t('comparison.only_training'),
        }

        row[t('comparison.comment')] = qspr_make_model_comment(row)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    table = pd.DataFrame(rows)

    rank_parts = []

    for col in ["K-Fold Q²", "LOO Q²", "Hold-out R²"]:
        if table[col].notna().any():
            rank_parts.append(table[col].rank(ascending=False, na_option="bottom"))

    for col in ["RMSE", "MAE", t('comparison.outside_ad')]:
        if table[col].notna().any():
            rank_parts.append(table[col].rank(ascending=True, na_option="bottom"))

    if rank_parts:
        rank_sum = np.zeros(len(table), dtype=float)
        for r in rank_parts:
            rank_sum += r.values.astype(float)
        table[t('comparison.rating')] = rank_sum / len(rank_parts)
    else:
        table[t('comparison.rating')] = np.nan

    table = table.sort_values(
        by=[t('comparison.rating'), "K-Fold Q²", "LOO Q²", "Hold-out R²"],
        ascending=[True, False, False, False],
        na_position="last"
    ).reset_index(drop=True)

    table.insert(0, t('comparison.place'), range(1, len(table) + 1))

    return table


def qspr_run_missing_validation_for_models(
    model_names,
    X,
    y,
    valid_indices,
    smiles,
    target_col,
    run_holdout=False,
    run_kfold=True,
    run_loo=False,
    holdout_test_size=0.2,
    holdout_random_state=42,
    kfold_k=5,
):
    """Досчитывает выбранные типы валидации для списка обученных моделей."""
    messages = []
    params = get_model_params_from_session()

    for candidate_model in model_names:
        holdout_settings = {
            "kind": "holdout",
            "test_size": holdout_test_size,
            "random_state": holdout_random_state,
            "use_random": True,
            "stratify_y_quantiles": False,
            "manual_indices": None,
        }
        holdout_hash = analysis_result_hash(
            st.session_state,
            candidate_model,
            params=params,
            validation_settings=holdout_settings,
            X=X,
            y=y,
            desc_names=st.session_state.get("desc_names"),
            valid_indices=valid_indices,
        )
        if run_holdout and not cached_result_is_current(
            st.session_state.holdout_results_dict.get(candidate_model),
            holdout_hash,
        ):
            res_hold = qspr_core.qspr_holdout_validation(
                X=X,
                y=y,
                model_name=candidate_model,
                valid_indices=valid_indices,
                smiles=smiles,
                test_size=holdout_test_size,
                random_state=holdout_random_state,
                use_random=True,
                manual_indices=None,
                params=params,
                scale=True,
            )
            res_hold["validation_settings"] = holdout_settings
            st.session_state.holdout_results_dict[candidate_model] = attach_result_cache_metadata(
                res_hold,
                holdout_hash,
            )
            combined_df = pd.concat([res_hold["train_table"], res_hold["test_table"]], ignore_index=True)
            qspr_core.qspr_save_results_auto(combined_df, "holdout", target_col, len(y))
            messages.append(f"Hold-out: {candidate_model}")

        kfold_settings = {"kind": "kfold", "k": kfold_k, "shuffle": True, "random_state": 42}
        kfold_hash = analysis_result_hash(
            st.session_state,
            candidate_model,
            params=params,
            validation_settings=kfold_settings,
            X=X,
            y=y,
            desc_names=st.session_state.get("desc_names"),
            valid_indices=valid_indices,
        )
        if run_kfold and not cached_result_is_current(
            st.session_state.kfold_results_dict.get(candidate_model),
            kfold_hash,
        ):
            res_kfold = qspr_core.qspr_kfold_validation(
                X=X,
                y=y,
                model_name=candidate_model,
                valid_indices=valid_indices,
                smiles=smiles,
                k=kfold_k,
                params=params,
                scale=True,
                shuffle=True,
                random_state=42,
            )
            res_kfold["validation_settings"] = kfold_settings
            st.session_state.kfold_results_dict[candidate_model] = attach_result_cache_metadata(
                res_kfold,
                kfold_hash,
            )
            qspr_core.qspr_save_results_auto(res_kfold["result_table"], "kfold", target_col, len(y))
            messages.append(f"K-Fold: {candidate_model}")

        loo_settings = {"kind": "loo"}
        loo_hash = analysis_result_hash(
            st.session_state,
            candidate_model,
            params=params,
            validation_settings=loo_settings,
            X=X,
            y=y,
            desc_names=st.session_state.get("desc_names"),
            valid_indices=valid_indices,
        )
        if run_loo and not cached_result_is_current(
            st.session_state.loo_results_dict.get(candidate_model),
            loo_hash,
        ):
            loo_skip_reason = qspr_loo_skip_reason(candidate_model, len(y))
            if loo_skip_reason:
                messages.append(loo_skip_reason)
                continue

            res_loo = qspr_core.qspr_loo_validation(
                X=X,
                y=y,
                model_name=candidate_model,
                valid_indices=valid_indices,
                smiles=smiles,
                params=params,
                scale=True,
            )
            res_loo["validation_settings"] = loo_settings
            st.session_state.loo_results_dict[candidate_model] = attach_result_cache_metadata(
                res_loo,
                loo_hash,
            )
            qspr_core.qspr_save_results_auto(res_loo["result_table"], "loo", target_col, len(y))
            messages.append(f"LOO: {candidate_model}")

    return messages



def qspr_auto_train_validate_models_for_comparison(
    model_names,
    X,
    y,
    valid_indices,
    smiles,
    target_col,
    run_holdout=True,
    run_kfold=True,
    run_loo=False,
    holdout_test_size=0.2,
    holdout_random_state=42,
    kfold_k=5,
    force_retrain=True,
    progress_callback=None,
):
    """
    Настоящее сравнение моделей-кандидатов:
    1) обучает каждую выбранную модель на тех же дескрипторах;
    2) считает выбранные схемы валидации;
    3) сохраняет результаты в session_state;
    4) возвращает сообщения и ошибки по моделям.
    """
    messages = []
    errors = []
    params = get_model_params_from_session()

    if "trained_models" not in st.session_state:
        st.session_state.trained_models = {}
    if "holdout_results_dict" not in st.session_state:
        st.session_state.holdout_results_dict = {}
    if "kfold_results_dict" not in st.session_state:
        st.session_state.kfold_results_dict = {}
    if "loo_results_dict" not in st.session_state:
        st.session_state.loo_results_dict = {}

    total_models = len(model_names)
    for model_index, candidate_model in enumerate(model_names, 1):
        if progress_callback is not None:
            progress_callback(candidate_model, model_index, total_models)
        try:
            train_hash = analysis_result_hash(
                st.session_state,
                candidate_model,
                params=params,
                validation_settings={"kind": "train"},
                X=X,
                y=y,
                desc_names=st.session_state.get("desc_names"),
                valid_indices=valid_indices,
            )
            if force_retrain or not cached_result_is_current(
                st.session_state.trained_models.get(candidate_model),
                train_hash,
            ):
                train_res = qspr_core.qspr_train_analysis_model(
                    X=X,
                    y=y,
                    model_name=candidate_model,
                    params=params,
                    scale=True,
                )
                st.session_state.trained_models[candidate_model] = attach_result_cache_metadata(
                    train_res,
                    train_hash,
                )
                messages.append(t('training.trained_model', model=candidate_model))

            holdout_settings = {
                "kind": "holdout",
                "test_size": holdout_test_size,
                "random_state": holdout_random_state,
                "use_random": True,
                "stratify_y_quantiles": False,
                "manual_indices": None,
            }
            holdout_hash = analysis_result_hash(
                st.session_state,
                candidate_model,
                params=params,
                validation_settings=holdout_settings,
                X=X,
                y=y,
                desc_names=st.session_state.get("desc_names"),
                valid_indices=valid_indices,
            )
            if run_holdout and (
                force_retrain
                or not cached_result_is_current(
                    st.session_state.holdout_results_dict.get(candidate_model),
                    holdout_hash,
                )
            ):
                res_hold = qspr_core.qspr_holdout_validation(
                    X=X,
                    y=y,
                    model_name=candidate_model,
                    valid_indices=valid_indices,
                    smiles=smiles,
                    test_size=holdout_test_size,
                    random_state=holdout_random_state,
                    use_random=True,
                    manual_indices=None,
                    params=params,
                    scale=True,
                )
                res_hold["validation_settings"] = holdout_settings
                st.session_state.holdout_results_dict[candidate_model] = attach_result_cache_metadata(
                    res_hold,
                    holdout_hash,
                )
                combined_df = pd.concat([res_hold["train_table"], res_hold["test_table"]], ignore_index=True)
                qspr_core.qspr_save_results_auto(combined_df, "holdout", target_col, len(y))

            kfold_settings = {"kind": "kfold", "k": kfold_k, "shuffle": True, "random_state": 42}
            kfold_hash = analysis_result_hash(
                st.session_state,
                candidate_model,
                params=params,
                validation_settings=kfold_settings,
                X=X,
                y=y,
                desc_names=st.session_state.get("desc_names"),
                valid_indices=valid_indices,
            )
            if run_kfold and (
                force_retrain
                or not cached_result_is_current(
                    st.session_state.kfold_results_dict.get(candidate_model),
                    kfold_hash,
                )
            ):
                res_kfold = qspr_core.qspr_kfold_validation(
                    X=X,
                    y=y,
                    model_name=candidate_model,
                    valid_indices=valid_indices,
                    smiles=smiles,
                    k=kfold_k,
                    params=params,
                    scale=True,
                    shuffle=True,
                    random_state=42,
                )
                res_kfold["validation_settings"] = kfold_settings
                st.session_state.kfold_results_dict[candidate_model] = attach_result_cache_metadata(
                    res_kfold,
                    kfold_hash,
                )
                qspr_core.qspr_save_results_auto(res_kfold["result_table"], "kfold", target_col, len(y))

            loo_settings = {"kind": "loo"}
            loo_hash = analysis_result_hash(
                st.session_state,
                candidate_model,
                params=params,
                validation_settings=loo_settings,
                X=X,
                y=y,
                desc_names=st.session_state.get("desc_names"),
                valid_indices=valid_indices,
            )
            if run_loo and (
                force_retrain
                or not cached_result_is_current(
                    st.session_state.loo_results_dict.get(candidate_model),
                    loo_hash,
                )
            ):
                loo_skip_reason = qspr_loo_skip_reason(candidate_model, len(y))
                if loo_skip_reason:
                    errors.append({
                        t('training.model'): candidate_model,
                        t('training.group'): qspr_model_group_for_name(candidate_model),
                        t('training.error'): loo_skip_reason,
                    })
                    continue

                res_loo = qspr_core.qspr_loo_validation(
                    X=X,
                    y=y,
                    model_name=candidate_model,
                    valid_indices=valid_indices,
                    smiles=smiles,
                    params=params,
                    scale=True,
                )
                res_loo["validation_settings"] = loo_settings
                st.session_state.loo_results_dict[candidate_model] = attach_result_cache_metadata(
                    res_loo,
                    loo_hash,
                )
                qspr_core.qspr_save_results_auto(res_loo["result_table"], "loo", target_col, len(y))

        except Exception as e:
            errors.append({
                t('training.model'): candidate_model,
                t('training.group'): qspr_model_group_for_name(candidate_model),
                t('training.error'): str(e),
            })
            continue

    return messages, pd.DataFrame(errors)

def qspr_bootstrap_validation(
    X,
    y,
    model_name,
    valid_indices,
    smiles,
    target_col,
    params=None,
    n_iterations=200,
    sample_fraction=1.0,
    random_state=42,
    scale=True,
    min_oob_size=2,
    progress_callback=None,
    selector_config=None
):
    """
    Bootstrap / out-of-bag validation для QSPR-модели.

    Логика:
    - на каждой итерации берём bootstrap-выборку с возвращением;
    - обучаем модель на bootstrap-выборке;
    - проверяем на out-of-bag объектах, которые не попали в bootstrap train;
    - считаем R2, RMSE, MAE, MAPE;
    - возвращаем mean ± std по итерациям.

    Это полезно для малых выборок, где одиночный Hold-out может быть нестабилен.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != n:
        raise ValueError("Bootstrap descriptor and target rows must align.")

    if n < 5:
        raise ValueError(t('bootstrap.min_compounds'))

    if params is None:
        params = {}

    if valid_indices is None:
        valid_indices = list(range(n))
    else:
        valid_indices = list(valid_indices)

    if smiles is None:
        smiles = [""] * n
    else:
        smiles = list(smiles)

    if len(valid_indices) != n or len(smiles) != n:
        raise ValueError("Bootstrap identifiers and structures must align with the input rows.")

    n_iterations = int(n_iterations)
    n_iterations = max(1, n_iterations)

    sample_fraction = float(sample_fraction)

    if sample_fraction <= 0:
        raise ValueError(t('bootstrap.sample_fraction_positive'))

    boot_size = int(round(n * sample_fraction))
    boot_size = max(2, boot_size)

    rng = np.random.default_rng(int(random_state))

    iteration_rows = []
    oob_prediction_rows = []
    failed_iteration_rows = []
    skipped_iterations = 0

    for i in range(n_iterations):
        iteration_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        bootstrap_idx = np.array([], dtype=int)
        bootstrap_unique = set()
        oob_idx = np.array([], dtype=int)
        scored_n = 0
        try:
            iter_rng = np.random.default_rng(iteration_seed)
            bootstrap_idx = iter_rng.integers(0, n, size=boot_size)
            bootstrap_unique = set(bootstrap_idx.tolist())

            oob_idx = np.array(
                [j for j in range(n) if j not in bootstrap_unique],
                dtype=int
            )

            if len(oob_idx) < int(min_oob_size):
                skipped_iterations += 1

                iteration_rows.append({
                    t('bootstrap.iteration'): i + 1,
                    t('bootstrap.status'): "skipped_no_oob",
                    "Train n": len(bootstrap_idx),
                    "Train unique n": len(bootstrap_unique),
                    "OOB n": len(oob_idx),
                    "OOB scored n": 0,
                    "R2 OOB": np.nan,
                    "RMSE OOB": np.nan,
                    "MAE OOB": np.nan,
                    "MAPE OOB, %": np.nan,
                })
                failed_iteration_rows.append({
                    "iteration": i + 1,
                    "seed": iteration_seed,
                    "status": "skipped_no_oob",
                    "reason": "OOB size below minimum",
                    "train_n": int(len(bootstrap_idx)),
                    "train_unique_n": int(len(bootstrap_unique)),
                    "oob_n": int(len(oob_idx)),
                    "model": model_name,
                    "model_params": dict(params or {}),
                })

                if progress_callback is not None:
                    progress_callback(i + 1, n_iterations)

                continue

            X_train = X[bootstrap_idx]
            y_train = y[bootstrap_idx]

            X_oob = X[oob_idx]
            y_oob = y[oob_idx]

            model = qspr_core.qspr_create_regression_model(
                model_name,
                n_samples=X_train.shape[0],
                n_features=X_train.shape[1],
                params=params
            )
            model = qspr_core.qspr_make_model_pipeline(
                model,
                scale=scale,
                selector_config=selector_config
            )

            model.fit(X_train, y_train)

            predictions = np.asarray(model.predict(X_oob), dtype=float)
            if predictions.shape not in ((len(oob_idx),), (len(oob_idx), 1)):
                raise ValueError("Expected one prediction per OOB row.")
            y_oob_pred = predictions.reshape(-1)
            scored_n = int(np.sum(np.isfinite(y_oob) & np.isfinite(y_oob_pred)))
            if scored_n != len(oob_idx):
                raise ValueError(f"Only {scored_n}/{len(oob_idx)} OOB pairs are finite.")
            metrics_oob = qspr_core.qspr_metrics(y_oob, y_oob_pred)
            prediction_rows = []
            for local_pos, idx_oob in enumerate(oob_idx):
                row_id = valid_indices[idx_oob]
                original_row = int(row_id) + 1 if isinstance(row_id, (int, np.integer)) else row_id
                error = float(y_oob[local_pos] - y_oob_pred[local_pos])
                prediction_rows.append({
                    t('bootstrap.iteration'): i + 1,
                    t('bootstrap.original_row'): original_row,
                    "SMILES": smiles[idx_oob],
                    t('bootstrap.experimental'): float(y_oob[local_pos]),
                    t('bootstrap.predicted'): float(y_oob_pred[local_pos]),
                    t('bootstrap.error'): error,
                    t('bootstrap.abs_error'): abs(error),
                })

            iteration_rows.append({
                t('bootstrap.iteration'): i + 1,
                t('bootstrap.status'): "ok",
                "Train n": len(bootstrap_idx),
                "Train unique n": len(bootstrap_unique),
                "OOB n": len(oob_idx),
                "OOB scored n": scored_n,
                "R2 OOB": metrics_oob.get("R2", np.nan),
                "RMSE OOB": metrics_oob.get("RMSE", np.nan),
                "MAE OOB": metrics_oob.get("MAE", np.nan),
                "MAPE OOB, %": metrics_oob.get("MAPE_percent", np.nan),
            })
            oob_prediction_rows.extend(prediction_rows)

        except Exception as e:
            skipped_iterations += 1

            iteration_rows.append({
                t('bootstrap.iteration'): i + 1,
                t('bootstrap.status'): f"error: {e}",
                "Train n": len(bootstrap_idx) if len(bootstrap_idx) else np.nan,
                "Train unique n": len(bootstrap_unique) if bootstrap_unique else np.nan,
                "OOB n": len(oob_idx),
                "OOB scored n": scored_n,
                "R2 OOB": np.nan,
                "RMSE OOB": np.nan,
                "MAE OOB": np.nan,
                "MAPE OOB, %": np.nan,
            })
            failed_iteration_rows.append({
                "iteration": i + 1,
                "seed": iteration_seed,
                "status": "error",
                "reason": str(e),
                "train_n": int(len(bootstrap_idx)) if len(bootstrap_idx) else 0,
                "train_unique_n": int(len(bootstrap_unique)) if bootstrap_unique else 0,
                "oob_n": int(len(oob_idx)),
                "oob_scored_n": scored_n,
                "model": model_name,
                "model_params": dict(params or {}),
            })

        if progress_callback is not None:
            progress_callback(i + 1, n_iterations)

    iterations_table = pd.DataFrame(iteration_rows)
    oob_predictions_table = pd.DataFrame(oob_prediction_rows)
    failed_iterations_table = pd.DataFrame(failed_iteration_rows)

    ok_table = iterations_table[
        iterations_table[t('bootstrap.status')] == "ok"
    ].copy()

    def _mean_std(col):
        if ok_table.empty or col not in ok_table.columns:
            return np.nan, np.nan

        values = pd.to_numeric(ok_table[col], errors="coerce").replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if values.empty:
            return np.nan, np.nan

        mean_value = float(values.mean())
        std_value = float(values.std(ddof=1)) if len(values) > 1 else 0.0

        return mean_value, std_value

    r2_mean, r2_std = _mean_std("R2 OOB")
    rmse_mean, rmse_std = _mean_std("RMSE OOB")
    mae_mean, mae_std = _mean_std("MAE OOB")
    mape_mean, mape_std = _mean_std("MAPE OOB, %")
    rmse_ok_values = pd.to_numeric(ok_table.get("RMSE OOB", pd.Series(dtype=float)), errors="coerce").dropna()
    rmse_median = float(rmse_ok_values.median()) if not rmse_ok_values.empty else np.nan
    rmse_p95 = float(rmse_ok_values.quantile(0.95)) if not rmse_ok_values.empty else np.nan
    rmse_p95_increase = (
        float(rmse_p95 - rmse_median)
        if np.isfinite(rmse_p95) and np.isfinite(rmse_median)
        else np.nan
    )
    target_sd = float(np.nanstd(y, ddof=1)) if len(y) > 1 else np.nan
    rmse_p95_increase_target_sd_fraction = (
        float(rmse_p95_increase / target_sd)
        if np.isfinite(rmse_p95_increase) and np.isfinite(target_sd) and target_sd != 0
        else np.nan
    )
    rmse_p95_to_median_ratio = (
        float(rmse_p95 / rmse_median)
        if np.isfinite(rmse_p95) and np.isfinite(rmse_median) and rmse_median != 0
        else np.nan
    )

    summary = {
        "model_name": model_name,
        "n_iterations_requested": int(n_iterations),
        "n_iterations_successful": int(len(ok_table)),
        "n_iterations_skipped_or_failed": int(skipped_iterations),
        "sample_fraction": float(sample_fraction),
        "bootstrap_train_size": int(boot_size),
        "r2_oob_mean": r2_mean,
        "r2_oob_std": r2_std,
        "rmse_oob_mean": rmse_mean,
        "rmse_oob_std": rmse_std,
        "mae_oob_mean": mae_mean,
        "mae_oob_std": mae_std,
        "mape_oob_mean": mape_mean,
        "mape_oob_std": mape_std,
        "target_sd": target_sd,
        "rmse_oob_median": rmse_median,
        "rmse_oob_p95": rmse_p95,
        "rmse_p95_to_median_ratio": rmse_p95_to_median_ratio,
        "rmse_p95_increase": rmse_p95_increase,
        "rmse_p95_increase_target_sd_fraction": rmse_p95_increase_target_sd_fraction,
    }

    summary_table = pd.DataFrame([
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_model'), t('bootstrap.summary_value'): model_name},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_iterations_requested'), t('bootstrap.summary_value'): int(n_iterations)},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_successful'), t('bootstrap.summary_value'): int(len(ok_table))},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_skipped'), t('bootstrap.summary_value'): int(skipped_iterations)},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_sample_fraction'), t('bootstrap.summary_value'): float(sample_fraction)},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_train_size'), t('bootstrap.summary_value'): int(boot_size)},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_r2_mean'), t('bootstrap.summary_value'): r2_mean},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_r2_std'), t('bootstrap.summary_value'): r2_std},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_rmse_mean'), t('bootstrap.summary_value'): rmse_mean},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_rmse_std'), t('bootstrap.summary_value'): rmse_std},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_mae_mean'), t('bootstrap.summary_value'): mae_mean},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_mae_std'), t('bootstrap.summary_value'): mae_std},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_mape_mean'), t('bootstrap.summary_value'): mape_mean},
        {t('bootstrap.summary_prompt'): t('bootstrap.summary_mape_std'), t('bootstrap.summary_value'): mape_std},
        {t('bootstrap.summary_prompt'): "Target SD", t('bootstrap.summary_value'): target_sd},
        {t('bootstrap.summary_prompt'): "RMSE OOB median", t('bootstrap.summary_value'): rmse_median},
        {t('bootstrap.summary_prompt'): "RMSE OOB P95", t('bootstrap.summary_value'): rmse_p95},
        {t('bootstrap.summary_prompt'): "RMSE P95 / median", t('bootstrap.summary_value'): rmse_p95_to_median_ratio},
        {t('bootstrap.summary_prompt'): "RMSE P95 increase / target SD", t('bootstrap.summary_value'): rmse_p95_increase_target_sd_fraction},
    ])

    return {
        "summary": summary,
        "summary_table": summary_table,
        "iterations_table": iterations_table,
        "failed_iterations_table": failed_iterations_table,
        "oob_predictions_table": oob_predictions_table,
    }

def qspr_y_randomization_test(
    X,
    y,
    model_name,
    valid_indices,
    smiles,
    params=None,
    method="K-Fold",
    n_permutations=100,
    k=5,
    random_state=42,
    scale=True,
    progress_callback=None,
    selector_config=None
):
    """
    Y-randomization / permutation test для QSPR-модели.

    Идея:
    - сначала считаем исходный Q² модели на настоящем y;
    - затем много раз перемешиваем y;
    - каждый раз заново обучаем модель и считаем CV Q²;
    - если случайные Q² редко достигают исходного Q², модель неслучайна.

    p-value:
    (число перестановок с Q²_perm >= Q²_original + 1) / (N + 1)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    valid_indices = list(valid_indices)
    smiles = list(smiles)

    if params is None:
        params = {}

    method = str(method).strip()
    method_code = method.lower().replace("_", "-")
    if method_code in {"loo", "leave-one-out", "leave one out"}:
        method = "LOO"
    else:
        method = "K-Fold"
    n_permutations = int(n_permutations)
    n_permutations = max(1, n_permutations)

    rng = np.random.default_rng(int(random_state))

    if method == "LOO":
        original_result = qspr_core.qspr_loo_validation(
            X=X,
            y=y,
            model_name=model_name,
            valid_indices=valid_indices,
            smiles=smiles,
            params=params,
            scale=scale,
            selector_config=selector_config,
        )
        original_metrics = original_result.get("metrics", {})
        original_table = original_result.get("result_table", pd.DataFrame())
        validation_label = "Leave-One-Out"
    else:
        k = int(k)
        k = max(2, min(k, len(y)))

        original_result = qspr_core.qspr_kfold_validation(
            X=X,
            y=y,
            model_name=model_name,
            valid_indices=valid_indices,
            smiles=smiles,
            k=k,
            params=params,
            scale=scale,
            shuffle=True,
            random_state=int(random_state),
            selector_config=selector_config,
        )
        original_metrics = original_result.get("metrics", {})
        original_table = original_result.get("result_table", pd.DataFrame())
        validation_label = f"{k}-Fold CV"

    original_scored = int(original_metrics.get("N_used", 0))
    original_q2 = float(original_metrics.get("R2", np.nan))
    original_rmse = float(original_metrics.get("RMSE", np.nan))
    original_mae = float(original_metrics.get("MAE", np.nan))

    rows = []

    for i in range(n_permutations):
        y_perm = rng.permutation(y)
        scored_n = 0

        try:
            if method == "LOO":
                perm_result = qspr_core.qspr_loo_validation(
                    X=X,
                    y=y_perm,
                    model_name=model_name,
                    valid_indices=valid_indices,
                    smiles=smiles,
                    params=params,
                    scale=scale,
                    selector_config=selector_config,
                )
            else:
                perm_result = qspr_core.qspr_kfold_validation(
                    X=X,
                    y=y_perm,
                    model_name=model_name,
                    valid_indices=valid_indices,
                    smiles=smiles,
                    k=k,
                    params=params,
                    scale=scale,
                    shuffle=True,
                    random_state=int(random_state),
                    selector_config=selector_config,
                )

            perm_metrics = perm_result.get("metrics", {})

            q2_perm = float(perm_metrics.get("R2", np.nan))
            rmse_perm = float(perm_metrics.get("RMSE", np.nan))
            mae_perm = float(perm_metrics.get("MAE", np.nan))
            mape_perm = float(perm_metrics.get("MAPE_percent", np.nan))

            scored_n = int(perm_metrics.get("N_used", 0))
            if scored_n != len(y):
                status = "incomplete_coverage"
            elif not np.isfinite(q2_perm):
                status = "undefined_statistic"
            else:
                status = "ok"

        except Exception as e:
            q2_perm = np.nan
            rmse_perm = np.nan
            mae_perm = np.nan
            mape_perm = np.nan
            status = f"error: {e}"

        rows.append({
            t('y_randomization.permutation'): i + 1,
            t('y_randomization.q2_perm'): q2_perm,
            t('y_randomization.rmse_perm'): rmse_perm,
            t('y_randomization.mae_perm'): mae_perm,
            t('y_randomization.mape_perm_pct'): mape_perm,
            t('y_randomization.status'): status,
            "n_scored": scored_n,
            "coverage": scored_n / len(y),
        })

        if progress_callback is not None:
            progress_callback(i + 1, n_permutations)

    permutation_table = pd.DataFrame(rows)

    comparable = permutation_table[t('y_randomization.status')].eq("ok")
    q2_values = permutation_table.loc[comparable, t('y_randomization.q2_perm')]
    p_value = np.nan
    if original_scored == len(y) and len(q2_values) == n_permutations and np.isfinite(original_q2):
        p_value = float((np.sum(q2_values >= original_q2) + 1) / (n_permutations + 1))

    if len(q2_values) > 0:
        mean_q2_perm = float(q2_values.mean())
        median_q2_perm = float(q2_values.median())
        max_q2_perm = float(q2_values.max())
        min_q2_perm = float(q2_values.min())
        std_q2_perm = float(q2_values.std(ddof=1)) if len(q2_values) > 1 else 0.0
        q2_perm_ci95_low = float(q2_values.quantile(0.025))
        q2_perm_ci95_high = float(q2_values.quantile(0.975))

    else:
        mean_q2_perm = np.nan
        median_q2_perm = np.nan
        max_q2_perm = np.nan
        min_q2_perm = np.nan
        std_q2_perm = np.nan
        q2_perm_ci95_low = np.nan
        q2_perm_ci95_high = np.nan

    if np.isfinite(p_value) and np.isfinite(original_q2):
        if p_value <= 0.01 and original_q2 > mean_q2_perm:
            conclusion = t('y_randomization.conclusion_strong')
        elif p_value <= 0.05 and original_q2 > mean_q2_perm:
            conclusion = t('y_randomization.conclusion_significant')
        elif p_value <= 0.10 and original_q2 > mean_q2_perm:
            conclusion = t('y_randomization.conclusion_moderate')
        else:
            conclusion = t('y_randomization.conclusion_not_confirmed')
    else:
        conclusion = t('y_randomization.conclusion_undefined')

    summary = {
        "model_name": model_name,
        "validation_method": validation_label,
        "n_permutations": int(n_permutations),
        "original_q2": original_q2,
        "original_n_scored": original_scored,
        "original_coverage": original_scored / len(y),
        "original_rmse": original_rmse,
        "original_mae": original_mae,
        "mean_q2_permuted": mean_q2_perm,
        "median_q2_permuted": median_q2_perm,
        "max_q2_permuted": max_q2_perm,
        "min_q2_permuted": min_q2_perm,
        "std_q2_permuted": std_q2_perm,
        "q2_permuted_ci95_low": q2_perm_ci95_low,
        "q2_permuted_ci95_high": q2_perm_ci95_high,
        "p_value": p_value,
        "empirical_p_value": p_value,
        "n_permutations_successful": int(len(q2_values)),
        "n_permutations_failed": int(n_permutations - len(q2_values)),
        "conclusion": conclusion,
    }

    summary_table = pd.DataFrame([
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_model'), t('y_randomization.summary_value'): model_name},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_method'), t('y_randomization.summary_value'): validation_label},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_permutations'), t('y_randomization.summary_value'): n_permutations},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_original_q2'), t('y_randomization.summary_value'): original_q2},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_original_rmse'), t('y_randomization.summary_value'): original_rmse},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_original_mae'), t('y_randomization.summary_value'): original_mae},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_mean_q2'), t('y_randomization.summary_value'): mean_q2_perm},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_median_q2'), t('y_randomization.summary_value'): median_q2_perm},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_max_q2'), t('y_randomization.summary_value'): max_q2_perm},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_min_q2'), t('y_randomization.summary_value'): min_q2_perm},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_std_q2'), t('y_randomization.summary_value'): std_q2_perm},
        {t('y_randomization.summary_prompt'): "Permutation Q2 2.5th percentile", t('y_randomization.summary_value'): q2_perm_ci95_low},
        {t('y_randomization.summary_prompt'): "Permutation Q2 97.5th percentile", t('y_randomization.summary_value'): q2_perm_ci95_high},
        {t('y_randomization.summary_prompt'): "Successful permutations", t('y_randomization.summary_value'): int(len(q2_values))},
        {t('y_randomization.summary_prompt'): "Failed permutations", t('y_randomization.summary_value'): int(n_permutations - len(q2_values))},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_p_value'), t('y_randomization.summary_value'): p_value},
        {t('y_randomization.summary_prompt'): t('y_randomization.summary_conclusion'), t('y_randomization.summary_value'): conclusion},
    ])

    return {
        "summary": summary,
        "summary_table": summary_table,
        "permutation_table": permutation_table,
        "original_result": original_result,
        "original_table": original_table,
    }

def qspr_repeated_holdout_validation(
    X,
    y,
    model_name,
    valid_indices,
    smiles,
    target_col,
    params=None,
    n_repeats=100,
    test_size=0.2,
    random_state=42,
    scale=True,
    progress_callback=None,
    selector_config=None
):
    """
    Repeated Hold-out / Monte-Carlo cross-validation.

    Логика:
    - много раз случайно делим данные на train/test;
    - каждый раз обучаем ту же модель;
    - собираем train/test метрики;
    - считаем mean ± std для R², RMSE, MAE, MAPE.

    Это проверяет устойчивость модели к случайному разбиению выборки.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    valid_indices = list(valid_indices)
    smiles = list(smiles)

    if params is None:
        params = {}

    n_repeats = int(n_repeats)
    n_repeats = max(1, n_repeats)

    test_size = float(test_size)

    if test_size <= 0 or test_size >= 1:
        raise ValueError(t('repeated_holdout.test_size_error'))

    if len(y) < 5:
        raise ValueError(t('repeated_holdout.min_compounds'))

    repeat_rows = []
    all_train_tables = []
    all_test_tables = []

    for i in range(n_repeats):
        current_seed = int(random_state) + i

        train_n = test_n = train_scored = test_scored = 0
        try:
            res_hold = qspr_core.qspr_holdout_validation(
                X=X,
                y=y,
                model_name=model_name,
                valid_indices=valid_indices,
                smiles=smiles,
                test_size=test_size,
                random_state=current_seed,
                use_random=True,
                manual_indices=None,
                params=params,
                scale=scale,
                selector_config=selector_config,
            )

            metrics_train = res_hold.get("metrics_train", {})
            metrics_test = res_hold.get("metrics_test", {})

            train_n = len(res_hold["y_train"])
            test_n = len(res_hold["y_test"])
            train_scored = int(metrics_train.get("N_used", 0))
            test_scored = int(metrics_test.get("N_used", 0))
            if train_scored != train_n or test_scored != test_n:
                raise ValueError(f"Incomplete holdout predictions: train {train_scored}/{train_n}, test {test_scored}/{test_n}.")

            train_table_i = res_hold["train_table"].copy()
            test_table_i = res_hold["test_table"].copy()
            repeat_col = t('repeated_holdout.repeat')
            for table in (train_table_i, test_table_i):
                table.insert(0, repeat_col, i + 1)
                table.insert(1, "random_state", current_seed)

            repeat_rows.append({
                repeat_col: i + 1,
                "random_state": current_seed,
                "Train R²": metrics_train.get("R2", np.nan),
                "Train RMSE": metrics_train.get("RMSE", np.nan),
                "Train MAE": metrics_train.get("MAE", np.nan),
                "Train MAPE, %": metrics_train.get("MAPE_percent", np.nan),
                "Test R²": metrics_test.get("R2", np.nan),
                "Test RMSE": metrics_test.get("RMSE", np.nan),
                "Test MAE": metrics_test.get("MAE", np.nan),
                "Test MAPE, %": metrics_test.get("MAPE_percent", np.nan),
                "Train n": train_n,
                "Test n": test_n,
                "Train scored n": train_scored,
                "Test scored n": test_scored,
                t('repeated_holdout.status'): "ok",
            })
            all_train_tables.append(train_table_i)
            all_test_tables.append(test_table_i)

        except Exception as e:
            repeat_rows.append({
                t('repeated_holdout.repeat'): i + 1,
                "random_state": current_seed,
                "Train R²": np.nan,
                "Train RMSE": np.nan,
                "Train MAE": np.nan,
                "Train MAPE, %": np.nan,
                "Test R²": np.nan,
                "Test RMSE": np.nan,
                "Test MAE": np.nan,
                "Test MAPE, %": np.nan,
                "Train n": train_n,
                "Test n": test_n,
                "Train scored n": train_scored,
                "Test scored n": test_scored,
                t('repeated_holdout.status'): f"error: {e}",
            })

        if progress_callback is not None:
            progress_callback(i + 1, n_repeats)

    repeats_table = pd.DataFrame(repeat_rows)

    ok_table = repeats_table[repeats_table[t('repeated_holdout.status')] == "ok"].copy()

    metric_cols = [
        "Train R²",
        "Train RMSE",
        "Train MAE",
        "Train MAPE, %",
        "Test R²",
        "Test RMSE",
        "Test MAE",
        "Test MAPE, %",
    ]

    summary_rows = []

    for col in metric_cols:
        values = pd.to_numeric(ok_table[col], errors="coerce").replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if len(values) > 0:
            summary_rows.append({
                t('repeated_holdout.summary_metric'): col,
                "Mean": float(values.mean()),
                "Std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "Median": float(values.median()),
                "Min": float(values.min()),
                "Max": float(values.max()),
                "N valid": int(len(values)),
            })
        else:
            summary_rows.append({
                t('repeated_holdout.summary_metric'): col,
                "Mean": np.nan,
                "Std": np.nan,
                "Median": np.nan,
                "Min": np.nan,
                "Max": np.nan,
                "N valid": 0,
            })

    summary_table = pd.DataFrame(summary_rows)

    test_r2_values = pd.to_numeric(
        ok_table["Test R²"],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    test_rmse_values = pd.to_numeric(
        ok_table["Test RMSE"],
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(test_r2_values) > 0:
        test_r2_mean = float(test_r2_values.mean())
        test_r2_std = float(test_r2_values.std(ddof=1)) if len(test_r2_values) > 1 else 0.0
    else:
        test_r2_mean = np.nan
        test_r2_std = np.nan

    if len(test_rmse_values) > 0:
        test_rmse_mean = float(test_rmse_values.mean())
        test_rmse_std = float(test_rmse_values.std(ddof=1)) if len(test_rmse_values) > 1 else 0.0
    else:
        test_rmse_mean = np.nan
        test_rmse_std = np.nan

    if pd.notna(test_r2_mean):
        if test_r2_mean >= 0.7 and test_r2_std <= 0.15:
            conclusion = t('repeated_holdout.conclusion_stable')
        elif test_r2_mean >= 0.5 and test_r2_std <= 0.25:
            conclusion = t('repeated_holdout.conclusion_moderate')
        elif test_r2_mean >= 0.3:
            conclusion = t('repeated_holdout.conclusion_weak')
        else:
            conclusion = t('repeated_holdout.conclusion_low')
    else:
        conclusion = t('repeated_holdout.conclusion_undefined')

    if len(ok_table) == 0:
        conclusion = t('repeated_holdout.conclusion_all_failed')

    combined_train_table = (
        pd.concat(all_train_tables, ignore_index=True)
        if all_train_tables
        else pd.DataFrame()
    )

    combined_test_table = (
        pd.concat(all_test_tables, ignore_index=True)
        if all_test_tables
        else pd.DataFrame()
    )

    result = {
        "model_name": model_name,
        "target_col": target_col,
        "n_repeats": int(n_repeats),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "n_ok": int(len(ok_table)),
        "n_failed": int(n_repeats - len(ok_table)),
        "test_r2_mean": test_r2_mean,
        "test_r2_std": test_r2_std,
        "test_rmse_mean": test_rmse_mean,
        "test_rmse_std": test_rmse_std,
        "conclusion": conclusion,
        "summary_table": summary_table,
        "repeats_table": repeats_table,
        "combined_train_table": combined_train_table,
        "combined_test_table": combined_test_table,
    }

    return result

def qspr_structure_hash_for_indices(df, smiles_col, indices=None):
    digest = hashlib.sha256()
    if df is None or not isinstance(df, pd.DataFrame) or smiles_col not in df.columns:
        return ""
    if indices is None:
        values = df[smiles_col].astype(str).fillna("").tolist()
    else:
        values = df.iloc[list(indices)][smiles_col].astype(str).fillna("").tolist()
    digest.update(f"rows={len(values)}\n".encode("utf-8"))
    for value in values:
        digest.update(str(value).encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


def qspr_descriptor_column_metadata(desc_names, source_label, structure_hash="", calculation_version=""):
    return pd.DataFrame([
        {
            "descriptor": str(name),
            "source": str(source_label),
            "structure_hash": str(structure_hash),
            "calculation_version": str(calculation_version),
        }
        for name in list(desc_names or [])
    ])


def validate_descriptor_bundle(bundle):
    if not isinstance(bundle, dict):
        raise ValueError("Descriptor bundle must be a dictionary.")

    required = ["df_desc", "X_all", "y_all", "valid_indices", "desc_names"]
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError("Descriptor bundle is missing keys: " + ", ".join(missing))

    df_desc = bundle["df_desc"]
    X_all = np.asarray(bundle["X_all"])
    y_all = np.asarray(bundle["y_all"])
    valid_indices = list(bundle["valid_indices"])
    desc_names = [str(name) for name in list(bundle["desc_names"])]

    if not isinstance(df_desc, pd.DataFrame):
        raise ValueError("Descriptor bundle df_desc must be a DataFrame.")
    if X_all.ndim != 2:
        raise ValueError("Descriptor matrix X_all must be two-dimensional.")
    if y_all.ndim != 1:
        raise ValueError("Descriptor bundle expects a one-dimensional target.")
    if len(df_desc) != X_all.shape[0]:
        raise ValueError("Descriptor bundle mismatch: len(df_desc) != len(X_all).")
    if X_all.shape[0] != len(y_all):
        raise ValueError("Descriptor bundle mismatch: len(X_all) != len(y_all).")
    if len(y_all) != len(valid_indices):
        raise ValueError("Descriptor bundle mismatch: len(y_all) != len(valid_indices).")
    if X_all.shape[1] != len(desc_names):
        raise ValueError("Descriptor bundle mismatch: X_all.shape[1] != len(desc_names).")
    if [str(col) for col in df_desc.columns] != desc_names:
        raise ValueError("Descriptor bundle mismatch: df_desc columns do not match desc_names.")

    positions = bundle.get("row_positions", valid_indices)
    identity = pd.DataFrame({"row_index": valid_indices, "row_position": positions})
    _qspr_descriptor_table_row_positions(identity, "Descriptor bundle")
    if not df_desc.columns.is_unique:
        raise ValueError("Descriptor bundle contains duplicate descriptor names.")
    if not np.array_equal(df_desc.to_numpy(dtype=float), X_all.astype(float), equal_nan=True):
        raise ValueError("Descriptor bundle mismatch: df_desc values differ from X_all.")

    return {
        "df_desc": df_desc.copy(),
        "X_all": np.array(X_all, copy=True),
        "y_all": np.array(y_all, copy=True),
        "valid_indices": valid_indices,
        "desc_names": desc_names,
        "row_positions": list(bundle.get("row_positions", valid_indices)),
        "source_indices": list(bundle.get("source_indices", [])),
        "record_ids": list(bundle.get("record_ids", [])),
    }


def invalidate_descriptor_state():
    reset_analysis_nodes(st.session_state, "descriptors", SESSION_DEFAULTS)
    st.session_state.desc_calculated = False
    st.session_state.validation_done = False
    st.session_state.trained_models = {}
    st.session_state.holdout_results_dict = {}
    st.session_state.kfold_results_dict = {}
    st.session_state.loo_results_dict = {}
    st.session_state.repeated_holdout_results_dict = {}
    st.session_state.montecarlo_results_dict = {}
    st.session_state.y_randomization_results_dict = {}
    st.session_state.bootstrap_results_dict = {}
    st.session_state.ad_info = None
    st.session_state.ext_validation_result = None
    st.session_state.ext_validation_results_dict = {}
    st.session_state.auto_tuning_result = None
    st.session_state.descriptor_selection_preview = None
    st.session_state.model_comparison_df = None
    st.session_state.best_model_from_comparison = None
    st.session_state.pending_selected_model = None
    st.session_state.model_used_descriptor_names = []
    st.session_state.model_used_descriptor_model_name = ""
    st.session_state.report_full_history = []
    st.session_state.report_full_current_index = 0
    st.session_state.prediction_uncertainty_results = None
    st.session_state.prediction_uncertainty_table = None
    st.session_state.consensus_df = None
    st.session_state.consensus_result = None
    st.session_state.consensus_prediction_table = None
    st.session_state.consensus_models = []
    st.session_state.final_analysis_choice = None
    st.session_state.model_comparison_errors_df = None
    st.session_state.auto_model_comparison_df = None
    st.session_state.auto_model_comparison_table = None
    st.session_state.true_model_comparison_df = None
    st.session_state.yrandom_best_model_result = None
    st.session_state.yrandom_best_model_name = None
    st.session_state.yrandom_results_dict = {}
    st.session_state.descriptor_coverage_df = None
    st.session_state.descriptor_coverage_summary_df = None


DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR = "CALCULATED_MOLECULAR"
DESCRIPTOR_SOURCE_UPLOADED = "UPLOADED"
DESCRIPTOR_SOURCE_SPECTRAL = "SPECTRAL"
DESCRIPTOR_SOURCE_COMBINED = "COMBINED"
DESCRIPTOR_SOURCE_CACHED = "CACHED"


def descriptor_source_type(source_label):
    source = str(source_label or "").strip().lower()
    if source in {"molecular_calculated", "molecular_only", "calculated_molecular"}:
        return DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR
    if source in {"custom_descriptors", "uploaded", "uploaded_descriptors"}:
        return DESCRIPTOR_SOURCE_UPLOADED
    if "spectral" in source and ("molecular" in source or "combined" in source):
        return DESCRIPTOR_SOURCE_COMBINED
    if "spectral" in source:
        return DESCRIPTOR_SOURCE_SPECTRAL
    if "cached" in source or "cache" in source:
        return DESCRIPTOR_SOURCE_CACHED
    return DESCRIPTOR_SOURCE_UPLOADED


def descriptor_source_code(source_label):
    return str(source_label or "molecular_calculated").strip() or "molecular_calculated"


def store_descriptor_bundle(bundle, source_label):
    prepared_bundle = validate_descriptor_bundle(bundle)
    source_code = descriptor_source_code(source_label)
    source_type = descriptor_source_type(source_code)
    structure_hash = qspr_structure_hash_for_indices(
        st.session_state.get("data"),
        st.session_state.get("smiles_col", "SMILES"),
        prepared_bundle["valid_indices"],
    )
    descriptor_column_metadata = qspr_descriptor_column_metadata(
        prepared_bundle["desc_names"],
        source_label="uploaded" if source_code == "custom_descriptors" else source_code,
        structure_hash=structure_hash,
        calculation_version=ALGORITHM_VERSIONS["descriptor_matrix"],
    )
    invalidate_descriptor_state()
    """Единая запись дескрипторов в session_state."""
    st.session_state.X_all = prepared_bundle["X_all"]
    st.session_state.y_all = prepared_bundle["y_all"]
    st.session_state.valid_indices = prepared_bundle["valid_indices"]
    st.session_state.desc_names = prepared_bundle["desc_names"]
    st.session_state.df_desc = prepared_bundle["df_desc"]

    st.session_state.desc_calculated = True
    st.session_state.custom_descriptors_used = source_type != DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR
    st.session_state.custom_descriptor_source = source_code
    st.session_state.descriptor_source_code = source_code
    st.session_state.descriptor_source_label = str(
        bundle.get("report", {}).get("descriptor_source_label", source_code)
    )
    st.session_state.descriptor_source_type = source_type
    st.session_state.descriptor_column_metadata = descriptor_column_metadata
    st.session_state.descriptor_bundle = {
        **prepared_bundle,
        "source": source_code,
        "source_code": source_code,
        "source_label": st.session_state.descriptor_source_label,
        "source_type": source_type,
        "structure_hash": structure_hash,
        "algorithm_version": ALGORITHM_VERSIONS["descriptor_matrix"],
    }

    st.session_state.validation_done = False
    st.session_state.holdout_results_dict = {}
    st.session_state.kfold_results_dict = {}
    st.session_state.loo_results_dict = {}
    st.session_state.trained_models = {}
    st.session_state.ext_validation_result = None
    st.session_state.ext_validation_results_dict = {}
    update_analysis_bundle(
        st.session_state,
        "descriptors",
        {
            "ready": True,
            "source": source_code,
            "source_code": source_code,
            "source_label": st.session_state.descriptor_source_label,
            "source_type": source_type,
            "n_rows": int(prepared_bundle["X_all"].shape[0]),
            "n_descriptors": int(len(prepared_bundle["desc_names"])),
            "row_positions": list(prepared_bundle["row_positions"]),
            "source_indices": list(prepared_bundle["source_indices"]),
            "record_ids": list(prepared_bundle["record_ids"]),
            "descriptor_names": list(prepared_bundle["desc_names"]),
            "descriptor_column_metadata": descriptor_column_metadata.to_dict("records"),
            "algorithm_version": ALGORITHM_VERSIONS["descriptor_matrix"],
        },
    )

def qspr_calculate_leverage_ad(X_train, X_query=None, desc_names=None):
    """Compatibility wrapper around the shared AD implementation."""
    return applicability_domain_core.qspr_calculate_leverage_ad(
        X_train=X_train,
        X_query=X_query,
        desc_names=desc_names,
    )


def descriptor_source_message():
    source = st.session_state.get("custom_descriptor_source", "molecular_calculated")
    n_desc = len(st.session_state.get("desc_names", []))
    n_obj = len(st.session_state.get("y_all", [])) if st.session_state.get("y_all") is not None else 0

    if source == "spectral_only":
        st.info(t('desc_source.spectral_only', n_desc=n_desc, n_obj=n_obj))
    elif source == "molecular_plus_spectral":
        st.info(t('desc_source.molecular_plus_spectral', n_desc=n_desc, n_obj=n_obj))
    elif source == "molecular_only":
        st.info(t('desc_source.molecular_only', n_desc=n_desc, n_obj=n_obj))
    elif source == "xtb_quantum_descriptors":
        st.info(t('desc_source.xtb_quantum', n_desc=n_desc, n_obj=n_obj))
    elif source == "molecular_plus_xtb":
        st.info(t('desc_source.molecular_plus_xtb', n_desc=n_desc, n_obj=n_obj))
    elif source == "molecular_xtb_plus_spectral":
        st.info(t('desc_source.molecular_xtb_spectral', n_desc=n_desc, n_obj=n_obj))
    elif source == "morfeus_3d_descriptors":
        st.info(t('desc_source.morfeus_3d', n_desc=n_desc, n_obj=n_obj))
    elif "morfeus" in str(source):
        st.info(t('desc_source.morfeus_combined', n_desc=n_desc, n_obj=n_obj))
    elif source == "custom_descriptors":
        st.info(t('desc_source.custom', n_desc=n_desc, n_obj=n_obj))
    else:
        st.info(t('desc_source.default', n_desc=n_desc, n_obj=n_obj))

def qspr_guess_descriptor_source(desc_name):
    """
    Грубо определяет источник дескриптора по имени.
    """
    name = str(desc_name)

    if name.startswith("xtb_"):
        return "xTB"

    if name.startswith("morfeus_"):
        return "morfeus"

    if name.startswith("SPEC_") or name.startswith("spectral_"):
        return "Spectra"

    if name.startswith("IR_") or name.startswith("Mass_"):
        return "Spectra"

    if name.startswith("MACCS") or name.startswith("PubchemFP") or name.startswith("SubFP"):
        return "PaDEL"

    return "Molecular"


def qspr_make_descriptor_meaning_table(desc_names, status_label=""):
    """
    Делает таблицу:
    дескриптор -> расшифровка -> источник -> статус.
    Использует descriptor_meanings.json через qspr_load_descriptor_meanings().
    """
    desc_names = list(desc_names or [])

    meanings = qspr_core.qspr_load_descriptor_meanings()

    rows = []

    for i, desc_name in enumerate(desc_names, start=1):
        desc_str = str(desc_name)

        rows.append({
            "№": i,
            t('desc_meaning_table.col_descriptor'): desc_str,
            t('desc_meaning_table.col_meaning'): meanings.get(desc_str, t('desc_meaning_table.no_meaning')),
            t('desc_meaning_table.col_source'): structural_filter_core.qspr_guess_descriptor_source(desc_str),
            t('desc_meaning_table.col_status'): status_label,
        })

    return pd.DataFrame(rows)


def qspr_show_descriptor_meaning_table(
    desc_names,
    title=t('desc_meaning_table.default_title'),
    status_label="",
    expanded=False,
    key_prefix="descriptor_meanings"
):
    """
    Показывает таблицу расшифровки дескрипторов и кнопку скачивания CSV.
    """
    desc_names = list(desc_names or [])

    if not desc_names:
        return

    meaning_df = structural_filter_core.qspr_make_descriptor_meaning_table(
        desc_names=desc_names,
        status_label=status_label
    )

    with st.expander(title, expanded=expanded):
        st.caption(t('desc_meaning_table.caption'))

        st.dataframe(
            meaning_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            t('desc_meaning_table.download_button'),
            meaning_df.to_csv(index=False).encode("utf-8-sig"),
            f"{key_prefix}.csv",
            "text/csv",
            key=f"download_{key_prefix}"
        )

# ------------------------------------------------------------------
# Data bank


def _data_bank_last_non_empty(series):
    valid = series.dropna()
    if valid.empty:
        return np.nan
    valid_text = valid.astype(str).map(str.strip)
    valid = valid.loc[valid_text != ""]
    if valid.empty:
        return np.nan
    return valid.iloc[-1]


def _data_bank_first_non_empty(series):
    valid = series.dropna()
    if valid.empty:
        return np.nan
    valid_text = valid.astype(str).map(str.strip)
    valid = valid.loc[valid_text != ""]
    if valid.empty:
        return np.nan
    return valid.iloc[0]


def _data_bank_mean_or_last(series):
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if not numeric.empty:
        return float(numeric.mean())
    return _data_bank_last_non_empty(series)


def _data_bank_collapse_duplicate_smiles(df, policy=DATA_BANK_DUPLICATE_POLICY_DEFAULT):
    if df is None or df.empty or "SMILES" not in df.columns:
        return df
    df = df.copy()
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    df = df[df["SMILES"] != ""]
    if not bool(df["SMILES"].duplicated(keep=False).any()):
        return df
    if policy == "keep_existing":
        reducer = _data_bank_first_non_empty
    elif policy == "average_numeric":
        reducer = _data_bank_mean_or_last
    else:
        reducer = _data_bank_last_non_empty
    return (
        df
        .groupby("SMILES", sort=False, as_index=False)
        .agg(reducer)
    )


def load_data_bank():
    if os.path.exists(DATA_BANK_FILE):
        df = pd.read_csv(DATA_BANK_FILE)

        if "SMILES" not in df.columns:
            df["SMILES"] = ""

        df = _data_bank_collapse_duplicate_smiles(
            df,
            policy=DATA_BANK_DUPLICATE_POLICY_DEFAULT,
        )
        return df

    return pd.DataFrame(columns=["SMILES"])


def save_data_bank(df):
    lock_path = f"{DATA_BANK_FILE}.lock"
    temp_path = f"{DATA_BANK_FILE}.{os.getpid()}.tmp"
    lock_fd = None
    deadline = time.time() + 10.0
    try:
        while True:
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(lock_fd, str(os.getpid()).encode("ascii", errors="ignore"))
                break
            except FileExistsError:
                if time.time() >= deadline:
                    raise TimeoutError(f"Data bank is locked by another process: {lock_path}")
                time.sleep(0.1)

        df.to_csv(temp_path, index=False)
        os.replace(temp_path, DATA_BANK_FILE)
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        if lock_fd is not None and os.path.exists(lock_path):
            try:
                os.remove(lock_path)
            except OSError:
                pass
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
    st.success(t('data_bank.saved', file=DATA_BANK_FILE))


def manage_data_bank():
    st.subheader(t('data_bank.header'))
    st.markdown(t('data_bank.description'))

    bank_df = load_data_bank()

    col1, col2 = st.columns([3, 1])

    with col1:
        props = [c for c in bank_df.columns if c != "SMILES"]
        st.write(t('data_bank.current', n=len(bank_df), props=', '.join(props) or t('data_bank.none')))

    with col2:
        if st.button(t('data_bank.refresh_button')):
            st.rerun()

    policy_labels = {
        "overwrite_new": t("data_bank.policy_overwrite_new"),
        "keep_existing": t("data_bank.policy_keep_existing"),
        "average_numeric": t("data_bank.policy_average_numeric"),
    }
    duplicate_policy_label = st.selectbox(
        t("data_bank.duplicate_policy_label"),
        list(policy_labels.values()),
        index=0,
        key="data_bank_duplicate_policy_label",
    )
    duplicate_policy = {
        value: key for key, value in policy_labels.items()
    }.get(duplicate_policy_label, DATA_BANK_DUPLICATE_POLICY_DEFAULT)
    st.caption(t("data_bank.active_duplicate_policy", policy=duplicate_policy))

    uploaded_bank = st.file_uploader(
        t('data_bank.upload_prompt'),
        type=["csv"],
        key="bank_upload"
    )

    if uploaded_bank is not None:
        new_data = pd.read_csv(uploaded_bank)
        new_data.columns = new_data.columns.str.strip()

        if "SMILES" not in new_data.columns:
            st.error(t('data_bank.no_smiles_column'))
        else:
            new_data["SMILES"] = new_data["SMILES"].astype(str).str.strip()
            new_data = new_data[new_data["SMILES"] != ""]
            exact_duplicate_count = int(new_data.duplicated(keep="first").sum())
            if exact_duplicate_count:
                st.info(t("data_bank.exact_duplicate_rows", count=exact_duplicate_count))

            duplicate_smiles_mask = new_data["SMILES"].duplicated(keep=False)
            if bool(duplicate_smiles_mask.any()):
                duplicate_report_rows = []
                for smiles_value, group in new_data.loc[duplicate_smiles_mask].groupby("SMILES", sort=False):
                    conflict_cols = []
                    repeated_cols = []
                    for col in [c for c in group.columns if c != "SMILES"]:
                        non_empty = (
                            group[col]
                            .dropna()
                            .astype(str)
                            .map(str.strip)
                        )
                        non_empty = non_empty[non_empty != ""]
                        unique_values = sorted(set(non_empty.tolist()))
                        if len(unique_values) > 1:
                            conflict_cols.append(col)
                        elif len(non_empty) > 1:
                            repeated_cols.append(col)
                    duplicate_report_rows.append({
                        "SMILES": smiles_value,
                        "rows": int(len(group)),
                        "conflicting_columns": ", ".join(conflict_cols),
                        "repeated_measurement_columns": ", ".join(repeated_cols),
                    })
                st.warning(
                    "Repeated SMILES were found in the uploaded bank file. "
                    f"The bank stores one row per SMILES; policy applied: {duplicate_policy}."
                )
                st.dataframe(pd.DataFrame(duplicate_report_rows), width="stretch", hide_index=True)
                new_data = _data_bank_collapse_duplicate_smiles(new_data, policy=duplicate_policy)

            bank_df_idx = bank_df.set_index("SMILES")
            new_data_idx = new_data.set_index("SMILES")
            all_smiles = bank_df_idx.index.union(new_data_idx.index)
            bank_df_idx = bank_df_idx.reindex(all_smiles)

            for col in new_data_idx.columns:
                if col in bank_df_idx.columns:
                    common_idx = bank_df_idx.index.intersection(new_data_idx.index)
                    if duplicate_policy == "keep_existing":
                        existing = bank_df_idx.loc[common_idx, col]
                        incoming = new_data_idx.loc[common_idx, col]
                        missing_existing = existing.isna() | (existing.astype(str).str.strip() == "")
                        bank_df_idx.loc[common_idx[missing_existing], col] = incoming.loc[missing_existing]
                    elif duplicate_policy == "average_numeric":
                        existing_numeric = pd.to_numeric(bank_df_idx.loc[common_idx, col], errors="coerce")
                        incoming_numeric = pd.to_numeric(new_data_idx.loc[common_idx, col], errors="coerce")
                        both_numeric = existing_numeric.notna() & incoming_numeric.notna()
                        averaged = (existing_numeric.loc[both_numeric] + incoming_numeric.loc[both_numeric]) / 2.0
                        bank_df_idx.loc[common_idx[both_numeric], col] = averaged
                        non_numeric = ~both_numeric
                        bank_df_idx.loc[common_idx[non_numeric], col] = new_data_idx.loc[common_idx[non_numeric], col]
                    else:
                        bank_df_idx.loc[common_idx, col] = new_data_idx.loc[common_idx, col]
                else:
                    bank_df_idx[col] = new_data_idx[col]

            bank_df_idx.reset_index(inplace=True)
            bank_df_idx = _data_bank_collapse_duplicate_smiles(bank_df_idx, policy=duplicate_policy)
            save_data_bank(bank_df_idx)
            st.success(t('data_bank.updated_success'))
            st.rerun()

    if st.checkbox(t('data_bank.show_content_checkbox')):
        st.dataframe(bank_df.reset_index(drop=True), width="stretch")
        csv_bank = qspr_core.qspr_csv_download_bytes(bank_df)
        st.download_button(t('data_bank.download_button'), csv_bank, "data_bank.csv", "text/csv")

    return bank_df


# ------------------------------------------------------------------
# SAOD UI table helpers


def saod2_ru_table(df):
    if df is None or df.empty:
        return df

    # Historical result bundles used an overbroad reason label. Its code
    # indicates insufficient numerical-series support, not absence of peers.
    if "reason" in df.columns:
        df = df.copy()
        df["reason"] = df["reason"].replace(
            "нет структурных аналогов", "нет подходящей опоры для численной проверки"
        )

    rename_map = {
        "compound_id": t('saod2_ru.compound_id'),
        "name": t('saod2_ru.name'),
        "input_smiles": t('saod2_ru.input_smiles'),
        "canonical_smiles": t('saod2_ru.canonical_smiles'),
        "inchikey": "InChIKey",
        "structure_status": t('saod2_ru.structure_status'),
        "valid_structure": t('saod2_ru.valid_structure'),
        "molecular_formula": t('saod2_ru.molecular_formula'),
        "molecular_weight": t('saod2_ru.molecular_weight'),
        "carbon_count": t('saod2_ru.carbon_count'),
        "atom_count": t('saod2_ru.atom_count'),
        "ring_count": t('saod2_ru.ring_count'),
        "is_hydrocarbon": t('saod2_ru.is_hydrocarbon'),
        "is_acyclic": t('saod2_ru.is_acyclic'),
        "is_saturated": t('saod2_ru.is_saturated'),
        "is_acyclic_alkane": t('saod2_ru.is_acyclic_alkane'),
        "exact_pattern": t('saod2_ru.exact_pattern'),
        "substituent_summary": t('saod2_ru.substituent_summary'),
        "longest_carbon_chain": t('saod2_ru.longest_carbon_chain'),
        "branch_count": t('saod2_ru.branch_count'),
        "branching_index": t('saod2_ru.branching_index'),
        "property_value": t('saod2_ru.property_value'),
        "duplicate_structure": t('saod2_ru.duplicate_structure'),
        "duplicate_conflict": t('saod2_ru.duplicate_conflict'),
        "series_size": t('saod2_ru.series_size'),
        "formula_group_size": t('saod2_ru.formula_group_size'),
        "raw_edges_total": t('saod2_ru.raw_edges_total'),
        "trusted_edges_total": t('saod2_ru.trusted_edges_total'),
        "broken_trusted_edges": t('saod2_ru.broken_trusted_edges'),
        "has_same_pattern_neighbors": t('saod2_ru.has_same_pattern_neighbors'),
        "has_formula_isomers": t('saod2_ru.has_formula_isomers'),
        "has_positional_analogs": t('saod2_ru.has_positional_analogs'),
        "series_checkability": t('saod2_ru.series_checkability'),
        "formula_checkability": t('saod2_ru.formula_checkability'),
        "network_checkability": t('saod2_ru.network_checkability'),
        "overall_checkability": t('saod2_ru.overall_checkability'),
        "checkability_score": t('saod2_ru.checkability_score'),
        "checkability_level": t('saod2_ru.checkability_level'),
        "dataset_noise_risk": t('saod2_ru.dataset_noise_risk'),
        "checkability_comment": t('saod2_ru.checkability_comment'),
        "checkability_recommendation": t('saod2_ru.checkability_recommendation'),
        "edge_label": t('saod2_ru.edge_label'),
        "formula": t('saod2_ru.formula'),
        "pattern_a": t('saod2_ru.pattern_a'),
        "pattern_b": t('saod2_ru.pattern_b'),
        "family_a": t('saod2_ru.family_a'),
        "family_b": t('saod2_ru.family_b'),
        "compound_a_id": t('saod2_ru.compound_a_id'),
        "compound_b_id": t('saod2_ru.compound_b_id'),
        "name_a": t('saod2_ru.name_a'),
        "name_b": t('saod2_ru.name_b'),
        "smiles_a": "SMILES A",
        "smiles_b": "SMILES B",
        "value_a": t('saod2_ru.value_a'),
        "value_b": t('saod2_ru.value_b'),
        "delta_a_minus_b": "Δ = A − B",
        "structural_class_labels": "Структурные классы и группы",
        "chemical_class": "Класс численного ряда",
        "expected_delta": t('saod2_ru.expected_delta'),
        "delta_residual": t('saod2_ru.delta_residual'),
        "delta_change_to_previous": t('saod2_ru.delta_change_to_previous'),
        "delta_change_observation": t('saod2_ru.delta_change_observation'),
        "residual_score": t('saod2_ru.residual_score'),
        "change_score": t('saod2_ru.change_score'),
        "combined_edge_score": t('saod2_ru.combined_edge_score'),
        "edge_level": t('saod2_ru.edge_level'),
        "main_direction": t('saod2_ru.main_direction'),
        "sign_break": t('saod2_ru.sign_break'),
        "edge_status": t('saod2_ru.edge_status'),
        "n_points": t('saod2_ru.n_points'),
        "carbon_range": t('saod2_ru.carbon_range'),
        "mean_delta": t('saod2_ru.mean_delta'),
        "median_delta": t('saod2_ru.median_delta'),
        "sign_consistency": t('saod2_ru.sign_consistency'),
        "trend_slope": t('saod2_ru.trend_slope'),
        "trend_method": t('saod2_ru.trend_method'),
        "max_edge_score": t('saod2_ru.max_edge_score'),
        "break_count": t('saod2_ru.break_count'),
        "sign_break_count": t('saod2_ru.sign_break_count'),
        "rule_status": t('saod2_ru.rule_status'),
        "can_be_used_for_checking": t('saod2_ru.can_be_used_for_checking'),
        "broken_formulas": t('saod2_ru.broken_formulas'),
        "formula_examples": t('saod2_ru.formula_examples'),
        "property_value_example": t('saod2_ru.property_value_example'),
        "edges_total": t('saod2_ru.edges_total'),
        "edges_broken": t('saod2_ru.edges_broken'),
        "broken_fraction": t('saod2_ru.broken_fraction'),
        "broken_edge_labels": t('saod2_ru.broken_edge_labels'),
        "final_status": t('saod2_ru.final_status'),
        "human_observation": t('saod2_ru.human_observation'),
        "previous_formula": t('saod2_ru.previous_formula'),
        "previous_delta": t('saod2_ru.previous_delta'),
        "delta_delta_to_previous_recalculated": t('saod2_ru.delta_delta_to_previous_recalculated'),
        "mean_delta_within_formula": t('saod2_ru.mean_delta_within_formula'),
        "min_delta_within_formula": t('saod2_ru.min_delta_within_formula'),
        "max_delta_within_formula": t('saod2_ru.max_delta_within_formula'),
        "delta_spread_within_formula": t('saod2_ru.delta_spread_within_formula'),
        "n_raw_comparisons": t('saod2_ru.n_raw_comparisons'),
        "ambiguity_note": t('saod2_ru.ambiguity_note'),
        "metric": "Код",
        "label": "Показатель",
        "value": "Значение",
        "status_label": "Статус",
        "reason": "Причина",
        "count": "Количество",
    }

    from modules.saod_delta_labels import core_delta_labels
    rename_map.update(core_delta_labels(df.columns))
    return df.rename(columns=rename_map)


def saod2_show_table(df, height=None):
    if df is None or df.empty:
        st.info(t('saod2_show_table.empty'))
        return

    display_df = saod2_ru_table(df).copy()

    for bad_col in ["index", "level_0"]:
        if bad_col in display_df.columns:
            display_df = display_df.drop(columns=[bad_col])

    if "№" not in display_df.columns:
        display_df.insert(0, "№", range(1, len(display_df) + 1))

    styled = (
        display_df
        .style
        .set_properties(**{"text-align": "center"})
        .set_table_styles([
            {"selector": "th", "props": [("text-align", "center")]},
            {"selector": "td", "props": [("text-align", "center")]},
        ])
    )

    try:
        styled = styled.hide(axis="index")
    except Exception:
        pass

    if height is None:
        st.dataframe(styled, width="stretch")
    else:
        st.dataframe(styled, width="stretch", height=height)

def saod2_make_review_dataset(original_df, processed, checkability, suspicion):
    """
    Формирует главный SAOD-файл для ручной проверки:
    все вещества исходного файла + статусы SAOD + колонки для решения.
    """
    review = original_df.copy().reset_index(drop=True)
    review["SAOD_row_id"] = range(len(review))

    proc = processed.copy().reset_index(drop=True)

    useful_processed_cols = [
        "canonical_smiles",
        "inchikey",
        "structure_status",
        "valid_structure",
        "molecular_formula",
        "carbon_count",
        "is_acyclic_alkane",
        "exact_pattern",
        "property_value",
        "duplicate_structure",
        "duplicate_conflict",
    ]

    useful_processed_cols = [
        c for c in useful_processed_cols
        if c in proc.columns
    ]

    proc_small = proc[useful_processed_cols].copy()
    if "_saod_source_position" in proc.columns:
        positions = proc["_saod_source_position"]
        if not positions.is_unique or not positions.isin(range(len(review))).all():
            raise ValueError("Invalid SAOD source row positions")
        proc_small["SAOD_row_id"] = positions.astype(int)
    elif "row_index" in proc.columns and original_df.index.is_unique and proc["row_index"].is_unique and proc["row_index"].isin(original_df.index).all():
        proc_small["SAOD_row_id"] = pd.Index(original_df.index).get_indexer(proc["row_index"])
    elif "canonical_smiles" in proc and proc["canonical_smiles"].is_unique:
        candidates = [col for col in original_df.columns
                      if original_df[col].astype(str).tolist() == proc["canonical_smiles"].astype(str).tolist()]
        if candidates:
            proc_small["SAOD_row_id"] = range(len(proc_small))
        else:
            matches = [col for col in original_df.columns
                       if original_df[col].is_unique and set(original_df[col].astype(str)) == set(proc["canonical_smiles"].astype(str))]
            if len(matches) != 1:
                raise ValueError("SAOD processed rows require an unambiguous source identity")
            positions = pd.Index(original_df[matches[0]].astype(str)).get_indexer(proc["canonical_smiles"].astype(str))
            proc_small["SAOD_row_id"] = positions
    elif len(proc_small) == len(review):
        proc_small["SAOD_row_id"] = range(len(proc_small))
    else:
        raise ValueError("SAOD processed rows require an unambiguous source identity")

    proc = proc.assign(SAOD_row_id=proc_small["SAOD_row_id"].values)
    review = review.merge(
        proc_small,
        on="SAOD_row_id",
        how="left",
        suffixes=("", "_saod")
    )

    if checkability is not None and not checkability.empty:
        chk = checkability.copy()

        chk_cols = [
            "canonical_smiles",
            "overall_checkability",
            "checkability_score",
            "checkability_level",
            "dataset_noise_risk",
            "checkability_comment",
            "checkability_recommendation",
        ]

        chk_cols = [c for c in chk_cols if c in chk.columns]

        join_key = next((key for key in ("record_id", "compound_id", "canonical_smiles")
                         if key in chk.columns and key in proc.columns
                         and chk[key].is_unique and proc[key].is_unique), None)
        if join_key:
            lookup = chk.set_index(join_key)
            for col in chk_cols:
                if col != join_key:
                    review[col if col not in review else col + "_checkability"] = review["SAOD_row_id"].map(pd.Series(proc[join_key].map(lookup[col]).values, index=proc["SAOD_row_id"]))
        elif len(chk) == len(proc) and "canonical_smiles" in chk and "canonical_smiles" in proc and chk["canonical_smiles"].reset_index(drop=True).equals(proc["canonical_smiles"].reset_index(drop=True)):
            for col in chk_cols:
                if col != "canonical_smiles":
                    review[col if col not in review else col + "_checkability"] = review["SAOD_row_id"].map(pd.Series(chk[col].values, index=proc["SAOD_row_id"]))
        else:
            raise ValueError("Ambiguous SAOD checkability identity")

    if suspicion is not None and not suspicion.empty:
        susp = suspicion.copy()

        susp_cols = [
            "canonical_smiles",
            "final_status",
            "edges_total",
            "edges_broken",
            "broken_fraction",
            "broken_edge_labels",
            "human_observation",
        ]

        susp_cols = [c for c in susp_cols if c in susp.columns]

        join_key = next((key for key in ("record_id", "compound_id", "canonical_smiles")
                         if key in susp.columns and key in proc.columns
                         and susp[key].is_unique and proc[key].is_unique), None)
        if join_key:
            lookup = susp.set_index(join_key)
            for col in susp_cols:
                if col != join_key:
                    review[col if col not in review else col + "_suspicion"] = review["SAOD_row_id"].map(pd.Series(proc[join_key].map(lookup[col]).values, index=proc["SAOD_row_id"]))
        elif len(susp) == len(proc) and "canonical_smiles" in susp and "canonical_smiles" in proc and susp["canonical_smiles"].reset_index(drop=True).equals(proc["canonical_smiles"].reset_index(drop=True)):
            for col in susp_cols:
                if col != "canonical_smiles":
                    review[col if col not in review else col + "_suspicion"] = review["SAOD_row_id"].map(pd.Series(susp[col].values, index=proc["SAOD_row_id"]))
        else:
            raise ValueError("Ambiguous SAOD suspicion identity")

    def auto_decision(row):
        if _qspr_bool_setting(row.get("valid_structure_saod", row.get("valid_structure"))) is False:
            return t('saod2_review.auto_exclude_invalid')

        if _qspr_bool_setting(row.get("duplicate_conflict_saod", row.get("duplicate_conflict"))) is True:
            return t('saod2_review.auto_check_exclude_conflict')

        status = str(row.get("final_status_suspicion", row.get("final_status", ""))).strip().lower()

        if status in [
            t('saod2_review.status_critical'),
            t('saod2_review.status_highly_suspicious'),
            t('saod2_review.status_needs_check'),
        ]:
            return t('saod2_review.auto_manual_check')

        return t('saod2_review.auto_keep')

    review["SAOD_auto_recommendation"] = review.apply(auto_decision, axis=1)

    review["SAOD_manual_decision"] = review["SAOD_auto_recommendation"].map({
        t('saod2_review.auto_keep'): t('saod2_review.manual_keep'),
        t('saod2_review.auto_manual_check'): t('saod2_review.manual_keep'),
        t('saod2_review.auto_check_exclude_conflict'): t('saod2_review.manual_exclude'),
        t('saod2_review.auto_exclude_invalid'): t('saod2_review.manual_exclude'),
    }).fillna(t('saod2_review.manual_keep'))

    review["SAOD_manual_comment"] = ""

    first_cols = [
        "SAOD_row_id",
        "SAOD_auto_recommendation",
        "SAOD_manual_decision",
        "SAOD_manual_comment",
    ]

    other_cols = [c for c in review.columns if c not in first_cols]

    return review[first_cols + other_cols]


def saod2_excel_bytes(report_tables):
    """
    Создаёт Excel-файл SAOD в памяти.
    report_tables = dict(sheet_name -> DataFrame)
    """
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df_sheet in report_tables.items():
            if df_sheet is None:
                continue

            safe_sheet = str(sheet_name)[:31]

            if isinstance(df_sheet, pd.DataFrame):
                df_sheet.to_excel(writer, sheet_name=safe_sheet, index=False)

    output.seek(0)

    return output.getvalue()


def saod2_filter_dataset_by_review(review_df, decision_col="SAOD_manual_decision"):
    """
    Возвращает очищенный датасет после SAOD.
    Оставляет строки, где решение не начинается с 'Исключить'.
    """
    work = review_df.copy()

    if decision_col not in work.columns:
        raise ValueError(t('saod2_filter.no_decision_column', col=decision_col))

    exclude_keyword = t('saod2_review.manual_exclude').lower()
    keep_mask = ~work[decision_col].astype(str).str.lower().str.startswith(exclude_keyword)

    cleaned = work.loc[keep_mask].copy()

    technical_cols = [
        "SAOD_auto_recommendation",
        "SAOD_manual_decision",
        "SAOD_manual_comment",
        "canonical_smiles",
        "inchikey",
        "structure_status",
        "valid_structure",
        "molecular_formula",
        "carbon_count",
        "is_acyclic_alkane",
        "exact_pattern",
        "property_value",
        "duplicate_structure",
        "duplicate_conflict",
        "overall_checkability",
        "checkability_score",
        "checkability_level",
        "dataset_noise_risk",
        "checkability_comment",
        "checkability_recommendation",
        "final_status",
        "edges_total",
        "edges_broken",
        "broken_fraction",
        "broken_edge_labels",
        "human_observation",
    ]

    # SAOD_row_id оставим как служебную связь с отчётом, но можно удалить.
    cols_to_drop = [c for c in technical_cols if c in cleaned.columns]
    cleaned = cleaned.drop(columns=cols_to_drop, errors="ignore")

    return cleaned.reset_index(drop=True)

# ------------------------------------------------------------------
# Session state

SESSION_DEFAULTS = {
    "data": None,
    "target_col": None,
    "desc_calculated": False,
    "X_all": None,
    "y_all": None,
    "valid_indices": None,
    "desc_names": None,
    "df_desc": None,
    "descriptor_bundle": None,
    "descriptor_coverage_df": None,
    "descriptor_coverage_summary_df": None,
    "logs": [],
    "log_events": [],
    "analysis_started_at": None,
    "analysis_finished_at": None,
    "desc_lists": None,
    "descriptor_source_mode": "calculate",
    "descriptor_source_mode_radio_v2": "calculate",
    "custom_descriptor_cols": [],
    "custom_descriptor_cols_multiselect": [],
    "custom_descriptors_used": False,
    "custom_descriptor_source": "molecular_calculated",
    "descriptor_source_code": "molecular_calculated",
    "descriptor_source_label": "molecular_calculated",
    "descriptor_source_type": DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR,
    "descriptor_column_metadata": None,
    "structure_changed_after_standardization": False,
    "standardization_changed_structure_count": 0,
    "uploaded_descriptor_structure_mismatch": False,
    "uploaded_descriptor_structure_mismatch_message": "",
    "allow_mismatched_uploaded_descriptors": False,
    "descriptor_calculation_mode": "👁️‍🗨️ Расширенный (Mordred)",
    "molecular_descriptor_calculation_mode": "👁️‍🗨️ Расширенный (Mordred)",
    "validation_done": False,
    "last_model_group": MODEL_GROUP_TREE_ENSEMBLES,
    "last_model_algorithm": "Random Forest",
    "random_seed": 42,
    "pls_components": 2,
    "ridge_alpha": 1.0,
    "lasso_alpha": 0.01,
    "elastic_alpha": 0.01,
    "elastic_l1_ratio": 0.5,
    "rf_n_estimators": 300,
    "lightgbm_n_estimators": 300,
    "lightgbm_learning_rate": 0.05,
    "lightgbm_num_leaves": 31,
    "catboost_iterations": 300,
    "catboost_learning_rate": 0.05,
    "catboost_depth": 6,
    "stacking_cv": 5,
    "stacking_passthrough": False,
    "trained_models": {},
    "model_used_descriptor_names": [],
    "model_used_descriptor_model_name": "",
    "holdout_results_dict": {},
    "kfold_results_dict": {},
    "loo_results_dict": {},
    "repeated_holdout_results_dict": {},
    "montecarlo_results_dict": {},
    "y_randomization_results_dict": {},
    "svr_c": 10.0,
    "svr_epsilon": 0.1,
    "svr_gamma": "scale",
    "gpr_alpha": 0.000001,
    "gpr_length_scale": 1.0,
    "gpr_noise_level": 0.1,
    "knn_n_neighbors": 5,
    "knn_weights": "distance",
    "mlp_hidden_layer_sizes": "100,50",
    "mlp_activation": "relu",
    "mlp_alpha": 0.0001,
    "mlp_learning_rate_init": 0.001,
    "mlp_max_iter": 2000,
    "cart_max_depth": 5,
    "cart_min_samples_leaf": 2,
    "mars_degree": 2,
    "mars_alpha": 1.0,
    "spline_n_knots": 5,
    "spline_degree": 3,
    "spline_alpha": 1.0,
    "gam_n_splines": 6,
    "gam_degree": 3,
    "gam_alpha": 1.0,
    "gep_population_size": 500,
    "gep_generations": 20,
    "gep_max_depth": 4,
    "gp_population_size": 500,
    "gp_generations": 20,
    "gp_max_depth": 4,
    "pysr_niterations": 40,
    "pysr_populations": 8,
    "pysr_maxsize": 20,
    "voting_rf_weight": 1.0,
    "voting_extra_trees_weight": 1.0,
    "voting_ridge_weight": 1.0,
    "auto_feature_selection": True,
    "auto_hyperparameter_optimization": False,
    "auto_feature_selection_method": "fast",
    "auto_max_features": 50,
    "auto_cv": 5,
    "auto_search_method": "grid",
    "auto_remove_constant_descriptors": True,
    "auto_remove_correlated_descriptors": True,
    "auto_corr_threshold": 0.95,
    "auto_lasso_selection_alpha": 0.01,
    "auto_rf_selection_estimators": 300,
    "auto_rfe_step": 0.2,
    "auto_tuning_result": None,
    "descriptor_selection_preview": None,
    "model_comparison_df": None,
    "best_model_from_comparison": None,
    "pending_selected_model": None,
    "final_analysis_choice": None,
    "yrandom_best_model_name": None,
    "yrandom_results_dict": {},
    "saod2_review_df": None,
    "saod2_cleaned_df": None,
    "saod2_cleaning_applied": False,
    "saod2_original_before_cleaning": None,
    "saod2_cleaning_summary": None,
    "saod2_show_cleaning_status": False,
    "descriptor_preflight_banner": "",
    "data_source_note": "",
    "data_quality_result": None,
    "data_quality_applied": False,
    "data_quality_audit_df": None,
    "data_quality_excluded_df": None,
    "data_quality_summary_df": None,
    "data_quality_replicates_df": None,
    "data_quality_conversions_df": None,
    "data_quality_outliers_df": None,
    "data_quality_target_col": "",
    "data_quality_smiles_col": "",
    "data_quality_check_signature": "",
    "incremental_result": None,
    "incremental_cols": [],
    "incremental_use_intercept": True,
    "struct_filter_result_df": None,
    "struct_filter_applied": False,
    "struct_filter_note": "",
    "struct_filter_report": {},
    "xtb_descriptors_df": None,
    "xtb_descriptors_report": None,
    "et_n_estimators": 300,
    "et_max_depth": None,
    "et_min_samples_split": 2,
    "et_min_samples_leaf": 1,
    "et_max_features": "sqrt",
    "ext_validation_result": None,
    "ext_validation_results_dict": {},
    "adaboost_n_estimators": 300,
    "adaboost_learning_rate": 1.0,
    "methodology_history": [],
    "methodology_current_index": 0,
    "methodology_language": "ru",
    "methodology_style": "full",
    "ad_info": None,   # если ещё нет, добавим для хранения данных AD
    "report_full_history": [],
    "report_full_current_index": 0,
    "report_language": "ru",
    "analysis_bundle": None,
    "dataset_signature": "",
    "current_dataset_signature": "",
    "dataset_provenance": None,
    "bootstrap_rmse_p95_ratio_threshold": 2.0,
    "y_randomization_q2_gap_threshold": 0.10,
    "hgb_max_iter": 300,
    "hgb_learning_rate": 0.1,
    "hgb_max_depth": None,
    "hgb_min_samples_leaf": 20,
    "hgb_l2_regularization": 0.0
}

for key, value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = deepcopy(value)

ensure_analysis_bundle(st.session_state)

def reset_project_state_for_new_file():
    """
    Полный сброс состояния приложения при загрузке нового файла.
    Оставляет только настройки интерфейса и сам новый файл.
    """

    reset_analysis_nodes(st.session_state, "dataset", SESSION_DEFAULTS)

    keys_to_reset = [
        # Данные и цель
        "target_col",
        "data_source_note",
        "data_quality_result",
        "data_quality_applied",
        "data_quality_audit_df",
        "data_quality_excluded_df",
        "data_quality_summary_df",
        "data_quality_replicates_df",
        "data_quality_conversions_df",
        "data_quality_outliers_df",
        "data_quality_target_col",
        "data_quality_smiles_col",
        "data_quality_check_signature",

        # Дескрипторы
        "desc_calculated",
        "X_all",
        "y_all",
        "valid_indices",
        "desc_names",
        "df_desc",
        "descriptor_source_mode",
        "descriptor_source_mode_radio_v2",
        "custom_descriptors_used",
        "custom_descriptor_source",
        "descriptor_source_code",
        "descriptor_source_label",
        "descriptor_source_type",
        "custom_descriptor_cols",
        "custom_descriptor_cols_multiselect",
        "uploaded_descriptor_structure_mismatch",
        "uploaded_descriptor_structure_mismatch_message",
        "allow_mismatched_uploaded_descriptors",

        # Модели и валидация
        "validation_done",
        "trained_models",
        "model_used_descriptor_names",
        "model_used_descriptor_model_name",
        "holdout_results_dict",
        "kfold_results_dict",
        "loo_results_dict",
        "repeated_holdout_results_dict",
        "montecarlo_results_dict",
        "y_randomization_results_dict",
        "auto_tuning_result",
        "model_comparison_df",
        "best_model_from_comparison",
        "pending_selected_model",

        # Spectra
        "descriptor_comparison",
        "descriptor_comparison_spectral_parts",
        "descriptor_comparison_build_error",
        "descriptor_comparison_choice",
        "spectra_search_results",
        "spectral_descriptors_df",
        "spectral_descriptors_report",
        "spectral_descriptors_saved_path",
        "spectral_qspr_match_info",

        # SAOD
        "saod2_result",
        "saod2_review_df",
        "saod2_cleaned_df",
        "saod2_cleaning_applied",
        "saod2_original_before_cleaning",
        "saod2_cleaning_summary",
        "saod2_show_cleaning_status",

        # Структурный фильтр
        "struct_filter_result_df",
        "struct_filter_applied",
        "struct_filter_note",
        "struct_filter_report",

        # Пользовательские дескрипторы / МНК
        "incremental_result",
        "incremental_cols",

        # xTB
        "xtb_descriptors_df",
        "xtb_descriptors_report",

        # Прогностическая модель
        "prog_model",
        "prog_scaler",
        "prog_predictions",
        "prediction_uncertainty_result",
        "standalone_prediction_uncertainty_result",
    ]

    for key in keys_to_reset:
        if key in SESSION_DEFAULTS:
            st.session_state[key] = deepcopy(SESSION_DEFAULTS[key])
        elif key in st.session_state:
            del st.session_state[key]


def set_current_dataset_after_saod_cleaning(cleaned_df):
    cleaned_work = qspr_ensure_record_ids(cleaned_df.copy()).reset_index(drop=True)
    cleaned_signature = dataset_signature(
        cleaned_work,
        file_name=st.session_state.get("uploaded_file_name", ""),
        file_size=st.session_state.get("uploaded_file_size", 0),
    )
    st.session_state.data = cleaned_work.copy()
    st.session_state.dataset_signature = cleaned_signature
    update_analysis_bundle(
        st.session_state,
        "dataset",
        {
            "signature": cleaned_signature,
            "file_name": st.session_state.get("uploaded_file_name", ""),
            "file_size": int(st.session_state.get("uploaded_file_size", 0) or 0),
            "rows": int(len(cleaned_work)),
            "columns": [str(col) for col in cleaned_work.columns],
            "source": "saod_cleaned",
        },
    )
    return cleaned_work

    ensure_analysis_bundle(st.session_state)

# ------------------------------------------------------------------
# ------------------------------------------------------------------
# Sidebar

st.title(t('app_title'))

qspr_show_online_demo_notice()

render_admin_login_controls()

legacy_app_mode = st.session_state.get(
    "main_app_mode_code",
    st.session_state.get("main_app_mode"),
)

legacy_qspr_labels = {
    load_language(lang).get("mode", {}).get("qspr")
    for lang in ("ru", "en", "kk")
}
legacy_prediction_labels = {
    load_language(lang).get("mode", {}).get("prediction")
    for lang in ("ru", "en", "kk")
}
legacy_install_diagnostics_labels = {
    "Диагностика установки",
    "Installation diagnostics",
    "Орнатуды диагностикалау",
}
legacy_install_diagnostics_labels.update(
    load_language(lang).get("mode", {}).get("install_diagnostics")
    for lang in ("ru", "en", "kk")
)
legacy_data_bank_labels = {
    load_language(lang).get("mode", {}).get("data_bank")
    for lang in ("ru", "en", "kk")
}
legacy_data_bank_labels.update(
    load_language(lang).get("sidebar", {}).get("manage_data_bank")
    for lang in ("ru", "en", "kk")
)

if legacy_app_mode in legacy_qspr_labels:
    st.session_state["main_app_mode_code"] = "qspr"
elif legacy_app_mode in legacy_prediction_labels:
    st.session_state["main_app_mode_code"] = "prediction"
elif legacy_app_mode in legacy_install_diagnostics_labels:
    st.session_state["main_app_mode_code"] = "install_diagnostics"
elif legacy_app_mode in legacy_data_bank_labels:
    st.session_state["main_app_mode_code"] = "data_bank"
elif legacy_app_mode not in {"qspr", "prediction", "install_diagnostics", "data_bank"}:
    st.session_state["main_app_mode_code"] = "qspr"
else:
    st.session_state["main_app_mode_code"] = legacy_app_mode

if (not qspr_is_online_mode()) and not is_admin() and st.session_state.get("main_app_mode_code") == "prediction":
    show_admin_only_notice("prediction_mode")
    st.session_state["main_app_mode_code"] = "qspr"

app_mode_options = ["qspr"]
if qspr_is_online_mode() or is_admin():
    app_mode_options.insert(1, "prediction")
if st.session_state.get("show_installation_diagnostics_panel", False):
    app_mode_options.insert(0, "install_diagnostics")
if is_admin() and st.session_state.get("show_data_bank_panel", False):
    app_mode_options.append("data_bank")

if st.session_state.get("main_app_mode_code") not in app_mode_options:
    st.session_state["main_app_mode_code"] = "qspr"

app_mode = st.radio(
    t('mode.select'),
    app_mode_options,
    format_func=lambda code: t(f"mode.{code}"),
    horizontal=True,
    key="main_app_mode_code",
)

if not is_admin() and not qspr_is_online_mode():
    st.caption(t("mode.prediction_admin_only"))

with st.sidebar:
    st.header(t('sidebar.title'))

    # --- Переключатель языка ---
    lang = st.selectbox(
        t('sidebar.language_select'),
        options=['ru', 'en', 'kk'],
        format_func=lambda x: {'ru': 'Русский', 'en': 'English', 'kk': 'Қазақша'}[x],
        index=['ru','en','kk'].index(st.session_state.lang),
        key='lang_selector'
    )
    if lang != st.session_state.lang:
        st.session_state.lang = lang
        st.session_state.lang_manual = True
        _remember_lang_in_url(lang)
        set_language(lang)
        st.rerun()
    # --- конец переключателя ---

    st.toggle(
        t("installation_diagnostics.sidebar_toggle"),
        value=False,
        key="show_installation_diagnostics_panel",
    )

    if st.session_state.get("show_installation_diagnostics_panel", False):
        st.caption(t("installation_diagnostics.sidebar_mode_hint"))

    if is_admin():
        st.toggle(
            t('sidebar.show_data_bank'),
            value=False,
            key="show_data_bank_panel"
        )
    else:
        st.session_state.show_data_bank_panel = False

    if app_mode == "qspr":
        padel_unique_count = len(qspr_core.qspr_load_padel_unique_from_file())

        if padel_unique_count:
            st.success(t('sidebar.padel_unique_count', count=padel_unique_count))
        else:
            st.warning(t('sidebar.padel_warning'))

        if is_admin() and st.button(t('sidebar.update_desc_lists')):
            with st.spinner(t('sidebar.spinner_computing')):
                # Обновление каталога должно опрашивать установленный PaDEL.
                # Без probe_padel=True использовался только сохранённый список
                # уникальных имён и интерфейс ошибочно сообщал о fallback.
                lists = qspr_core.qspr_compute_descriptor_lists(probe_padel=True)
                qspr_core.qspr_save_descriptor_lists(lists)
                st.session_state.desc_lists = lists
                add_log(t('sidebar.log_lists_updated',
                    rdkit=len(lists.get('rdkit_all', [])),
                    mordred=len(lists.get('mordred_unique', [])),
                    padel_all=len(lists.get('padel_all', [])),
                    padel_unique=len(lists.get('padel_unique', []))
                ))
                st.success(t('sidebar.lists_updated',
                    rdkit=len(lists.get('rdkit_all', [])),
                    mordred=len(lists.get('mordred_unique', [])),
                    padel_all=len(lists.get('padel_all', [])),
                    padel_unique=len(lists.get('padel_unique', []))
                ))

        if st.session_state.desc_lists is None:
            st.session_state.desc_lists = qspr_core.qspr_load_descriptor_lists()
            descriptor_lists_error = getattr(
                qspr_core.qspr_load_descriptor_lists,
                "last_error",
                None,
            )
            if descriptor_lists_error:
                recovered_from = descriptor_lists_error.get("recovered_from")
                if recovered_from:
                    st.warning(
                        "descriptor_lists.json could not be read; "
                        f"restored descriptor catalog from backup: {recovered_from}"
                    )
                else:
                    st.warning(
                        "descriptor_lists.json could not be read. "
                        f"Status: {descriptor_lists_error.get('status')}. "
                        f"Details: {descriptor_lists_error.get('error')}"
                    )

        if st.session_state.desc_lists:
            st.info(t('sidebar.lists_loaded',
                rdkit=len(st.session_state.desc_lists.get('rdkit_all', [])),
                mordred=len(st.session_state.desc_lists.get('mordred_unique', [])),
                padel_fp=len(st.session_state.desc_lists.get('padel_fingerprints', [])),
                padel_1d2d=len(st.session_state.desc_lists.get('padel_1d2d', [])),
                padel_all=len(st.session_state.desc_lists.get('padel_all', [])),
                padel_unique=len(st.session_state.desc_lists.get('padel_unique', []))
            ))
            if st.session_state.desc_lists.get("padel_catalog_status") == "fallback_partial":
                st.warning(
                    t("descriptor_lists.padel_fallback_warning")
                )
        else:
            st.warning(t('sidebar.lists_not_created'))

        with st.expander(t("module_registry.map_expander"), expanded=False):
            st.markdown(module_overview_markdown())

        if is_admin():
            with st.expander(t('sidebar.show_log')):
                show_logs()

if app_mode == "prediction" and qspr_is_online_mode():
    st.header(t('mode.prediction'))
    qspr_online_lock_notice("Standalone prediction and model package loading")
    st.stop()

if app_mode == "install_diagnostics":
    render_installation_diagnostics_section()
    st.stop()

if app_mode == "data_bank":
    if not is_admin():
        show_admin_only_notice("data_bank")
    else:
        st.header(t("mode.data_bank"))
        manage_data_bank()
    st.stop()

if app_mode == "prediction":
    prognostic_model_core.qspr_show_standalone_prediction_page()
    st.stop()

st.header(t('header.qspr'))
st.markdown(t('data_upload.instruction'))

st.header(t('data_prep.header'))
render_module_explanation("data_preparation")
st.caption(t('data_prep.caption'))

# ------------------------------------------------------------------
# Data upload

uploaded_file = st.file_uploader(
    t('upload.prompt'),
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    file_ext = uploaded_file.name.lower().split(".")[-1]

    if file_ext == "csv":
        delimiter = st.radio(t('upload.delimiter_radio'), [",", ";"], index=1, horizontal=True)
    else:
        delimiter = None
        st.info(t('upload.xlsx_info'))

    uploaded_file_size = uploaded_file.size
    if qspr_is_online_mode() and uploaded_file_size > ONLINE_MAX_UPLOAD_MB * 1024 * 1024:
        st.error(
            f"Online demo accepts files up to {ONLINE_MAX_UPLOAD_MB} MB. "
            "Use the local version for larger datasets."
        )
        st.stop()

    uploaded_file_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    file_changed = (
        st.session_state.get("uploaded_file_digest") != uploaded_file_digest or
        st.session_state.get("uploaded_file_name") != uploaded_file.name or
        st.session_state.get("uploaded_file_size") != uploaded_file_size or
        st.session_state.get("delimiter") != delimiter
    )

    if file_changed:
        if file_ext == "csv":
            delimiter_label = st.selectbox(
                t('upload.delimiter_select'),
                [
                    t('upload.delimiter_auto'),
                    t('upload.delimiter_comma'),
                    t('upload.delimiter_semicolon'),
                    t('upload.delimiter_tab'),
                ],
                key="csv_delimiter_label"
            )

            delimiter_map = {
                t('upload.delimiter_comma'): ",",
                t('upload.delimiter_semicolon'): ";",
                t('upload.delimiter_tab'): "\t",
            }

            if delimiter_label == t('upload.delimiter_auto'):
                sep_value = None
            else:
                sep_value = delimiter_map[delimiter_label]
            try:
                if sep_value is None:
                    data = pd.read_csv(
                        uploaded_file,
                        sep=None,
                        engine="python",
                        on_bad_lines="skip"
                    )
                else:
                    data = pd.read_csv(
                        uploaded_file,
                        sep=sep_value,
                        engine="python",
                        on_bad_lines="skip"
                    )
            except Exception as e:
                st.error(t('upload.csv_read_error', error=e))
                st.stop()

        elif file_ext == "xlsx":
            data = pd.read_excel(uploaded_file)
        else:
            st.error(t('upload.unsupported_format'))
            st.stop()

        data.columns = data.columns.str.strip()
        data = qspr_ensure_record_ids(data)
        new_dataset_signature = dataset_signature(
            data,
            file_name=uploaded_file.name,
            file_size=uploaded_file_size,
        )

        if qspr_is_online_mode() and len(data) > ONLINE_MAX_DATA_ROWS:
            st.error(
                f"Online demo accepts up to {ONLINE_MAX_DATA_ROWS} rows. "
                "Use the local version for larger datasets."
            )
            st.stop()

        reset_project_state_for_new_file()

        st.session_state.data = data
        st.session_state.uploaded_file_name = uploaded_file.name
        st.session_state.uploaded_file_size = uploaded_file_size
        st.session_state.uploaded_file_digest = uploaded_file_digest
        st.session_state.delimiter = delimiter
        st.session_state.dataset_signature = new_dataset_signature
        update_analysis_bundle(
            st.session_state,
            "dataset",
            {
                "signature": new_dataset_signature,
                "file_name": uploaded_file.name,
                "file_size": int(uploaded_file_size),
                "rows": int(len(data)),
                "columns": [str(col) for col in data.columns],
            },
        )

        add_log(
            t('upload.file_loaded', name=uploaded_file.name, rows=len(data)),
            stage="data_upload",
            event="data_loaded",
            counts={
                "rows": len(data),
                "columns": len(data.columns),
            },
            context={
                "file": uploaded_file.name,
                "format": file_ext,
                "smiles_candidates": ", ".join([
                    c for c in data.columns
                    if str(c).lower() in {"smiles", "canonical_smiles"}
                ]),
            },
        )

        st.rerun()

if st.session_state.data is None:
    st.info(t('upload.example_header'))
    st.code("SMILES;BoilingPoint\nC;-161.5\nCC;-88.6\nCCC;-42.1", language="csv")
    sample_alkanes_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "файлы для проб",
        "153.xlsx",
    )
    if os.path.exists(sample_alkanes_path):
        with open(sample_alkanes_path, "rb") as sample_file:
            st.download_button(
                t("upload.sample_alkanes_download"),
                data=sample_file,
                file_name="153.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
    st.stop()
# ------------------------------------------------------------------
# Basic data preparation

data = qspr_ensure_record_ids(st.session_state.data.copy())
current_dataset_signature = dataset_signature(
    data,
    file_name=st.session_state.get("uploaded_file_name", ""),
    file_size=st.session_state.get("uploaded_file_size", 0),
)
if st.session_state.get("dataset_signature") and st.session_state.get("dataset_signature") != current_dataset_signature:
    reset_analysis_nodes(st.session_state, "dataset", SESSION_DEFAULTS)
    st.session_state.dataset_signature = current_dataset_signature
    update_analysis_bundle(
        st.session_state,
        "dataset",
        {
            "signature": current_dataset_signature,
            "file_name": st.session_state.get("uploaded_file_name", ""),
            "file_size": int(st.session_state.get("uploaded_file_size", 0) or 0),
            "rows": int(len(data)),
            "columns": [str(col) for col in data.columns],
        },
    )
elif not st.session_state.get("dataset_signature"):
    st.session_state.dataset_signature = current_dataset_signature

detected_optional_cols = qspr_detect_optional_columns(data)
available_smiles_cols = qspr_pick_columns_by_aliases(data.columns, QSPR_SMILES_ALIASES)

if len(available_smiles_cols) == 0:
    st.error(t('data_prep.no_smiles_column'))
    st.stop()

if "canonical_smiles" in available_smiles_cols:
    default_smiles_col = "canonical_smiles"
else:
    default_smiles_col = available_smiles_cols[0]

st.markdown(
    f"""
    <span class="label-tooltip"
          title="{t('data_prep.smiles_tooltip')}">
        {t('data_prep.smiles_label')}
    </span>
    """,
    unsafe_allow_html=True
)

smiles_col_current = st.selectbox(
    t('data_prep.smiles_label'),
    options=available_smiles_cols,
    index=available_smiles_cols.index(default_smiles_col),
    key="smiles_col_current",
    label_visibility="collapsed"
)
st.session_state.smiles_col = smiles_col_current

st.session_state.data = data
sync_analysis_bundle_from_session(st.session_state)

smiles_values_current = data[smiles_col_current].astype(str).fillna("")
data = data[smiles_values_current.str.strip() != ""].copy()

if data.empty:
    st.error(t('data_prep.no_nonempty_smiles'))
    st.stop()

numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

for smiles_like_col in available_smiles_cols:
    if smiles_like_col in numeric_cols:
        numeric_cols.remove(smiles_like_col)

if not numeric_cols:
    # Попробуем найти числовые строки с запятой
    numeric_like = []

    for col in data.columns:
        if col in available_smiles_cols:
            continue

        converted = pd.to_numeric(
            data[col].map(lambda value: data_quality_core.parse_target_value(value).value),
            errors="coerce",
        )

        if converted.notna().mean() >= 0.7:
            numeric_like.append(col)

    numeric_cols = numeric_like

if not numeric_cols:
    st.error(t('data_prep.no_numeric_columns'))
    st.stop()

property_priority = qspr_pick_columns_by_aliases(numeric_cols, QSPR_PROPERTY_ALIASES)
numeric_identifier_names = {
    "no", "number", "номер", "id", "index", "row", "rowid", "record", "recordid"
}
identifier_cols = [
    col for col in numeric_cols
    if qspr_norm_column_name(col) in numeric_identifier_names or str(col).strip() == "№"
]
non_identifier_numeric_cols = [col for col in numeric_cols if col not in identifier_cols]
if property_priority:
    numeric_cols = property_priority + [col for col in numeric_cols if col not in property_priority]
elif non_identifier_numeric_cols:
    numeric_cols = non_identifier_numeric_cols + identifier_cols

st.markdown(
    f"""
    <span class="label-tooltip"
          title="{t('data_prep.target_tooltip')}">
        {t('data_prep.target_label')}
    </span>
    """,
    unsafe_allow_html=True
)

# Если target_col ещё не задан или отсутствует в новом датасете
if (
    "target_col" not in st.session_state
    or st.session_state.target_col not in numeric_cols
):
    st.session_state.target_col = numeric_cols[0]

# Синхронизация ключа виджета
if (
    "target_col_select" not in st.session_state
    or st.session_state.target_col_select not in numeric_cols
):
    st.session_state.target_col_select = st.session_state.target_col

old_target = st.session_state.target_col

target_col = st.selectbox(
    t('data_prep.target_label'),
    numeric_cols,
    index=numeric_cols.index(st.session_state.target_col_select),
    key="target_col_select",
    label_visibility="collapsed"
)

if target_col != old_target:
    st.session_state.target_col = target_col
    for dq_key in [
        "data_quality_result",
        "data_quality_applied",
        "data_quality_audit_df",
        "data_quality_excluded_df",
        "data_quality_summary_df",
        "data_quality_replicates_df",
        "data_quality_conversions_df",
        "data_quality_outliers_df",
        "data_quality_target_col",
        "data_quality_smiles_col",
        "data_quality_check_signature",
    ]:
        if dq_key in SESSION_DEFAULTS:
            st.session_state[dq_key] = deepcopy(SESSION_DEFAULTS[dq_key])
        else:
            st.session_state.pop(dq_key, None)

    invalidate_descriptor_state()

    add_log(
        t('data_prep.target_selected_log', target=target_col)
    )

    st.rerun()
    st.stop()
else:
    st.session_state.target_col = target_col

target_raw_for_quality_control = data[target_col].copy()

data[target_col] = pd.to_numeric(
    data[target_col].map(lambda value: data_quality_core.parse_target_value(value).value),
    errors="coerce",
)

context_cols = qspr_context_columns(data, detected_optional_cols)
context_diversity = qspr_context_diversity(data, context_cols)
if not context_diversity.empty:
    st.warning(
        t("data_prep.context_diversity_warning")
    )
    with st.expander(t("data_prep.contexts_expander"), expanded=False):
        st.dataframe(context_diversity, width="stretch", hide_index=True)

data, selected_context = qspr_apply_context_selectors(
    data,
    context_cols,
    key_prefix="main_context_filter",
)
if selected_context:
    st.info(
        t(
            "data_prep.context_filter_applied",
            context="; ".join(f"{key}={value}" for key, value in selected_context.items()),
            rows=len(data),
        )
    )

if data.empty:
    st.error(t("data_prep.context_filter_empty"))
    st.stop()

st.session_state.experimental_context_columns = context_cols
st.session_state.experimental_context_selection = selected_context

if (
    st.session_state.get("data_quality_applied")
    and (
        st.session_state.get("data_quality_target_col") != target_col
        or st.session_state.get("data_quality_smiles_col") != smiles_col_current
    )
):
    st.session_state.data_quality_applied = False
    st.session_state.data_quality_result = None
    st.session_state.data_quality_check_signature = ""
    st.warning("Вы изменили SMILES или целевую колонку — QC исходных данных нужно выполнить заново.")

render_input_data_quality_control(
    data=data,
    smiles_col=smiles_col_current,
    target_col=target_col,
    context_cols=context_cols,
    raw_target_values=target_raw_for_quality_control.reindex(data.index)
    if hasattr(target_raw_for_quality_control, "reindex")
    else target_raw_for_quality_control,
)
if not st.session_state.get("data_quality_applied"):
    st.stop()

property_interpretation, activity_transform, property_interpretation_info = qspr_show_property_interpretation_block(
    target_col,
    key_prefix="main",
)

activity_unit_col = None
activity_constant_unit = None
if activity_transform == QSPR_NEG_LOG10_TRANSFORM:
    detected_unit_col = context_cols.get("activity_unit")
    unit_options = ["Задать единицу вручную"] + [
        col for col in data.columns
        if col == detected_unit_col or qspr_norm_column_name(col) in {"activity_unit", "unit", "units", "standard_units", "standard_unit"}
    ]
    unit_options = list(dict.fromkeys(unit_options))
    manual_unit_label = t("property_interpretation.manual_unit")
    unit_display_map = {"Задать единицу вручную": manual_unit_label}
    selected_unit_source = st.selectbox(
        t("property_interpretation.activity_unit_source"),
        unit_options,
        index=unit_options.index(detected_unit_col) if detected_unit_col in unit_options else 0,
        format_func=lambda value: unit_display_map.get(value, value),
        key="activity_transform_unit_source",
    )
    if selected_unit_source == "Задать единицу вручную":
        activity_constant_unit = st.selectbox(
            t("property_interpretation.constant_unit"),
            ["M", "mM", "uM", "nM", "pM"],
            key="activity_transform_constant_unit",
        )
    else:
        activity_unit_col = selected_unit_source

try:
    data, effective_target_col, transform_unit = qspr_transform_activity_values(
        data,
        target_col,
        activity_transform,
        unit_col=activity_unit_col,
        constant_unit=activity_constant_unit,
    )
except ValueError as e:
    st.error(str(e))
    st.stop()

if effective_target_col != target_col:
    st.info(f"Для дальнейшего анализа используется преобразованная колонка: {effective_target_col}.")
    target_col = effective_target_col
    st.session_state.target_col = target_col

analysis_target_signature = (target_col, activity_transform, property_interpretation)
if st.session_state.get("analysis_target_signature") != analysis_target_signature:
    invalidate_descriptor_state()
    st.session_state.analysis_target_signature = analysis_target_signature

st.markdown(t("data_prep.reading_block_title"))

if st.session_state.get("data_source_note"):
    st.success(st.session_state.data_source_note)

st.write(t('data_prep.current_dataset', count=len(data)))

available_smiles_cols = qspr_pick_columns_by_aliases(data.columns, QSPR_SMILES_ALIASES)

if not available_smiles_cols:
    st.error(t('data_prep.no_smiles_column'))
    st.stop()

st.dataframe(data.head(), width="stretch")

show_molecule_viewer(
    data=data,
    target_col=target_col,
    smiles_col=smiles_col_current
)

primary_data_analysis_container = st.container()

st.header(t("chemical_correctness.header"))

render_tool_badge()
st.subheader(t("chemical_correctness.standardization_subheader"))

if st.button(
    t('standardization_ui.normalize_button'),
    type="primary",
    key="run_molecule_standardization"
):
    try:
        std_df, duplicate_removed_df, std_summary_df = qspr_standardize_molecule_dataset(
            input_df=data,
            smiles_col=smiles_col_current,
            target_col=target_col,
            remove_duplicates_by_inchikey=False
        )

        st.session_state.standardized_molecule_df = std_df
        st.session_state.standardized_duplicates_removed_df = duplicate_removed_df
        st.session_state.standardization_summary_df = std_summary_df

        add_log(
            t('standardization_ui.log_normalization',
            initial=len(data),
            final=len(std_df),
            duplicates=len(duplicate_removed_df)
        ))

        st.success(t('standardization_ui.success_normalization'))

    except Exception as e:
        qspr_log_exception("qspr_app", "qspr_standardize_molecule_dataset", e)
        st.error(t('standardization_ui.error_normalization', error=e))
        st.exception(e)

if isinstance(st.session_state.get("standardization_summary_df"), pd.DataFrame):
    std_summary_df = st.session_state.standardization_summary_df

    if not std_summary_df.empty:
        st.dataframe(
            std_summary_df,
            width="stretch",
            hide_index=True
        )

if isinstance(st.session_state.get("standardized_molecule_df"), pd.DataFrame):
    std_df = st.session_state.standardized_molecule_df
    std_df = qspr_core.qspr_rename_duplicate_columns(std_df)

    if not std_df.empty:
        preview_cols_raw = [
            "Номер исходной строки",
            smiles_col_current,
            "input_smiles",
            "input_smiles_original",
            "parent_smiles",
            "standardized_smiles",
            "canonical_smiles",
            "inchikey",
            "fragment_removed",
            "charge_changed",
            "standardization_changed_structure",
            "standardization_status",
            "standardization_warnings",
            target_col,
        ]

        preview_cols = []

        for c in preview_cols_raw:
            if c in std_df.columns and c not in preview_cols:
                preview_cols.append(c)

        with st.expander(t('standardization_ui.preview_title'), expanded=True):
            st.dataframe(
                std_df[preview_cols].head(200),
                width="stretch",
                hide_index=True
            )

        warning_df = std_df[
            (std_df["standardization_status"] != "ok")
            | (std_df["standardization_warnings"].astype(str).str.strip() != "")
        ].copy()

        if not warning_df.empty:
            with st.expander(t('standardization_ui.warning_title'), expanded=False):
                st.dataframe(
                    warning_df[preview_cols].head(300),
                    width="stretch",
                    hide_index=True
                )

        if isinstance(st.session_state.get("standardized_duplicates_removed_df"), pd.DataFrame):
            std_duplicates_df = st.session_state.standardized_duplicates_removed_df

            if not std_duplicates_df.empty:
                duplicate_preview_cols = []

                for c in preview_cols_raw:
                    if c in std_duplicates_df.columns and c not in duplicate_preview_cols:
                        duplicate_preview_cols.append(c)
                st.caption(t('standardization_ui.duplicates_caption'))
                with st.expander(t('standardization_ui.duplicates_title'), expanded=False):
                    st.dataframe(
                        std_duplicates_df[duplicate_preview_cols].head(300),
                        width="stretch",
                        hide_index=True
                    )

        duplicate_policy_report = st.session_state.get("standardization_duplicate_policy_report")
        if isinstance(duplicate_policy_report, pd.DataFrame) and not duplicate_policy_report.empty:
            st.caption(
                t(
                    "standardization_ui.last_duplicate_policy",
                    policy=st.session_state.get("standardization_duplicate_policy", "keep_all"),
                )
            )
            with st.expander(t("standardization_ui.duplicate_report_expander"), expanded=False):
                st.dataframe(
                    duplicate_policy_report.head(300),
                    width="stretch",
                    hide_index=True,
                )

        csv_std = qspr_core.qspr_csv_download_bytes(std_df)

        st.download_button(
            t('standardization_ui.download_button'),
            csv_std,
            "standardized_molecules.csv",
            "text/csv",
            key="download_standardized_molecules"
        )

        duplicate_policy_options = [
            "keep_all",
            "exact",
            "mean",
            "median",
            "assay",
        ]
        duplicate_policy_labels = {
            "keep_all": t("standardization_ui.duplicate_policy_keep_all"),
            "exact": t("standardization_ui.duplicate_policy_drop_exact"),
            "mean": t("standardization_ui.duplicate_policy_mean"),
            "median": t("standardization_ui.duplicate_policy_median"),
            "assay": t("standardization_ui.duplicate_policy_assay_context"),
        }
        duplicate_policy = st.selectbox(
            t("standardization_ui.duplicate_policy_label"),
            duplicate_policy_options,
            index=0,
            key="standardization_duplicate_policy",
            format_func=lambda code: duplicate_policy_labels.get(code, code),
            help=(
                t("standardization_ui.duplicate_policy_help")
            ),
        )

        if st.button(
            t('standardization_ui.apply_button'),
            type="primary",
            key="apply_standardized_molecules"
        ):
            try:
                # std_df — это отчёт стандартизации.
                # Его нельзя целиком делать рабочим датасетом.
                std_work = std_df.copy()
                std_work = qspr_core.qspr_rename_duplicate_columns(std_work)

                required_std_cols = [
                    "canonical_smiles",
                    "standardization_status",
                    "Номер исходной строки",
                ]

                missing_std_cols = [
                    c for c in required_std_cols
                    if c not in std_work.columns
                ]

                if missing_std_cols:
                    st.error(t('standardization_ui.error_missing_cols', cols=', '.join(missing_std_cols)))
                    st.stop()

                # Берём именно исходный рабочий датасет.
                # Он может содержать уже рассчитанные/загруженные дескрипторы.
                applied_df = data.copy()
                applied_df = qspr_core.qspr_rename_duplicate_columns(applied_df)
                applied_df = applied_df.reset_index(drop=True)

                if smiles_col_current not in applied_df.columns:
                    st.error(t('standardization_ui.error_no_smiles_col', col=smiles_col_current))
                    st.stop()

                # В std_df номер исходной строки записан как 1, 2, 3...
                # Переводим его в позицию pandas: 0, 1, 2...
                std_work["_original_pos"] = pd.to_numeric(
                    std_work["Номер исходной строки"],
                    errors="coerce"
                ) - 1

                std_work = std_work[
                    std_work["_original_pos"].notna()
                ].copy()

                std_work["_original_pos"] = std_work["_original_pos"].astype(int)

                # Берём только успешно стандартизированные структуры.
                ok_std = std_work[
                    std_work["standardization_status"]
                    .astype(str)
                    .str.strip()
                    .eq("ok")
                ].copy()

                canonical_map = (
                    ok_std
                    .set_index("_original_pos")["canonical_smiles"]
                    .astype(str)
                    .to_dict()
                )

                # Заменяем SMILES только там, где есть успешная стандартизация.
                # Строки НЕ удаляем. Все дескрипторные колонки сохраняются.
                valid_positions = [
                    pos for pos in canonical_map.keys()
                    if 0 <= int(pos) < len(applied_df)
                ]

                if valid_positions:
                    applied_df.loc[valid_positions, smiles_col_current] = [
                        canonical_map[pos] for pos in valid_positions
                    ]
                changed_structure_count = 0
                if "standardization_changed_structure" in ok_std.columns:
                    changed_structure_count = int(
                        ok_std["standardization_changed_structure"]
                        .astype(str)
                        .str.lower()
                        .isin(["true", "1", "yes", "y"])
                        .sum()
                    )
                st.session_state.structure_changed_after_standardization = changed_structure_count > 0
                st.session_state.standardization_changed_structure_count = changed_structure_count
                if changed_structure_count > 0:
                    st.session_state.uploaded_descriptor_structure_mismatch = True
                    st.session_state.uploaded_descriptor_structure_mismatch_message = (
                        f"Standardization changed structures for {changed_structure_count} rows. "
                        "Uploaded molecular descriptors may refer to the pre-standardized structures "
                        "and must be reviewed or recalculated."
                    )
                else:
                    st.session_state.uploaded_descriptor_structure_mismatch = False
                    st.session_state.uploaded_descriptor_structure_mismatch_message = ""

                metadata_cols = {
                    "inchikey": "_qspr_inchikey",
                    "canonical_smiles": "_qspr_canonical_smiles",
                    "parent_smiles": "_qspr_parent_smiles",
                    "input_smiles": "_qspr_input_smiles",
                }
                for src_col, dst_col in metadata_cols.items():
                    if src_col in ok_std.columns:
                        value_map = (
                            ok_std
                            .set_index("_original_pos")[src_col]
                            .astype(str)
                            .to_dict()
                        )
                        applied_df[dst_col] = ""
                        for pos, value in value_map.items():
                            if 0 <= int(pos) < len(applied_df):
                                applied_df.loc[int(pos), dst_col] = value

                duplicate_context_cols = list(
                    qspr_context_columns(
                        applied_df,
                        qspr_detect_optional_columns(applied_df),
                    ).values()
                )
                applied_df, duplicate_policy_report = qspr_apply_duplicate_policy(
                    applied_df,
                    target_col=target_col,
                    policy=duplicate_policy,
                    context_cols=duplicate_context_cols,
                )
                st.session_state.standardization_duplicate_policy_report = duplicate_policy_report

                private_cols = [
                    col for col in applied_df.columns
                    if str(col).startswith("_qspr_")
                ]
                applied_df = applied_df.drop(columns=private_cols, errors="ignore")

                # Финальная защита от дублей имён колонок.
                applied_df = qspr_core.qspr_rename_duplicate_columns(applied_df)
                applied_df = applied_df.reset_index(drop=True)

                # Отчёт стандартизации сохраняем отдельно.
                # Он не должен попадать в рабочий data.
                st.session_state.standardized_molecules_df = std_work.copy()

                # Рабочий датасет:
                # все исходные колонки + заменённый SMILES.
                st.session_state.data = applied_df.copy()

                st.session_state.data_source_note = t('standardization_ui.data_source_note', count=len(applied_df))

                # Сбрасываем только результаты, которые зависят от структуры/модели.
                reset_analysis_nodes(st.session_state, "standardization", SESSION_DEFAULTS)

                add_log(t('standardization_ui.apply_log', rows=len(applied_df), cols=len(applied_df.columns)))

                st.success(t('standardization_ui.apply_success'))

                st.rerun()

            except Exception as e:
                qspr_log_exception("qspr_app", "apply_standardized_dataset", e)
                st.error(t('standardization_ui.apply_error', error=e))
                st.exception(e)

with primary_data_analysis_container:
    st.header(t("primary_data_analysis.header"))
    render_module_explanation("primary_data_analysis")

    ## ------------------------------------------------------------------
    # Dataset passport

    st.markdown(t('dataset_passport.title'))

    try:
        source_filename = ""

        try:
            if uploaded_file is not None:
                source_filename = uploaded_file.name
        except Exception:
            source_filename = st.session_state.get("data_source_note", "")

        (
            dataset_passport_df,
            suspicious_values_df,
            duplicate_structures_df,
            passport_conflict_duplicates_df
        ) = qspr_make_dataset_passport(
            data=data,
            smiles_col=smiles_col_current,
            target_col=target_col,
            source_filename=source_filename
        )

        status_value = ""

        try:
            status_value = str(
                dataset_passport_df.loc[
                    dataset_passport_df[t('passport.prompt')] == t('passport.final_status'),
                    t('passport.value')
                ].iloc[0]
            )
        except Exception:
            status_value = ""

        if status_value.startswith("✅"):
            st.success(status_value)
        elif status_value.startswith("⚠️"):
            st.warning(status_value)

        passport_metric_map = {}

        for _, row in dataset_passport_df.iterrows():
            passport_metric_map[str(row[t('passport.prompt')])] = row[t('passport.value')]

        pass_col_1, pass_col_2, pass_col_3, pass_col_4 = st.columns(4)

        with pass_col_1:
            st.metric(t('passport.rows'), passport_metric_map.get(t('passport.rows'), "—"))

        with pass_col_2:
            st.metric(t('passport.valid_smiles'), passport_metric_map.get(t('passport.valid_smiles'), "—"))

        with pass_col_3:
            st.metric(t('passport.unique_structures'), passport_metric_map.get(t('passport.unique_structures'), "—"))

        with pass_col_4:
            st.metric(t('passport.conflict_duplicates'), passport_metric_map.get(t('passport.conflict_duplicates'), "—"))

        pass_col_5, pass_col_6, pass_col_7, pass_col_8 = st.columns(4)

        with pass_col_5:
            st.metric(t('passport.missing_values'), passport_metric_map.get(t('passport.missing_values'), "—"))

        with pass_col_6:
            st.metric(t('passport.min'), passport_metric_map.get(t('passport.min'), "—"))

        with pass_col_7:
            st.metric(t('passport.max'), passport_metric_map.get(t('passport.max'), "—"))

        with pass_col_8:
            st.metric(t('passport.suspicious_count'), passport_metric_map.get(t('passport.suspicious_count'), "—"))

        with st.expander(t('dataset_passport.full_passport'), expanded=True):
            st.table(dataset_passport_df)

        if isinstance(suspicious_values_df, pd.DataFrame) and not suspicious_values_df.empty:
            with st.expander(t('dataset_passport.suspicious_values'), expanded=False):
                st.dataframe(
                    suspicious_values_df.head(300),
                    width="stretch",
                    hide_index=True
                )

        if isinstance(duplicate_structures_df, pd.DataFrame) and not duplicate_structures_df.empty:
            with st.expander(t('dataset_passport.duplicate_structures'), expanded=False):
                st.dataframe(
                    duplicate_structures_df.head(300),
                    width="stretch",
                    hide_index=True
                )

        if isinstance(passport_conflict_duplicates_df, pd.DataFrame) and not passport_conflict_duplicates_df.empty:
            with st.expander(t('dataset_passport.conflict_duplicates'), expanded=False):
                st.dataframe(
                    passport_conflict_duplicates_df.head(300),
                    width="stretch",
                    hide_index=True
                )

        # Эти переменные могут уже существовать, если выше вставлена расширенная диагностика.
        # Если их нет, Excel всё равно будет создан с паспортом и доступными листами.
        diagnostics_for_excel = locals().get("dataset_diagnostics_table", pd.DataFrame())
        classes_for_excel = locals().get("molecule_class_summary", pd.DataFrame())
        invalid_smiles_for_excel = locals().get("invalid_smiles_df", pd.DataFrame())

        passport_excel = qspr_make_dataset_passport_excel(
            passport_df=dataset_passport_df,
            diagnostics_df=diagnostics_for_excel,
            molecule_class_summary=classes_for_excel,
            suspicious_values_df=suspicious_values_df,
            duplicate_structures_df=duplicate_structures_df,
            conflict_duplicates_df=passport_conflict_duplicates_df,
            invalid_smiles_df=invalid_smiles_for_excel
        )

        st.download_button(
            t('dataset_passport.download_excel'),
            passport_excel,
            "dataset_passport.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_dataset_passport_excel"
        )

    except Exception as e:
        st.warning(t('dataset_passport.error', error=e))

    col_hist, col_box = st.columns(2)

    with col_hist:
        trim_hist_extremes = st.checkbox(
            t("dataset_passport.trim_hist_extremes"),
            value=False,
            key="dataset_passport_trim_hist_extremes",
            help=t("dataset_passport.trim_hist_extremes_help"),
        )
        fig_hist, ax_hist = plt.subplots(figsize=(4, 3))
        hist_diag = safe_histplot(
            ax_hist,
            data[target_col],
            kde=True,
            trim_extremes_only_for_plot=trim_hist_extremes,
            color='steelblue',
            edgecolor='black',
            alpha=0.7,
        )
        ax_hist.set_title(t('dataset_passport.hist_title', col=target_col))
        st.pyplot(fig_hist)
        if hist_diag.get("trimmed"):
            st.caption(
                t("dataset_passport.trimmed_hist_caption")
            )
        if hist_diag.get("kde_status") == "failed":
            st.caption(t("dataset_passport.kde_failed", reason=hist_diag.get("kde_reason")))

    with col_box:
        fig_box, ax_box = plt.subplots(figsize=(4, 2.5))
        sns.boxplot(x=data[target_col].dropna(), ax=ax_box)
        ax_box.set_title(t('dataset_passport.boxplot_title', col=target_col))
        st.pyplot(fig_box)

    st.subheader(t('dataset_passport.diagnostics_title'))

    diagnostics_found = False

    duplicate_summary = (
        data
        .groupby(smiles_col_current)[target_col]
        .agg(
            n_records="size",
            n_unique_values=lambda x: x.dropna().nunique(),
            min_value="min",
            max_value="max"
        )
        .reset_index()
    )

    conflict_smiles = duplicate_summary[
        (duplicate_summary["n_records"] > 1) &
        (duplicate_summary["n_unique_values"] > 1)
    ].copy()

    if not conflict_smiles.empty:
        diagnostics_found = True

        conflict_rows = data[
            data[smiles_col_current].isin(conflict_smiles[smiles_col_current])
        ].copy()

        conflict_rows.insert(
            0,
            t('dataset_passport.original_row'),
            conflict_rows.index + 1
        )

        st.warning(t('dataset_passport.conflict_warning', count=len(conflict_smiles)))

        st.dataframe(
            conflict_rows,
            width="stretch",
            hide_index=True
        )

        conflict_rows_for_view = conflict_rows.copy()
        conflict_rows_for_view["SMILES"] = conflict_rows_for_view[smiles_col_current]

        show_molecule_grid_from_table(
            table_df=conflict_rows_for_view,
            title=t('dataset_passport.conflict_structures_title'),
            target_col=target_col,
            smiles_col="SMILES",
            max_molecules=100,
            key_prefix="duplicate_smiles_conflicts"
        )

    else:
        st.success(t('dataset_passport.no_conflict_found'))

    target_values = pd.to_numeric(data[target_col], errors="coerce")
    valid_target = target_values.dropna()

    target_outlier_rows = pd.DataFrame()

    if len(valid_target) >= 4:
        q1 = valid_target.quantile(0.25)
        q3 = valid_target.quantile(0.75)
        iqr = q3 - q1

        lower_iqr = q1 - 1.5 * iqr
        upper_iqr = q3 + 1.5 * iqr

        mean_y = valid_target.mean()
        std_y = valid_target.std()

        if std_y > 1e-12:
            z_scores_all = (target_values - mean_y).abs() / std_y
        else:
            z_scores_all = pd.Series(0.0, index=data.index)

        outlier_mask = (
            (target_values < lower_iqr) |
            (target_values > upper_iqr) |
            (z_scores_all > 3)
        )

        target_outlier_rows = data.loc[outlier_mask].copy()

        if not target_outlier_rows.empty:
            diagnostics_found = True

            target_outlier_rows.insert(
                0,
                t('outliers.col_original_row'),
                target_outlier_rows.index + 1
            )

            target_outlier_rows[t('outliers.col_reason')] = ""

            target_outlier_rows.loc[
                target_values.loc[target_outlier_rows.index] < lower_iqr,
                t('outliers.col_reason')
            ] += t('outliers.reason_below_iqr') + "; "

            target_outlier_rows.loc[
                target_values.loc[target_outlier_rows.index] > upper_iqr,
                t('outliers.col_reason')
            ] += t('outliers.reason_above_iqr') + "; "

            target_outlier_rows.loc[
                z_scores_all.loc[target_outlier_rows.index] > 3,
                t('outliers.col_reason')
            ] += t('outliers.reason_zscore') + "; "

            target_outlier_rows[t('outliers.col_iqr_lower')] = lower_iqr
            target_outlier_rows[t('outliers.col_iqr_upper')] = upper_iqr
            target_outlier_rows[t('outliers.col_zscore')] = z_scores_all.loc[target_outlier_rows.index].values

            st.warning(t('outliers.count_warning', count=len(target_outlier_rows)))
            st.info(t('outliers.diagnostic_info'))

            show_molecule_grid_from_table(
                table_df=target_outlier_rows,
                title=t('outliers.structures_title'),
                target_col=target_col,
                smiles_col=smiles_col_current,
                max_molecules=100,
                key_prefix="target_property_outliers"
            )
            st.dataframe(
                target_outlier_rows,
                width="stretch",
                hide_index=True
            )
        else:
            st.success(t('outliers.no_outliers'))
    else:
        st.info(t('outliers.insufficient_data'))

    if not diagnostics_found:
        st.info(t('outliers.no_gross_issues'))

    st.info(t('outliers.multivariate_info'))

st.header(t("chemical_space.header"))
render_module_explanation("chemical_space")

render_chemical_diversity_section(
    data=data,
    smiles_col=smiles_col_current,
    label_col=None,
    target_col=target_col,
    descriptor_df=st.session_state.get("df_desc"),
    expanded=False,
)

# ------------------------------------------------------------------
# Structural dataset filter
st.header(t("structural_audit.header"))
render_module_explanation("structural_audit")

render_tool_badge()
with st.container():
    st.subheader(t('struct_filter.expander_title'))
    show_markdown_help(
        t('struct_filter.help_title_structural'),
        os.path.join(HELP_DIR, "structural_filter_help.md"),
        expanded=False
    )

    st.info(t('struct_filter.smiles_col_info', col=smiles_col_current))

    show_markdown_help(
        t('struct_filter.help_title_smarts'),
        os.path.join(HELP_DIR, "smarts_help.md"),
        expanded=False
    )

    st.markdown(t('struct_filter.elemental_composition_title'))

    common_elements = [
        "C", "H", "N", "O", "S", "P",
        "F", "Cl", "Br", "I",
        "Si", "B", "Na", "K", "Ca", "Mg"
    ]

    col_el_1, col_el_2 = st.columns(2)

    with col_el_1:
        selected_elements = st.multiselect(
            t('struct_filter.select_elements'),
            options=common_elements,
            default=[],
            key="struct_filter_elements"
        )

    with col_el_2:
        if st.session_state.get("struct_filter_element_mode") not in {None, "any", "all"}:
            st.session_state.struct_filter_element_mode = (
                structural_filter_core.structural_filter_normalize_match_mode(
                    st.session_state.get("struct_filter_element_mode")
                )
            )
        element_mode = st.radio(
            t('struct_filter.element_logic'),
            ["any", "all"],
            horizontal=True,
            key="struct_filter_element_mode",
            format_func=lambda key: {
                "any": t('struct_filter.any_selected'),
                "all": t('struct_filter.all_selected'),
            }.get(key, str(key)),
        )

    st.markdown(t('struct_filter.functional_groups_title'))

    group_options = structural_filter_core.structural_filter_get_group_options()
    with st.expander(t("struct_filter.group_notes_title"), expanded=False):
        st.caption(
            t("struct_filter.group_notes_caption")
        )
        st.dataframe(
            structural_filter_core.structural_filter_group_metadata_table(),
            width="stretch",
            hide_index=True,
        )

    col_gr_1, col_gr_2 = st.columns(2)

    with col_gr_1:
        selected_groups = st.multiselect(
            t('struct_filter.select_groups'),
            options=group_options,
            default=[],
            key="struct_filter_groups"
        )

    with col_gr_2:
        if st.session_state.get("struct_filter_group_mode") not in {None, "any", "all"}:
            st.session_state.struct_filter_group_mode = (
                structural_filter_core.structural_filter_normalize_match_mode(
                    st.session_state.get("struct_filter_group_mode")
                )
            )
        group_mode = st.radio(
            t('struct_filter.group_logic'),
            ["any", "all"],
            horizontal=True,
            key="struct_filter_group_mode",
            format_func=lambda key: {
                "any": t('struct_filter.any_selected'),
                "all": t('struct_filter.all_selected'),
            }.get(key, str(key)),
        )

    st.markdown(t('struct_filter.custom_smarts_title'))

    custom_smarts_text = st.text_area(
        t('struct_filter.custom_smarts_label'),
        value="",
        height=90,
        key="struct_filter_custom_smarts",
        placeholder=t('struct_filter.custom_smarts_placeholder')
    )

    if st.session_state.get("struct_filter_custom_smarts_mode") not in {None, "any", "all"}:
        st.session_state.struct_filter_custom_smarts_mode = (
            structural_filter_core.structural_filter_normalize_match_mode(
                st.session_state.get("struct_filter_custom_smarts_mode")
            )
        )
    custom_smarts_mode = st.radio(
        t('struct_filter.custom_smarts_logic'),
        ["any", "all"],
        horizontal=True,
        key="struct_filter_custom_smarts_mode",
        format_func=lambda key: {
            "any": t('struct_filter.any_smarts'),
            "all": t('struct_filter.all_smarts'),
        }.get(key, str(key)),
    )
    custom_smarts_status_df = structural_filter_core.structural_filter_validate_custom_smarts(
        custom_smarts_text
    )
    custom_smarts_has_errors = (
        isinstance(custom_smarts_status_df, pd.DataFrame)
        and not custom_smarts_status_df.empty
        and custom_smarts_status_df["status"].astype(str).ne("ok").any()
    )
    if isinstance(custom_smarts_status_df, pd.DataFrame) and not custom_smarts_status_df.empty:
        st.dataframe(custom_smarts_status_df, width="stretch", hide_index=True)
        if custom_smarts_has_errors:
            st.error(t("struct_filter.invalid_smarts_error"))

    with st.expander(t("struct_filter.advanced_filters"), expanded=False):
        group_count_enabled = st.checkbox(
            t("struct_filter.filter_group_count"),
            value=False,
            key="struct_filter_group_count_enabled",
        )
        group_count_name = None
        group_count_min = None
        group_count_max = None
        group_count_exact = None
        element_count_enabled = st.checkbox(
            t("struct_filter.filter_element_count"),
            value=False,
            key="struct_filter_element_count_enabled",
        )
        element_count_symbol = None
        element_count_min = None
        element_count_max = None
        element_count_exact = None
        if element_count_enabled:
            col_ec_1, col_ec_2, col_ec_3, col_ec_4 = st.columns(4)
            with col_ec_1:
                element_count_symbol = st.selectbox(
                    t("struct_filter.element"),
                    options=common_elements,
                    key="struct_filter_element_count_symbol",
                )
            with col_ec_2:
                element_count_min = st.number_input(
                    t("struct_filter.min_count"),
                    min_value=0,
                    max_value=200,
                    value=0,
                    step=1,
                    key="struct_filter_element_count_min",
                )
            with col_ec_3:
                element_count_max = st.number_input(
                    t("struct_filter.max_count"),
                    min_value=0,
                    max_value=200,
                    value=20,
                    step=1,
                    key="struct_filter_element_count_max",
                )
            with col_ec_4:
                use_element_count_exact = st.checkbox(
                    t("struct_filter.exact"),
                    value=False,
                    key="struct_filter_element_count_use_exact",
                )
                if use_element_count_exact:
                    element_count_exact = st.number_input(
                        t("struct_filter.exact_count"),
                        min_value=0,
                        max_value=200,
                        value=1,
                        step=1,
                        key="struct_filter_element_count_exact",
                    )
        if group_count_enabled:
            col_gc_1, col_gc_2, col_gc_3, col_gc_4 = st.columns(4)
            with col_gc_1:
                group_count_name = st.selectbox(
                    t("struct_filter.functional_group"),
                    options=group_options,
                    key="struct_filter_group_count_name",
                )
            with col_gc_2:
                group_count_exact_enabled = st.checkbox(
                    t("struct_filter.exactly"),
                    value=False,
                    key="struct_filter_group_count_exact_enabled",
                )
                group_count_exact = st.number_input(
                    t("struct_filter.exact_count"),
                    min_value=0,
                    max_value=50,
                    value=1,
                    step=1,
                    key="struct_filter_group_count_exact",
                ) if group_count_exact_enabled else None
            with col_gc_3:
                group_count_min = st.number_input(
                    t("struct_filter.minimum_count"),
                    min_value=0,
                    max_value=50,
                    value=1,
                    step=1,
                    key="struct_filter_group_count_min",
                )
            with col_gc_4:
                group_count_max_enabled = st.checkbox(
                    t("struct_filter.maximum"),
                    value=False,
                    key="struct_filter_group_count_max_enabled",
                )
                group_count_max = st.number_input(
                    t("struct_filter.maximum_count"),
                    min_value=0,
                    max_value=50,
                    value=1,
                    step=1,
                    key="struct_filter_group_count_max",
                ) if group_count_max_enabled else None

        col_charge_1, col_charge_2, col_charge_3 = st.columns(3)
        with col_charge_1:
            charge_mode = st.selectbox(
                t("struct_filter.charge_class"),
                ["any", "neutral", "cation", "anion", "zwitterion"],
                index=0,
                format_func=lambda key: {
                    "any": t("struct_filter.charge_any"),
                    "neutral": t("struct_filter.charge_neutral"),
                    "cation": t("struct_filter.charge_cation"),
                    "anion": t("struct_filter.charge_anion"),
                    "zwitterion": t("struct_filter.charge_zwitterion"),
                }.get(key, str(key)),
                key="struct_filter_charge_mode",
            )
        with col_charge_2:
            formal_charge_min_enabled = st.checkbox(
                t("struct_filter.formal_charge_min_enabled"),
                value=False,
                key="struct_filter_charge_min_enabled",
            )
            formal_charge_min = st.number_input(
                t("struct_filter.min_formal_charge"),
                min_value=-10,
                max_value=10,
                value=0,
                step=1,
                key="struct_filter_charge_min",
            ) if formal_charge_min_enabled else None
        with col_charge_3:
            formal_charge_max_enabled = st.checkbox(
                t("struct_filter.formal_charge_max_enabled"),
                value=False,
                key="struct_filter_charge_max_enabled",
            )
            formal_charge_max = st.number_input(
                t("struct_filter.max_formal_charge"),
                min_value=-10,
                max_value=10,
                value=0,
                step=1,
                key="struct_filter_charge_max",
            ) if formal_charge_max_enabled else None

        st.caption(t("struct_filter.optional_drug_like_ranges"))
        range_defaults = {
            "mol_weight": (0.0, 1000.0),
            "rotatable": (0, 30),
            "tpsa": (0.0, 300.0),
            "hbd": (0, 20),
            "hba": (0, 30),
            "ring": (0, 20),
            "aromatic_ring": (0, 20),
            "fraction_csp3": (0.0, 1.0),
        }
        advanced_ranges = {}
        for key, (default_min, default_max) in range_defaults.items():
            use_range = st.checkbox(
                t("struct_filter.use_range", name=key),
                value=False,
                key=f"struct_filter_use_{key}_range",
            )
            if use_range:
                col_min, col_max = st.columns(2)
                with col_min:
                    advanced_ranges[f"{key}_min"] = st.number_input(
                        t("struct_filter.range_min", name=key),
                        value=default_min,
                        key=f"struct_filter_{key}_min",
                    )
                with col_max:
                    advanced_ranges[f"{key}_max"] = st.number_input(
                        t("struct_filter.range_max", name=key),
                        value=default_max,
                        key=f"struct_filter_{key}_max",
                    )
            else:
                advanced_ranges[f"{key}_min"] = None
                advanced_ranges[f"{key}_max"] = None

    st.markdown(t('struct_filter.simple_constraints_title'))

    col_sf_1, col_sf_2, col_sf_3 = st.columns(3)

    with col_sf_1:
        if st.session_state.get("struct_filter_aromatic") not in {
            None,
            "any",
            "only_aromatic",
            "only_non_aromatic",
        }:
            st.session_state.struct_filter_aromatic = (
                structural_filter_core.structural_filter_normalize_aromatic_mode(
                    st.session_state.get("struct_filter_aromatic")
                )
            )
        require_aromatic = st.selectbox(
            t('struct_filter.aromaticity'),
            ["any", "only_aromatic", "only_non_aromatic"],
            index=0,
            key="struct_filter_aromatic",
            format_func=lambda key: {
                "any": t('struct_filter.aromaticity_any'),
                "only_aromatic": t('struct_filter.aromaticity_only'),
                "only_non_aromatic": t('struct_filter.aromaticity_non'),
            }.get(key, str(key)),
        )

    with col_sf_2:
        require_only_ch = st.checkbox(
            t('struct_filter.only_ch'),
            value=False,
            key="struct_filter_only_ch"
        )

    with col_sf_3:
        combine_mode = st.radio(
            t('struct_filter.combine_mode'),
            ["all", "any"],
            format_func=lambda key: {
                "all": t('struct_filter.combine_all'),
                "any": t('struct_filter.combine_any'),
            }.get(key, str(key)),
            horizontal=False,
            key="struct_filter_combine_mode"
        )

    col_c_1, col_c_2, col_h_1, col_h_2 = st.columns(4)

    with col_c_1:
        use_carbon_min = st.checkbox(
            t('struct_filter.use_c_min'),
            value=False,
            key="struct_filter_use_c_min"
        )

        carbon_min = st.number_input(
            t('struct_filter.c_min'),
            min_value=0,
            max_value=200,
            value=0,
            step=1,
            key="struct_filter_c_min"
        ) if use_carbon_min else None

    with col_c_2:
        use_carbon_max = st.checkbox(
            t('struct_filter.use_c_max'),
            value=False,
            key="struct_filter_use_c_max"
        )

        carbon_max = st.number_input(
            t('struct_filter.c_max'),
            min_value=0,
            max_value=200,
            value=20,
            step=1,
            key="struct_filter_c_max"
        ) if use_carbon_max else None

    with col_h_1:
        use_hetero_min = st.checkbox(
            t('struct_filter.use_hetero_min'),
            value=False,
            key="struct_filter_use_hetero_min"
        )

        hetero_min = st.number_input(
            t('struct_filter.hetero_min'),
            min_value=0,
            max_value=100,
            value=0,
            step=1,
            key="struct_filter_hetero_min"
        ) if use_hetero_min else None

    with col_h_2:
        use_hetero_max = st.checkbox(
            t('struct_filter.use_hetero_max'),
            value=False,
            key="struct_filter_use_hetero_max"
        )

        hetero_max = st.number_input(
            t('struct_filter.hetero_max'),
            min_value=0,
            max_value=100,
            value=5,
            step=1,
            key="struct_filter_hetero_max"
        ) if use_hetero_max else None

    st.markdown(t('struct_filter.text_search_title'))

    text_candidate_cols = [
        c for c in data.columns
        if data[c].dtype == "object" or str(data[c].dtype).startswith("string")
    ]

    text_col = None
    text_query = ""

    if text_candidate_cols:
        col_txt_1, col_txt_2 = st.columns(2)

        with col_txt_1:
            text_col = st.selectbox(
                t('struct_filter.text_column'),
                options=[t('struct_filter.text_column_none')] + text_candidate_cols,
                index=0,
                key="struct_filter_text_col"
            )

            if text_col == t('struct_filter.text_column_none'):
                text_col = None

        with col_txt_2:
            text_query = st.text_input(
                t('struct_filter.text_query'),
                value="",
                key="struct_filter_text_query",
                placeholder=t('struct_filter.text_query_placeholder')
            )
    else:
        st.caption(t('struct_filter.no_text_columns'))

    st.divider()

    col_run_filter_1, col_run_filter_2, col_run_filter_3 = st.columns([1.5, 1.5, 5])

    with col_run_filter_1:
        run_struct_filter = st.button(
            t('struct_filter.run_button'),
            type="primary",
            disabled=custom_smarts_has_errors,
            key="run_structural_filter"
        )

    with col_run_filter_2:
        reset_struct_filter = st.button(
            t('struct_filter.reset_button'),
            key="reset_structural_filter"
        )

    if reset_struct_filter:
        st.session_state.struct_filter_result_df = None
        st.session_state.struct_filter_note = ""
        st.session_state.struct_filter_report = {}
        st.success(t('struct_filter.reset_success'))

    if run_struct_filter:
        try:
            filtered_df, filter_report = structural_filter_core.structural_filter_apply(
                data=data,
                smiles_col=smiles_col_current,
                selected_elements=selected_elements,
                element_mode=element_mode,
                selected_groups=selected_groups,
                group_mode=group_mode,
                custom_smarts_text=custom_smarts_text,
                custom_smarts_mode=custom_smarts_mode,
                require_aromatic=require_aromatic,
                require_only_ch=require_only_ch,
                carbon_min=carbon_min,
                carbon_max=carbon_max,
                hetero_min=hetero_min,
                hetero_max=hetero_max,
                group_count_name=group_count_name,
                group_count_min=group_count_min,
                group_count_max=group_count_max,
                group_count_exact=group_count_exact,
                element_count_symbol=element_count_symbol,
                element_count_min=element_count_min,
                element_count_max=element_count_max,
                element_count_exact=element_count_exact,
                charge_mode=charge_mode,
                formal_charge_min=formal_charge_min,
                formal_charge_max=formal_charge_max,
                mol_weight_min=advanced_ranges.get("mol_weight_min"),
                mol_weight_max=advanced_ranges.get("mol_weight_max"),
                rotatable_min=advanced_ranges.get("rotatable_min"),
                rotatable_max=advanced_ranges.get("rotatable_max"),
                tpsa_min=advanced_ranges.get("tpsa_min"),
                tpsa_max=advanced_ranges.get("tpsa_max"),
                hbd_min=advanced_ranges.get("hbd_min"),
                hbd_max=advanced_ranges.get("hbd_max"),
                hba_min=advanced_ranges.get("hba_min"),
                hba_max=advanced_ranges.get("hba_max"),
                ring_min=advanced_ranges.get("ring_min"),
                ring_max=advanced_ranges.get("ring_max"),
                aromatic_ring_min=advanced_ranges.get("aromatic_ring_min"),
                aromatic_ring_max=advanced_ranges.get("aromatic_ring_max"),
                fraction_csp3_min=advanced_ranges.get("fraction_csp3_min"),
                fraction_csp3_max=advanced_ranges.get("fraction_csp3_max"),
                text_col=text_col,
                text_query=text_query,
                combine_mode=combine_mode
            )

            st.session_state.struct_filter_result_df = filtered_df.copy()
            st.session_state.struct_filter_report = filter_report if isinstance(filter_report, dict) else {}

            st.session_state.struct_filter_note = t('struct_filter.filter_note', found=len(filtered_df), total=len(data))

            st.success(st.session_state.struct_filter_note)

        except Exception as e:
            st.error(t('struct_filter.filter_error', error=e))

filtered_result = st.session_state.get("struct_filter_result_df")

if filtered_result is not None:
    st.subheader(t('struct_filter_result.subheader'))

    col_res_1, col_res_2, col_res_3 = st.columns(3)

    with col_res_1:
        st.metric(t('struct_filter_result.metric_initial'), len(data))

    with col_res_2:
        st.metric(t('struct_filter_result.metric_found'), len(filtered_result))

    with col_res_3:
        percent_found = len(filtered_result) / len(data) * 100 if len(data) > 0 else 0
        st.metric(t('struct_filter_result.metric_percent'), f"{percent_found:.1f}%")

    if filtered_result.empty:
        st.warning(t('struct_filter_result.no_results'))
    else:
        show_cols = [
            c for c in [
                smiles_col_current,
                target_col,
                "name",
                "CAS",
                "molecular_formula",
                "formula_rdkit",
                "carbon_count_rdkit",
                "heteroatom_count_rdkit",
                "ring_count_rdkit",
                "aromatic_atom_count_rdkit",
                "Найденные группы",
                "Найденные SMARTS",
                ]
                if c in filtered_result.columns
            ]

        st.dataframe(
            filtered_result[show_cols].head(200),
            width="stretch",
            hide_index=True
        )

        with st.expander(t('struct_filter_result.effect_expander'), expanded=False):
            show_dataset_change_report(
                before_df=data,
                after_df=filtered_result,
                target_col=target_col,
                smiles_col=smiles_col_current,
                title=t('struct_filter_result.effect_title'),
                removed_title=t('struct_filter_result.removed_title'),
                key_prefix="structural_filter_effect"
            )

        csv_filtered = qspr_core.qspr_csv_download_bytes(filtered_result)

        st.download_button(
            t('struct_filter_result.download_button'),
            csv_filtered,
            "structural_filtered_dataset.csv",
            "text/csv"
        )

        filtered_view = filtered_result.copy()
        filtered_view["SMILES"] = filtered_view[smiles_col_current]

        show_molecule_grid_from_table(
            table_df=filtered_view,
            title=t('struct_filter_result.molecule_grid_title'),
            target_col=target_col,
            smiles_col="SMILES",
            max_molecules=200,
            key_prefix="structural_filter_molecules"
        )

        if st.button(
            t('struct_filter_result.use_button'),
            key="use_structural_filter_as_dataset"
        ):
            try:
                if filtered_result is None or filtered_result.empty:
                    st.error(t('struct_filter_result.cannot_apply_empty'))
                    st.stop()

                parent_df = st.session_state.get("data", data).copy()
                parent_hash = dataset_signature(parent_df)
                parent_record_ids = (
                    parent_df["record_id"].astype(str).tolist()
                    if isinstance(parent_df, pd.DataFrame) and "record_id" in parent_df.columns
                    else [str(index) for index in parent_df.index]
                )
                kept_record_ids = (
                    filtered_result["record_id"].astype(str).tolist()
                    if "record_id" in filtered_result.columns
                    else [str(index) for index in filtered_result.index]
                )
                removed_record_ids = [
                    record_id for record_id in parent_record_ids
                    if record_id not in set(kept_record_ids)
                ]
                dataset_provenance = {
                    "parent_hash": parent_hash,
                    "operation": "structural_filter",
                    "parameters": deepcopy(st.session_state.get("struct_filter_report", {})),
                    "parent_row_count": int(len(parent_df)),
                    "kept_row_count": int(len(filtered_result)),
                    "removed_row_count": int(max(len(parent_df) - len(filtered_result), 0)),
                    "kept_record_ids": kept_record_ids,
                    "removed_record_ids": removed_record_ids,
                    "applied_at": datetime.now().isoformat(timespec="seconds"),
                }

                reset_analysis_nodes(st.session_state, "dataset", SESSION_DEFAULTS)
                st.session_state.data = filtered_result.copy()
                st.session_state.smiles_col = smiles_col_current
                st.session_state.target_col = target_col
                st.session_state.struct_filter_applied = True
                st.session_state.dataset_provenance = dataset_provenance
                st.session_state.dataset_signature = dataset_signature(filtered_result)
                st.session_state.current_dataset_signature = st.session_state.dataset_signature

                st.session_state.data_source_note = t('struct_filter_result.data_source_note',
                    found=len(filtered_result),
                    total=len(data)
                )

                st.success(t('struct_filter_result.apply_success', count=len(filtered_result)))

                st.rerun()

            except Exception as e:
                st.error(t('struct_filter_result.apply_error', error=e))

# ------------------------------------------------------------------
# SAOD UI
render_tool_badge()
with st.container():
    st.subheader(t('saod_ui.expander_title'))
    st.markdown(t('saod_ui.description'))

    saod2_source_legacy = {
        t('saod_ui.source_main'): "main_dataset",
        t('saod_ui.source_upload'): "uploaded_file",
    }
    if st.session_state.get("saod2_source") in saod2_source_legacy:
        st.session_state.saod2_source = saod2_source_legacy[st.session_state.saod2_source]

    saod2_source = st.radio(
        t('saod_ui.source_radio'),
        ["main_dataset", "uploaded_file"],
        format_func=lambda source: {
            "main_dataset": t('saod_ui.source_main'),
            "uploaded_file": t('saod_ui.source_upload'),
        }[source],
        horizontal=True,
        key="saod2_source"
    )

    saod2_df = None

    if saod2_source == "main_dataset":
        saod2_df = data.copy()
        st.success(t('saod_ui.source_main_success', count=len(saod2_df)))
    else:
        saod2_file = st.file_uploader(t('saod_ui.upload_prompt'), type=["csv", "xlsx"], key="saod2_file_upload")

        if saod2_file is not None:
            try:
                ext = saod2_file.name.lower().split(".")[-1]

                if ext == "csv":
                    saod2_sep = st.radio(t('saod_ui.csv_sep'), [",", ";"], index=1, horizontal=True, key="saod2_csv_sep")
                    saod2_df = pd.read_csv(saod2_file, sep=saod2_sep)
                else:
                    saod2_df = pd.read_excel(saod2_file)

                saod2_df.columns = saod2_df.columns.str.strip()
                st.success(t('saod_ui.upload_success', count=len(saod2_df)))
                st.dataframe(saod2_df.head(), width="stretch")
            except Exception as e:
                st.error(t('saod_ui.upload_error', error=e))

    if saod2_df is not None:
        saod2_columns = saod2_df.columns.tolist()
        saod2_detected_cols = qspr_detect_optional_columns(saod2_df)

        smiles_index = 0
        saod2_smiles_candidates = qspr_pick_columns_by_aliases(saod2_columns, QSPR_SMILES_ALIASES)
        if saod2_smiles_candidates:
            smiles_index = saod2_columns.index(saod2_smiles_candidates[0])

        saod2_smiles_col = st.selectbox(t('saod_ui.smiles_col'), saod2_columns, index=smiles_index, key="saod2_smiles_col")

        if target_col in saod2_columns:
            default_prop = target_col
        else:
            numeric_candidates = [
                c for c in saod2_df.select_dtypes(include=[np.number]).columns.tolist()
                if str(c).strip().lower() not in ["№", "no", "id", "index", "номер"]
            ]
            default_prop = numeric_candidates[0] if numeric_candidates else saod2_columns[0]

        saod2_property_candidates = qspr_pick_columns_by_aliases(saod2_columns, QSPR_PROPERTY_ALIASES)
        if target_col not in saod2_columns and saod2_property_candidates:
            default_prop = saod2_property_candidates[0]

        saod2_property_state = st.session_state.get("saod2_property_col")
        invalid_property_state = (
            saod2_property_state not in saod2_columns
            or str(saod2_property_state).strip().lower() in ["№", "no", "id", "index", "номер"]
        )

        if invalid_property_state and "saod2_property_col" in st.session_state:
            del st.session_state["saod2_property_col"]
            saod2_property_state = None

        prop_value = saod2_property_state if saod2_property_state in saod2_columns else default_prop
        prop_index = saod2_columns.index(prop_value)

        saod2_property_col = st.selectbox(
            t('saod_ui.property_col'),
            saod2_columns,
            index=prop_index,
            key="saod2_property_col"
        )

        saod2_context_cols = qspr_context_columns(saod2_df, saod2_detected_cols)
        saod2_context_diversity = qspr_context_diversity(saod2_df, saod2_context_cols)
        if not saod2_context_diversity.empty:
            st.warning(
                t("saod_ui.context_diversity_warning")
            )
            with st.expander(t("saod_ui.contexts_expander"), expanded=False):
                st.dataframe(saod2_context_diversity, width="stretch", hide_index=True)

        saod2_group_separately = st.checkbox(
            t("saod_ui.group_separately"),
            value=False,
            key="saod2_group_separately",
            disabled=not bool(saod2_context_cols),
        )

        if not saod2_group_separately:
            saod2_df, saod2_selected_context = qspr_apply_context_selectors(
                saod2_df,
                saod2_context_cols,
                key_prefix="saod2_context_filter",
            )
            if saod2_selected_context:
                st.info(
                    t(
                        "saod_ui.selected_context_info",
                        context="; ".join(f"{key}={value}" for key, value in saod2_selected_context.items()),
                        rows=len(saod2_df),
                    )
                )

        saod2_property_interpretation, saod2_activity_transform, saod2_property_info = qspr_show_property_interpretation_block(
            saod2_property_col,
            key_prefix="saod2",
        )
        saod2_unit_col = None
        saod2_constant_unit = None
        if saod2_activity_transform == QSPR_NEG_LOG10_TRANSFORM:
            detected_unit_col = saod2_context_cols.get("activity_unit")
            unit_options = ["Задать единицу вручную"] + [
                col for col in saod2_df.columns
                if col == detected_unit_col or qspr_norm_column_name(col) in {"activity_unit", "unit", "units", "standard_units", "standard_unit"}
            ]
            unit_options = list(dict.fromkeys(unit_options))
            manual_unit_label = t("saod_ui.manual_unit")
            unit_display_map = {"Задать единицу вручную": manual_unit_label}
            selected_unit_source = st.selectbox(
                t("saod_ui.activity_unit_source"),
                unit_options,
                index=unit_options.index(detected_unit_col) if detected_unit_col in unit_options else 0,
                format_func=lambda value: unit_display_map.get(value, value),
                key="saod2_activity_transform_unit_source",
            )
            if selected_unit_source == "Задать единицу вручную":
                saod2_constant_unit = st.selectbox(
                    t("saod_ui.constant_unit"),
                    ["M", "mM", "uM", "nM", "pM"],
                    key="saod2_activity_transform_constant_unit",
                )
            else:
                saod2_unit_col = selected_unit_source

        saod2_min_rule_points = st.slider(t('saod_ui.min_points'), min_value=3, max_value=10, value=3, step=1, key="saod2_min_rule_points")
        with st.expander(t("saod_ui.advanced_thresholds"), expanded=False):
            st.caption(
                t("saod_ui.advanced_thresholds_caption")
            )
            c_series, c_own = st.columns(2)
            c_ref, c_trans = st.columns(2)
            with c_series:
                saod2_min_series_points = st.number_input(
                    t("saod_ui.min_series_points"),
                    min_value=2,
                    max_value=20,
                    value=int(saod2_min_rule_points),
                    step=1,
                    key="saod2_min_series_points",
                )
            with c_own:
                saod2_min_own_series_points = st.number_input(
                    t("saod_ui.min_own_series_points"),
                    min_value=2,
                    max_value=20,
                    value=int(saod2_min_rule_points),
                    step=1,
                    key="saod2_min_own_series_points",
                )
            with c_ref:
                saod2_min_reference_points = st.number_input(
                    t("saod_ui.min_reference_points"),
                    min_value=2,
                    max_value=20,
                    value=int(saod2_min_rule_points),
                    step=1,
                    key="saod2_min_reference_points",
                )
            with c_trans:
                saod2_min_transformation_contexts = st.number_input(
                    t("saod_ui.min_transformation_contexts"),
                    min_value=1,
                    max_value=20,
                    value=int(saod2_min_rule_points),
                    step=1,
                    key="saod2_min_transformation_contexts",
                )
        saod2_threshold_mode_legacy = {
        }
        if st.session_state.get("saod2_threshold_mode") in saod2_threshold_mode_legacy:
            st.session_state.saod2_threshold_mode = saod2_threshold_mode_legacy[
                st.session_state.saod2_threshold_mode
            ]
        saod2_threshold_mode = st.selectbox(
            t("saod_ui.threshold_mode"),
            ["standard", "strict", "sensitive"],
            index=0,
            key="saod2_threshold_mode",
            format_func=lambda key: {
                "standard": t("saod_ui.threshold_standard"),
                "strict": t("saod_ui.threshold_strict"),
                "sensitive": t("saod_ui.threshold_sensitive"),
            }.get(key, str(key)),
            help=t("saod_ui.threshold_mode_help"),
        )
        saod2_threshold_config = saod2_core.saod2_get_threshold_config(saod2_threshold_mode)
        with st.expander(t("saod_ui.used_thresholds"), expanded=False):
            st.dataframe(
                saod2_core.saod2_threshold_config_table(saod2_threshold_config),
                width="stretch",
                hide_index=True,
            )

        if st.button(t('saod_ui.run_button'), type="primary", key="run_saod2"):
            saod2_df = saod2_df.copy()
            for field, column in saod2_context_cols.items():
                if field not in saod2_df and column not in (saod2_property_col, saod2_smiles_col):
                    saod2_df[field] = saod2_df[column]
            with st.spinner(t('saod_ui.run_spinner')):
                if saod2_group_separately and saod2_context_cols:
                    group_key = qspr_make_experimental_group_key(saod2_df, saod2_context_cols)
                    grouped_results = {}
                    grouped_errors = []
                    for group_name, group_df in saod2_df.groupby(group_key, dropna=False):
                        try:
                            group_work, group_property_col, _ = qspr_transform_activity_values(
                                group_df,
                                saod2_property_col,
                                saod2_activity_transform,
                                unit_col=saod2_unit_col,
                                constant_unit=saod2_constant_unit,
                            )
                            grouped_results[str(group_name)] = saod2_core.run_saod2_analysis(
                                input_df=group_work,
                                smiles_col=saod2_smiles_col,
                                property_col=group_property_col,
                                min_rule_points=saod2_min_rule_points,
                                min_series_points=saod2_min_series_points,
                                min_own_series_points=saod2_min_own_series_points,
                                min_reference_points=saod2_min_reference_points,
                                min_transformation_contexts=saod2_min_transformation_contexts,
                                threshold_mode=saod2_threshold_mode,
                            )
                            grouped_results[str(group_name)]["analog_property"] = str(group_property_col)
                        except Exception as e:
                            grouped_errors.append(f"{group_name}: {e}")
                    st.session_state.saod2_result = {
                        "grouped": True,
                        "grouped_results": grouped_results,
                        "errors": grouped_errors,
                        "warnings": [],
                        "property_interpretation": saod2_property_interpretation,
                        "activity_transform": saod2_activity_transform,
                        "threshold_config": saod2_threshold_config,
                    }
                else:
                    saod2_work_df, saod2_effective_property_col, _ = qspr_transform_activity_values(
                        saod2_df,
                        saod2_property_col,
                        saod2_activity_transform,
                        unit_col=saod2_unit_col,
                        constant_unit=saod2_constant_unit,
                    )
                    st.session_state.saod2_result = saod2_core.run_saod2_analysis(
                        input_df=saod2_work_df,
                        smiles_col=saod2_smiles_col,
                        property_col=saod2_effective_property_col,
                        min_rule_points=saod2_min_rule_points,
                        min_series_points=saod2_min_series_points,
                        min_own_series_points=saod2_min_own_series_points,
                        min_reference_points=saod2_min_reference_points,
                        min_transformation_contexts=saod2_min_transformation_contexts,
                        threshold_mode=saod2_threshold_mode,
                    )
                    st.session_state.saod2_result["property_interpretation"] = saod2_property_interpretation
                    st.session_state.saod2_result["analog_property"] = str(saod2_effective_property_col)
                    st.session_state.saod2_result["activity_transform"] = saod2_activity_transform
                update_analysis_bundle(
                    st.session_state,
                    "saod",
                    {
                        "ready": True,
                        "algorithm_version": ALGORITHM_VERSIONS["saod"],
                        "min_rule_points": int(saod2_min_rule_points),
                        "min_series_points": int(saod2_min_series_points),
                        "min_own_series_points": int(saod2_min_own_series_points),
                        "min_reference_points": int(saod2_min_reference_points),
                        "min_transformation_contexts": int(saod2_min_transformation_contexts),
                        "threshold_mode": str(saod2_threshold_mode),
                        "grouped": bool(saod2_group_separately and saod2_context_cols),
                    },
                )

        if "saod2_result" in st.session_state:
            saod2_result_data = st.session_state.saod2_result

            if not isinstance(saod2_result_data, dict):
                st.warning(t('saod_ui.invalid_result'))

                if st.button(t('saod_ui.clear_button'), key="clear_saod2_result"):
                    del st.session_state.saod2_result
                    st.rerun()

                st.stop()

            from modules.saod_analog_ui import show as show_saod_analogs
            from modules.saod_diagnostic_ui import show as show_saod_step_diagnostic
            if saod2_result_data.get("grouped"):
                if saod2_result_data.get("errors"):
                    for err in saod2_result_data["errors"]:
                        st.error(err)

                grouped_results = saod2_result_data.get("grouped_results", {})
                for group_name, group_result in grouped_results.items():
                    if isinstance(group_result, dict) and group_result.get("status") == "failed":
                        st.error(
                            f"SAOD failed for group {group_name} at "
                            f"{group_result.get('failure_stage', 'unknown stage')}: "
                            + "; ".join(map(str, group_result.get("errors", [])))
                        )
                st.subheader(t("saod_ui.experimental_groups_subheader"))
                group_summary_rows = []
                for group_name, group_result in grouped_results.items():
                    processed_group = group_result.get("processed", pd.DataFrame())
                    coverage_group = group_result.get("analysis_coverage", pd.DataFrame())
                    analyzed_group = 0
                    excluded_group = 0
                    if isinstance(coverage_group, pd.DataFrame) and not coverage_group.empty:
                        coverage_lookup = dict(
                            zip(coverage_group.get("metric", []), coverage_group.get("value", []))
                        )
                        analyzed_group = int(coverage_lookup.get("analyzed", 0) or 0)
                        excluded_group = int(coverage_lookup.get("excluded", 0) or 0)
                    group_summary_rows.append({
                        "experimental_group": group_name,
                        "rows": len(processed_group),
                        "analyzed": analyzed_group,
                        "excluded": excluded_group,
                        "errors": "; ".join(group_result.get("errors", [])),
                        "warnings": "; ".join(group_result.get("warnings", [])),
                    })
                if group_summary_rows:
                    st.dataframe(pd.DataFrame(group_summary_rows), width="stretch", hide_index=True)

                for group_name, group_result in grouped_results.items():
                    st.subheader(t("saod_ui.group_expander", group=group_name))
                    show_saod_step_diagnostic(group_result, f"saod_steps_{group_name}")
                    show_saod_analogs(group_result, f"saod_analogs_{group_name}")
                    with st.container():
                        for err in group_result.get("errors", []):
                            st.error(err)
                        for warn in group_result.get("warnings", []):
                            st.warning(warn)
                        group_summary = group_result.get("summary", pd.DataFrame())
                        if isinstance(group_summary, pd.DataFrame) and not group_summary.empty:
                            saod2_show_table(group_summary)
                        group_exclusions = group_result.get("exclusion_table", pd.DataFrame())
                        if isinstance(group_exclusions, pd.DataFrame) and not group_exclusions.empty:
                            reason_summary = (
                                group_exclusions.groupby(["status_label", "reason"], dropna=False)
                                .size()
                                .reset_index(name="count")
                                .sort_values("count", ascending=False)
                            )
                            st.markdown(t("saod_ui.exclusion_reasons"))
                            st.dataframe(saod2_ru_table(reason_summary), width="stretch", hide_index=True)
                            with st.expander(t("saod_ui.excluded_compounds"), expanded=False):
                                st.dataframe(group_exclusions, width="stretch", hide_index=True)
                st.stop()

            show_saod_step_diagnostic(saod2_result_data, "saod_steps")
            show_saod_analogs(saod2_result_data, "saod_analogs")
            if saod2_result_data.get("status") == "failed":
                st.error(
                    t(
                        "saod_ui.calculation_failed",
                        stage=saod2_result_data.get("failure_stage", "unknown stage"),
                        errors="; ".join(map(str, saod2_result_data.get("errors", []))),
                    )
                )
            elif saod2_result_data.get("status") == "success_no_series":
                st.info(t("saod_ui.success_no_series"))

            if saod2_result_data["errors"]:
                for err in saod2_result_data["errors"]:
                    st.error(err)
            else:
                for warn in saod2_result_data["warnings"]:
                    st.warning(warn)

                processed = saod2_result_data["processed"]
                checkability = saod2_result_data["checkability"]
                raw_edge_table = saod2_result_data.get("raw_edge_table", pd.DataFrame())
                edge_table = saod2_result_data["edge_table"]
                rules = saod2_result_data["rules"]
                edge_details = saod2_result_data["edge_details"]
                broken_edges = saod2_result_data["broken_edges"]
                suspicion = saod2_result_data["suspicion"]
                summary = saod2_result_data["summary"]

                st.subheader(t('saod_ui.summary_subheader'))
                saod2_show_table(summary)
                analysis_coverage = saod2_result_data.get("analysis_coverage", pd.DataFrame())
                exclusion_table = saod2_result_data.get("exclusion_table", pd.DataFrame())
                if isinstance(analysis_coverage, pd.DataFrame) and not analysis_coverage.empty:
                    coverage_lookup = dict(
                        zip(analysis_coverage.get("metric", []), analysis_coverage.get("value", []))
                    )
                    cov_cols = st.columns(3)
                    cov_cols[0].metric(t("saod_ui.metric_loaded"), int(coverage_lookup.get("loaded", 0) or 0))
                    cov_cols[1].metric(t("saod_ui.metric_analyzed"), int(coverage_lookup.get("analyzed", 0) or 0))
                    cov_cols[2].metric(t("saod_ui.metric_excluded"), int(coverage_lookup.get("excluded", 0) or 0))
                    with st.expander(t("saod_ui.inclusion_statuses"), expanded=False):
                        st.dataframe(analysis_coverage, width="stretch", hide_index=True)
                if isinstance(exclusion_table, pd.DataFrame) and not exclusion_table.empty:
                    reason_summary = (
                        exclusion_table.groupby(["status_label", "reason"], dropna=False)
                        .size()
                        .reset_index(name="count")
                        .sort_values("count", ascending=False)
                    )
                    st.markdown(t("saod_ui.exclusion_reasons_from_saod"))
                    st.dataframe(saod2_ru_table(reason_summary), width="stretch", hide_index=True)
                    with st.expander(t("saod_ui.excluded_compounds_and_reasons"), expanded=False):
                        st.dataframe(exclusion_table, width="stretch", hide_index=True)
                with st.expander(t("saod_ui.artificial_calibration_title"), expanded=False):
                    st.caption(
                        t("saod_ui.artificial_calibration_caption")
                    )
                    cal_cols = st.columns(4)
                    with cal_cols[0]:
                        injection_fraction = st.slider(
                            t("saod_ui.injection_fraction_label"),
                            min_value=0.01,
                            max_value=0.30,
                            value=0.05,
                            step=0.01,
                            key="saod2_injection_fraction",
                        )
                    with cal_cols[1]:
                        injection_type_label = st.selectbox(
                            t("saod_ui.injection_type_label"),
                            [
                                "изменить свойство",
                                "поменять значения местами",
                                "заменить SMILES",
                                "добавить конфликтующий дубликат",
                            ],
                            key="saod2_injection_type",
                        )
                    with cal_cols[2]:
                        injection_percent = st.selectbox(
                            t("saod_ui.injection_percent_label"),
                            [10, 20, 50],
                            index=1,
                            key="saod2_injection_percent",
                        )
                    with cal_cols[3]:
                        injection_seed = st.number_input(
                            t("common.random_seed"),
                            min_value=0,
                            max_value=999999,
                            value=42,
                            step=1,
                            key="saod2_injection_seed",
                        )
                    injection_type = {
                        "изменить свойство": "property_increase_percent",
                        "поменять значения местами": "swap_values",
                        "заменить SMILES": "replace_smiles",
                        "добавить конфликтующий дубликат": "conflicting_duplicate",
                    }[injection_type_label]
                    if st.button(t("saod_ui.run_calibration_button"), key="run_saod2_artificial_error_calibration"):
                        with st.spinner(t("saod_ui.calibration_spinner")):
                            cal_source_df, cal_property_col, _ = qspr_transform_activity_values(
                                saod2_df,
                                saod2_property_col,
                                saod2_activity_transform,
                                unit_col=saod2_unit_col,
                                constant_unit=saod2_constant_unit,
                            )
                            injected_df, injected_labels = saod2_core.saod2_inject_artificial_errors(
                                input_df=cal_source_df,
                                smiles_col=saod2_smiles_col,
                                property_col=cal_property_col,
                                fraction=float(injection_fraction),
                                error_type=injection_type,
                                percent=float(injection_percent),
                                random_state=int(injection_seed),
                            )
                            calibration_result = saod2_core.run_saod2_analysis(
                                input_df=injected_df,
                                smiles_col=saod2_smiles_col,
                                property_col=cal_property_col,
                                min_rule_points=saod2_min_rule_points,
                                min_series_points=saod2_min_series_points,
                                min_own_series_points=saod2_min_own_series_points,
                                min_reference_points=saod2_min_reference_points,
                                min_transformation_contexts=saod2_min_transformation_contexts,
                                threshold_mode=saod2_threshold_mode,
                            )
                            calibration_metrics = saod2_core.saod2_evaluate_artificial_error_detection(
                                calibration_result.get("suspicion", pd.DataFrame()),
                                injected_labels,
                            )
                            st.session_state.saod2_calibration_result = {
                                "metrics": calibration_metrics,
                                "labels": injected_labels,
                                "result": calibration_result,
                            }
                    calibration_payload = st.session_state.get("saod2_calibration_result")
                    if isinstance(calibration_payload, dict):
                        metrics_df = calibration_payload.get("metrics", pd.DataFrame())
                        labels_df = calibration_payload.get("labels", pd.DataFrame())
                        if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
                            st.markdown(t("saod_ui.calibration_detection_metrics"))
                            st.dataframe(metrics_df, width="stretch", hide_index=True)
                        if isinstance(labels_df, pd.DataFrame) and not labels_df.empty:
                            st.markdown(t("saod_ui.calibration_modified_records"))
                            st.dataframe(labels_df, width="stretch", hide_index=True)

                st.subheader(t('saod_ui.review_subheader'))

                review_df = saod2_make_review_dataset(
                    original_df=saod2_df,
                    processed=processed,
                    checkability=checkability,
                    suspicion=suspicion
                )

                st.session_state.saod2_review_df = review_df

                col_saod_review_1, col_saod_review_2, col_saod_review_3 = st.columns(3)

                with col_saod_review_1:
                    st.metric(t('saod_ui.metric_total'), len(review_df))

                with col_saod_review_2:
                    n_auto_exclude = int(
                        review_df["SAOD_manual_decision"]
                        .astype(str)
                        .str.lower()
                        .str.startswith(t('saod2_review.manual_exclude').lower())
                        .sum()
                    )
                    st.metric(t('saod_ui.metric_auto_exclude'), n_auto_exclude)

                with col_saod_review_3:
                    st.metric(t('saod_ui.metric_remaining'), len(review_df) - n_auto_exclude)

                with st.expander(t('saod_ui.review_expander'), expanded=False):
                    edited_review_df = st.data_editor(
                        review_df,
                        column_config={
                            "SAOD_manual_decision": st.column_config.SelectboxColumn(
                                t('saod_ui.column_decision'),
                                options=[t('saod2_review.manual_keep'), t('saod2_review.manual_exclude'), t('saod2_review.auto_manual_check')],
                                required=True
                            ),
                            "SAOD_manual_comment": st.column_config.TextColumn(
                                t('saod_ui.column_comment')
                            ),
                        },
                        disabled=[
                            c for c in review_df.columns
                            if c not in ["SAOD_manual_decision", "SAOD_manual_comment"]
                        ],
                        hide_index=True,
                        width="stretch",
                        key="saod2_review_editor"
                    )

                    st.session_state.saod2_review_df = edited_review_df

                report_tables = {
                    "SAOD_review": st.session_state.saod2_review_df,
                    "Original_data": saod2_df.reset_index(drop=True),
                    "Processed": processed,
                    "Checkability": checkability,
                    "Suspicion": suspicion,
                    "Broken_edges": broken_edges,
                    "Rules": rules,
                    "Edge_details": edge_details,
                    "Summary": summary,
                }

                excel_data = saod2_excel_bytes(report_tables)

                st.download_button(
                    t('saod_ui.download_review'),
                    excel_data,
                    "saod2_review_dataset.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

                col_saod_use_1, col_saod_use_2 = st.columns(2)
                cleaning_already_applied = st.session_state.get("saod2_cleaning_applied", False)

                if cleaning_already_applied:
                    st.success(
                        st.session_state.get(
                            "data_source_note",
                            t('saod_ui.cleaning_already_applied')
                        )
                    )
                    st.info(t('saod_ui.reapply_info'))

                col_saod_use_1, col_saod_use_2 = st.columns(2)

                with col_saod_use_1:
                    if st.button(
                        t('saod_ui.use_manual_button'),
                        key="use_saod_manual_cleaned",
                        disabled=cleaning_already_applied
                    ):
                        try:
                            # Сохраняем датасет ДО очистки, чтобы можно было вернуть назад
                            st.session_state.saod2_original_before_cleaning = data.copy()

                            cleaned_df = saod2_filter_dataset_by_review(
                                st.session_state.saod2_review_df,
                                decision_col="SAOD_manual_decision"
                            )
                            cleaning_summary = {
                                "mode": t("saod_ui.cleaning_mode_manual"),
                                "total": int(len(st.session_state.saod2_review_df)),
                                "remaining": int(len(cleaned_df)),
                                "excluded": int(max(len(st.session_state.saod2_review_df) - len(cleaned_df), 0)),
                            }
                            descriptor_preflight_banner = t(
                                "saod_ui.cleaned_dataset_banner",
                                mode=cleaning_summary["mode"],
                                remaining=cleaning_summary["remaining"],
                                excluded=cleaning_summary["excluded"],
                                total=cleaning_summary["total"],
                            )

                            # Главное: делаем очищенный датасет текущим рабочим датасетом
                            cleaned_df = set_current_dataset_after_saod_cleaning(cleaned_df)
                            st.session_state.saod2_cleaned_df = cleaned_df.copy()
                            st.session_state.saod2_cleaning_summary = cleaning_summary
                            st.session_state.saod2_show_cleaning_status = True
                            st.session_state.descriptor_preflight_banner = descriptor_preflight_banner

                            # Ставим флаг, чтобы повторно не резать уже очищенный датасет
                            st.session_state.saod2_cleaning_applied = True

                            st.session_state.data_source_note = t('saod_ui.manual_cleaned_note', count=len(cleaned_df))

                            # Сбрасываем старые дескрипторы и модели
                            cleaned_note = st.session_state.data_source_note
                            reset_analysis_nodes(st.session_state, "standardization", SESSION_DEFAULTS)
                            cleaned_df = set_current_dataset_after_saod_cleaning(cleaned_df)
                            st.session_state.saod2_original_before_cleaning = data.copy()
                            st.session_state.saod2_cleaned_df = cleaned_df.copy()
                            st.session_state.saod2_cleaning_applied = True
                            st.session_state.saod2_cleaning_summary = cleaning_summary
                            st.session_state.saod2_show_cleaning_status = True
                            st.session_state.data_source_note = cleaned_note
                            st.session_state.descriptor_preflight_banner = descriptor_preflight_banner

                            st.success(t('saod_ui.manual_cleaned_success', count=len(cleaned_df)))

                            st.rerun()
                            st.stop()

                        except Exception as e:
                            st.error(t('saod_ui.manual_cleaned_error', error=e))

                with col_saod_use_2:
                    if st.button(
                        t('saod_ui.use_auto_button'),
                        key="use_saod_auto_cleaned",
                        disabled=cleaning_already_applied
                    ):
                        try:
                            # Сохраняем датасет ДО очистки
                            st.session_state.saod2_original_before_cleaning = data.copy()

                            auto_review_df = review_df.copy()

                            auto_review_df["SAOD_manual_decision"] = auto_review_df[
                                "SAOD_auto_recommendation"
                            ].apply(
                                lambda x: t('saod2_review.manual_exclude')
                                if str(x).lower().startswith(t('saod2_review.manual_exclude').lower())
                                or t('saod2_review.auto_check_exclude_conflict').lower() in str(x).lower()
                                else t('saod2_review.manual_keep')
                            )

                            cleaned_df = saod2_filter_dataset_by_review(
                                auto_review_df,
                                decision_col="SAOD_manual_decision"
                            )
                            cleaning_summary = {
                                "mode": t("saod_ui.cleaning_mode_auto"),
                                "total": int(len(auto_review_df)),
                                "remaining": int(len(cleaned_df)),
                                "excluded": int(max(len(auto_review_df) - len(cleaned_df), 0)),
                            }
                            descriptor_preflight_banner = t(
                                "saod_ui.cleaned_dataset_banner",
                                mode=cleaning_summary["mode"],
                                remaining=cleaning_summary["remaining"],
                                excluded=cleaning_summary["excluded"],
                                total=cleaning_summary["total"],
                            )

                            # Главное: делаем очищенный датасет текущим рабочим датасетом
                            cleaned_df = set_current_dataset_after_saod_cleaning(cleaned_df)
                            st.session_state.saod2_review_df = auto_review_df.copy()
                            st.session_state.saod2_cleaned_df = cleaned_df.copy()
                            st.session_state.saod2_cleaning_summary = cleaning_summary
                            st.session_state.saod2_show_cleaning_status = True
                            st.session_state.descriptor_preflight_banner = descriptor_preflight_banner

                            # Флаг защиты от повторного удаления
                            st.session_state.saod2_cleaning_applied = True

                            st.session_state.data_source_note = t('saod_ui.auto_cleaned_note',
                                count=len(cleaned_df),
                                total=len(auto_review_df)
                            )

                            # Сбрасываем старые дескрипторы и модели
                            cleaned_note = st.session_state.data_source_note
                            reset_analysis_nodes(st.session_state, "standardization", SESSION_DEFAULTS)
                            cleaned_df = set_current_dataset_after_saod_cleaning(cleaned_df)
                            st.session_state.saod2_original_before_cleaning = data.copy()
                            st.session_state.saod2_review_df = auto_review_df.copy()
                            st.session_state.saod2_cleaned_df = cleaned_df.copy()
                            st.session_state.saod2_cleaning_applied = True
                            st.session_state.saod2_cleaning_summary = cleaning_summary
                            st.session_state.saod2_show_cleaning_status = True
                            st.session_state.data_source_note = cleaned_note
                            st.session_state.descriptor_preflight_banner = descriptor_preflight_banner

                            st.success(t('saod_ui.auto_cleaned_success',
                                count=len(cleaned_df),
                                total=len(auto_review_df)
                            ))

                            st.rerun()
                            st.stop()

                        except Exception as e:
                            st.error(t('saod_ui.auto_cleaned_error', error=e))

                tab_v2_1, tab_v2_2, tab_v2_3, tab_v2_4, tab_v2_5, tab_v2_6, tab_v2_7, tab_v2_8 = st.tabs([
                    t('saod_tabs.tab_processed'),
                    t('saod_tabs.tab_checkability'),
                    t('saod_tabs.tab_rules'),
                    t('saod_tabs.tab_kitchen'),
                    t('saod_tabs.tab_edge_details'),
                    t('saod_tabs.tab_broken_edges'),
                    t('saod_tabs.tab_suspicious'),
                    t('saod_tabs.tab_uncheckable'),
                ])

                with tab_v2_1:
                    show_markdown_help(t('saod_tabs.help_processed'), os.path.join(HELP_DIR, "saod2_processed.md"), expanded=False)
                    st.caption("Структурные классы и группы описывают состав молекулы и могут сочетаться. "
                               "Класс численного ряда задаётся более строгими правилами; его отсутствие "
                               "не означает, что структура не распознана или у неё нет аналогов.")
                    saod2_show_table(processed)
                    st.download_button(t('saod_tabs.download_processed'), qspr_core.qspr_csv_download_bytes(processed), "saod2_processed.csv", "text/csv")

                with tab_v2_2:
                    show_markdown_help(t('saod_tabs.help_checkability'), os.path.join(HELP_DIR, "saod2_checkability.md"), expanded=False)
                    saod2_show_table(checkability)

                    if not checkability.empty:
                        low_checkability = checkability.copy()

                        if "overall_checkability" in low_checkability.columns:
                            low_checkability = low_checkability[
                                low_checkability["overall_checkability"].isin([
                                    t('saod_checkability.almost_uncheckable'),
                                    t('saod_checkability.weakly_checkable'),
                                    t('saod_checkability.unique_pattern_partially_checkable')
                                ])
                            ].copy()
                        elif "checkability_level" in low_checkability.columns:
                            low_checkability = low_checkability[
                                low_checkability["checkability_level"].isin([
                                    t('saod_checkability.almost_uncheckable'),
                                    t('saod_checkability.weakly_checkable')
                                ])
                            ].copy()

                        low_checkability_vis = saod2_add_smiles_for_visualization(
                            low_checkability,
                            processed
                        )

                        show_saod_molecule_grid(
                            table_df=low_checkability,
                            processed=processed,
                            title=t('saod_tabs.low_checkability_title'),
                            key_prefix="saod_low_checkability_molecules",
                            max_molecules=100
                        )
                    if not checkability.empty:
                        if "overall_checkability" in checkability.columns:
                            check_summary = checkability.groupby("overall_checkability").size().reset_index(name="n_compounds").sort_values("n_compounds", ascending=False)
                        else:
                            check_summary = checkability.groupby("checkability_level").size().reset_index(name="n_compounds").sort_values("n_compounds", ascending=False)
                        st.subheader(t('saod_tabs.checkability_summary'))
                        saod2_show_table(check_summary)

                with tab_v2_3:
                    show_markdown_help(t('saod_tabs.help_rules'), os.path.join(HELP_DIR, "saod2_rules.md"), expanded=False)
                    saod2_show_table(rules)

                    if not rules.empty and "can_be_used_for_checking" in rules.columns:
                        usable_rules = rules[rules["can_be_used_for_checking"] == True].copy()
                        st.subheader(t('saod_tabs.usable_rules'))
                        saod2_show_table(usable_rules)

                with tab_v2_4:
                    show_markdown_help(t('saod_tabs.help_kitchen'), os.path.join(HELP_DIR, "saod2_kitchen.md"), expanded=False)

                    if edge_details.empty:
                        st.info(t('saod_tabs.no_edge_details'))
                    else:
                        edge_counts = edge_details.groupby("edge_label").size().reset_index(name="n").sort_values("n", ascending=False)
                        selected_edge = st.selectbox(t('saod_tabs.select_edge'), edge_counts["edge_label"].tolist(), key="saod2_kitchen_edge_select")

                        with st.expander(t('saod_tabs.edge_explanation_expander'), expanded=False):
                            st.markdown(saod2_core.saod2_edge_kitchen_explanation(edge_details=edge_details, edge_label=selected_edge))

                        st.markdown(t('saod_tabs.delta_plots_title'))
                        col_delta_1, col_delta_2 = st.columns(2)

                        with col_delta_1:
                            fig_delta = saod2_core.saod2_plot_edge_delta(edge_details=edge_details, edge_label=selected_edge)
                            if fig_delta is not None:
                                st.pyplot(fig_delta)
                            else:
                                st.info(t('saod_tabs.insufficient_points_delta'))

                        with col_delta_2:
                            fig_delta_change = saod2_core.saod2_plot_edge_delta_change(edge_details=edge_details, edge_label=selected_edge)
                            if fig_delta_change is not None:
                                st.pyplot(fig_delta_change)
                            else:
                                st.info(t('saod_tabs.insufficient_points_delta_delta'))

                        st.markdown(t('saod_tabs.kitchen_table_title'))
                        kitchen_table = saod2_core.saod2_make_edge_kitchen_table(edge_details=edge_details, edge_label=selected_edge)
                        saod2_show_table(kitchen_table)

                        st.markdown(t('saod_tabs.edge_list_title'))
                        saod2_show_table(edge_counts)

                with tab_v2_5:
                    show_markdown_help(t('saod_tabs.help_edge_details'), os.path.join(HELP_DIR, "saod2_edge_details.md"), expanded=False)
                    saod2_show_table(edge_details)

                    with st.expander(t('saod_tabs.aggregated_edges_expander')):
                        st.info(t('saod_tabs.aggregated_edges_info'))
                        saod2_show_table(edge_table)

                    with st.expander(t('saod_tabs.raw_comparisons_expander')):
                        st.warning(t('saod_tabs.raw_comparisons_info'))
                        saod2_show_table(raw_edge_table)

                with tab_v2_6:
                    show_markdown_help(t('saod_tabs.help_broken_edges'), os.path.join(HELP_DIR, "saod2_broken_edges.md"), expanded=False)
                    if broken_edges.empty:
                        st.success(t('saod_tabs.no_broken_edges'))
                    else:
                        saod2_show_table(broken_edges)

                        broken_mols_rows = []

                        def add_broken_smiles_rows(row, smiles_value, name_value, prop_value, role_value):
                            smiles_text = str(smiles_value).strip()

                            if not smiles_text:
                                return

                            smiles_parts = [
                                s.strip()
                                for s in smiles_text.replace("\n", ";").split(";")
                                if s.strip()
                            ]

                            for smi in smiles_parts:
                                broken_mols_rows.append({
                                    "SMILES": smi,
                                    t('saod_tabs.name_label'): name_value,
                                    t('saod_tabs.property_label'): prop_value,
                                    t('saod_tabs.edge_label_col'): row.get("edge_label", ""),
                                    t('saod_tabs.role_label'): role_value,
                                    t('saod_tabs.break_level_label'): row.get("edge_level", ""),
                                })

                        for _, row in broken_edges.iterrows():
                            add_broken_smiles_rows(
                                row=row,
                                smiles_value=row.get("smiles_a", ""),
                                name_value=row.get("name_a", ""),
                                prop_value=row.get("value_a", np.nan),
                                role_value="A"
                            )

                            add_broken_smiles_rows(
                                row=row,
                                smiles_value=row.get("smiles_b", ""),
                                name_value=row.get("name_b", ""),
                                prop_value=row.get("value_b", np.nan),
                                role_value="B"
                            )

                        broken_mols_df = pd.DataFrame(broken_mols_rows)

                        if not broken_mols_df.empty:
                            broken_mols_df = broken_mols_df.drop_duplicates(
                                subset=["SMILES", t('saod_tabs.role_label'), t('saod_tabs.property_label')],
                                keep="first"
                            ).reset_index(drop=True)

                            broken_mols_df.insert(0, t('saod_tabs.number_col'), range(1, len(broken_mols_df) + 1))

                            show_molecule_grid_from_table(
                                table_df=broken_mols_df,
                                title=t('saod_tabs.broken_structures_title'),
                                target_col=t('saod_tabs.property_label'),
                                smiles_col="SMILES",
                                max_molecules=100,
                                key_prefix="saod_broken_rule_molecules"
                            )

                with tab_v2_7:
                    show_markdown_help(t('saod_tabs.help_suspicious'), os.path.join(HELP_DIR, "saod2_suspicion.md"), expanded=False)
                    saod2_show_table(suspicion)

                    if not suspicion.empty:
                        suspicious_only = suspicion[suspicion["final_status"].isin([
                            t('saod_suspicion.status_needs_check'),
                            t('saod_suspicion.status_highly_suspicious'),
                            t('saod_suspicion.status_critical'),
                            saod2_core.SAOD_STATUS_STEP_REVIEW,
                        ])].copy()
                        if not suspicious_only.empty:
                            st.subheader(t('saod_tabs.manual_check_subheader'))
                            saod2_show_table(suspicious_only)

                            suspicious_vis = saod2_add_smiles_for_visualization(
                                suspicious_only,
                                processed
                            )

                            show_saod_molecule_grid(
                                table_df=suspicious_only,
                                processed=processed,
                                title=t('saod_tabs.suspicious_structures_title'),
                                key_prefix="saod_suspicious_molecules",
                                max_molecules=100
                            )

                with tab_v2_8:
                    show_markdown_help(t('saod_tabs.help_uncheckable'), os.path.join(HELP_DIR, "saod2_uncheckable.md"), expanded=False)

                    if checkability.empty:
                        st.info(t('saod_tabs.no_data'))
                    else:
                        if "overall_checkability" in checkability.columns:
                            isolated = checkability[checkability["overall_checkability"].isin([
                                t('saod_checkability.almost_uncheckable'),
                                t('saod_checkability.unique_pattern_partially_checkable'),
                                t('saod_checkability.weakly_checkable')
                            ])].copy()
                        else:
                            isolated = checkability[checkability["checkability_level"] == t('saod_checkability.almost_uncheckable')].copy()

                        if isolated.empty:
                            st.success(t('saod_tabs.no_isolated'))
                        else:
                            st.warning(t('saod_tabs.isolated_warning'))
                            saod2_show_table(isolated)

                            isolated_vis = saod2_add_smiles_for_visualization(
                                isolated,
                                processed
                            )

                            show_saod_molecule_grid(
                                table_df=isolated,
                                processed=processed,
                                title=t('saod_tabs.isolated_structures_title'),
                                key_prefix="saod_uncheckable_molecules",
                                max_molecules=100
                            )

# ------------------------------------------------------------------
# Spectra module UI
spectra_expander_should_be_open = (
    st.session_state.get("keep_spectra_expander_open", False)
    or isinstance(st.session_state.get("spectral_descriptors_df"), pd.DataFrame)
    or st.session_state.get("spectral_descriptors_transferred_ready", False)
    or st.session_state.get("pending_qspr_descriptor_bundle_ready", False)
)


descriptor_preflight_banner = str(st.session_state.get("descriptor_preflight_banner", "") or "").strip()
if descriptor_preflight_banner:
    st.success(descriptor_preflight_banner)
    st.caption(t("saod_ui.cleaned_dataset_next_step"))
else:
    saod2_cleaning_summary = st.session_state.get("saod2_cleaning_summary")
    saod2_cleaning_applied = bool(st.session_state.get("saod2_cleaning_applied", False))
    saod2_cleaned_for_banner = st.session_state.get("saod2_cleaned_df")
    saod2_note_for_banner = str(st.session_state.get("data_source_note", ""))
    saod2_cleaning_status_available = (
        saod2_cleaning_applied
        or isinstance(saod2_cleaned_for_banner, pd.DataFrame)
        or "SAOD" in saod2_note_for_banner.upper()
    )
    if saod2_cleaning_status_available and isinstance(saod2_cleaning_summary, dict):
        st.success(
            t(
                "saod_ui.cleaned_dataset_banner",
                mode=saod2_cleaning_summary.get("mode", ""),
                remaining=int(saod2_cleaning_summary.get("remaining", len(data)) or 0),
                excluded=int(saod2_cleaning_summary.get("excluded", 0) or 0),
                total=int(saod2_cleaning_summary.get("total", len(data)) or 0),
            )
        )
        st.caption(t("saod_ui.cleaned_dataset_next_step"))
    elif saod2_cleaning_status_available:
        remaining_for_banner = (
            len(saod2_cleaned_for_banner)
            if isinstance(saod2_cleaned_for_banner, pd.DataFrame)
            else len(data)
        )
        st.success(
            t(
                "saod_ui.cleaned_dataset_banner_fallback",
                remaining=int(remaining_for_banner),
            )
        )
        st.caption(t("saod_ui.cleaned_dataset_next_step"))

st.header(t("feature_sources.header"))
st.caption(t("feature_sources.caption"))
render_module_explanation("feature_sources")

def render_spectra_descriptor_workbench():
    st.subheader(t('spectra.expander_title'))

    show_markdown_help(
        t('spectra.help_search'),
        os.path.join(HELP_DIR, "spectra_search_help.md"),
        expanded=False
    )

    if qspr_is_online_mode():
        with st.expander(t('spectra.import_expander'), expanded=False):
            qspr_online_lock_notice("Local spectral bank import")
            st.file_uploader(
                t('spectra.import_file_uploader'),
                type=["jdx", "dx", "json", "txt", "csv"],
                accept_multiple_files=True,
                disabled=True,
                key="local_spectra_import_files_online_disabled"
            )
            st.button(
                t('spectra.import_button'),
                key="run_local_spectra_import_online_disabled",
                disabled=True,
            )

    elif is_admin():
        with st.expander(t('spectra.import_expander'), expanded=False):
            st.markdown(t('spectra.import_section1_title'))

            st.caption(t('spectra.import_caption'))

            uploaded_spectrum_files = st.file_uploader(
                t('spectra.import_file_uploader'),
                type=["jdx", "dx", "json", "txt", "csv"],
                accept_multiple_files=True,
                key="local_spectra_import_files"
            )

            local_import_type = st.selectbox(
                t('spectra.import_type_select'),
                ["auto", "IR", "Mass"],
                index=0,
                key="local_spectra_import_type"
            )

            overwrite_existing = st.checkbox(
                t('spectra.import_overwrite_checkbox'),
                value=False,
                key="local_spectra_overwrite_existing"
            )

            st.caption(t('spectra.import_caption2'))

            if uploaded_spectrum_files and st.button(
                t('spectra.import_button'),
                key="run_local_spectra_import"
            ):
                import_rows = []

                temp_import_dir = os.path.join(
                    SPECTRA_BANK_DIR,
                    "_tmp_local_import"
                )

                os.makedirs(temp_import_dir, exist_ok=True)

                for uploaded_file in uploaded_spectrum_files:
                    safe_uploaded_name = spectra_core_module.spectra_safe_filename_part(
                        uploaded_file.name
                    )

                    temp_path = os.path.join(
                        temp_import_dir,
                        safe_uploaded_name
                    )

                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    result = spectra_core_module.spectra_import_local_spectrum_file(
                        filepath=temp_path,
                        spectrum_type=local_import_type,
                        compound_hint=None,
                        overwrite_existing=overwrite_existing
                    )

                    record = result.get("record") or {}

                    import_rows.append({
                        t('spectra.import_col_file'): uploaded_file.name,
                        t('spectra.import_col_status'): result.get("status", ""),
                        t('spectra.import_col_message'): result.get("message", ""),
                        "spectrum_id": record.get("spectrum_id", ""),
                        t('spectra.import_col_spectrum_type'): record.get("spectrum_type", ""),
                        "InChIKey": record.get("inchikey", ""),
                        t('spectra.import_col_name'): record.get("name", ""),
                        t('spectra.import_col_points'): record.get("n_points_processed", ""),
                        "processed_file": record.get("processed_file", ""),
                    })

                import_report_df = pd.DataFrame(import_rows)

                st.dataframe(
                    import_report_df,
                    width="stretch",
                    hide_index=True
                )

                st.download_button(
                    t('spectra.import_download_report'),
                    import_report_df.to_csv(index=False).encode("utf-8-sig"),
                    "local_spectra_import_report.csv",
                    "text/csv",
                    key="download_local_spectra_import_report"
                )

            st.divider()

            st.markdown(t('spectra.reindex_section_title'))

            st.caption(t('spectra.reindex_caption'))

            st.code(
                f"IR:   {SPECTRA_IR_RAW_DIR}\n"
                f"Mass: {SPECTRA_MASS_RAW_DIR}",
                language="text"
            )

            col_reindex_1, col_reindex_2, col_reindex_3 = st.columns(3)

            with col_reindex_1:
                reindex_ir = st.checkbox(
                    t('spectra.reindex_ir_checkbox'),
                    value=True,
                    key="reindex_existing_ir_raw"
                )

            with col_reindex_2:
                reindex_mass = st.checkbox(
                    t('spectra.reindex_mass_checkbox'),
                    value=True,
                    key="reindex_existing_mass_raw"
                )

            with col_reindex_3:
                reindex_recursive = st.checkbox(
                    t('spectra.reindex_recursive_checkbox'),
                    value=False,
                    key="reindex_existing_raw_recursive"
                )

            if st.button(
                t('spectra.reindex_button'),
                key="run_reindex_existing_raw_spectra"
            ):
                reindex_report_df = spectra_core_module.spectra_reindex_existing_raw_spectra(
                    scan_ir=reindex_ir,
                    scan_mass=reindex_mass,
                    overwrite_existing=overwrite_existing,
                    recursive=reindex_recursive
                )

                st.dataframe(
                    reindex_report_df,
                    width="stretch",
                    hide_index=True
                )

                n_added = int(
                    (reindex_report_df["status"] == "imported_local").sum()
                )

                n_existing = int(
                    (
                        (reindex_report_df["status"] == "already_registered")
                        | (reindex_report_df["status"] == "already_in_bank")
                    ).sum()
                )

                n_failed = len(reindex_report_df) - n_added - n_existing

                col_r_1, col_r_2, col_r_3 = st.columns(3)

                with col_r_1:
                    st.metric(t('spectra.reindex_metric_added'), n_added)

                with col_r_2:
                    st.metric(t('spectra.reindex_metric_existing'), n_existing)

                with col_r_3:
                    st.metric(t('spectra.reindex_metric_failed'), n_failed)

                st.download_button(
                    t('spectra.reindex_download_report'),
                    reindex_report_df.to_csv(index=False).encode("utf-8-sig"),
                    "raw_jdx_reindex_report.csv",
                    "text/csv",
                    key="download_raw_jdx_reindex_report"
                )


    else:
        st.info(
            t("spectra.auto_bank_info")
        )

    spectra_index = spectra_core_module.spectra_load_index()

    if spectra_index.empty:
        st.info(t('spectra.bank_empty'))
    else:
        idx = spectra_index.copy()

        required_spectra_cols = [
            "spectrum_type",
            "phase",
            "source",
            "source_database",
            "status",
            "active",
            "intensity_type",
            "sample_type",
            "spectrum_id",
            "inchikey",
            "canonical_smiles",
            "processed_file",
        ]

        for col in required_spectra_cols:
            if col not in idx.columns:
                idx[col] = ""

        idx["spectrum_type"] = idx["spectrum_type"].astype(str).str.strip()
        idx["phase"] = idx["phase"].astype(str).str.strip()
        idx["source"] = idx["source"].astype(str).str.strip()
        idx["source_database"] = idx["source_database"].astype(str).str.strip()
        idx["status"] = idx["status"].astype(str).str.strip()
        idx["active"] = idx["active"].astype(str).str.strip().str.lower()
        idx["intensity_type"] = idx["intensity_type"].astype(str).str.strip()
        idx["sample_type"] = idx["sample_type"].astype(str).str.strip()

        # Нормализация пустых значений.
        idx["spectrum_type"] = idx["spectrum_type"].replace("", "unknown")
        idx["phase"] = idx["phase"].replace("", "unknown")
        idx["source"] = idx["source"].replace("", "unknown")
        idx["source_database"] = idx["source_database"].replace("", "unknown")
        idx["status"] = idx["status"].replace("", "unknown")
        idx["intensity_type"] = idx["intensity_type"].replace("", "unknown")
        idx["sample_type"] = idx["sample_type"].replace("", "unknown")

        # Нормализация типа спектра.
        idx["_spectrum_type_norm"] = idx["spectrum_type"].apply(
            spectra_core_module.spectra_normalize_spectrum_type
        )

        # Нормализация фазы / состояния образца.
        # Функция spectral_normalize_phase_value уже есть в spectra_core.py.
        try:
            idx["_phase_norm"] = idx["phase"].apply(spectra_core_module.spectral_normalize_phase_value)
        except Exception:
            idx["_phase_norm"] = idx["phase"].astype(str).str.lower().replace("", "unknown")

        active_values = ["true", "1", "yes", "y", "да", "active", ""]
        active_mask = idx["active"].isin(active_values)
        idx_active = idx[active_mask].copy()

        ir_count = int((idx_active["_spectrum_type_norm"] == "IR").sum())
        mass_count = int((idx_active["_spectrum_type_norm"] == "Mass").sum())
        other_count = int(len(idx_active) - ir_count - mass_count)

        st.write(t('spectra.bank_summary',
            total=len(idx),
            active=len(idx_active),
            ir=ir_count,
            mass=mass_count,
            other=other_count
        ))

        if not is_admin():
            st.subheader(t("spectra.bank_subheader"))
            status_text = t("spectra.connected") if len(idx_active) > 0 else t("spectra.not_connected")
            st.markdown(
                t("spectra.user_bank_status_markdown", count=len(idx_active), status=status_text)
            )

        # ------------------------------------------------------------
        # Объединённая сводка spectra_bank:
        # фазы, типы спектров, источники, интенсивность, статусы

        with st.expander(t('spectra.summary_expander'), expanded=False):
            st.caption(t('spectra.summary_caption'))

            if idx_active.empty:
                st.info(t('spectra.no_active_spectra'))
            else:
                phase_order = [
                    "gas",
                    "liquid",
                    "solution",
                    "film",
                    "solid",
                    "kbr",
                    "nujol",
                    "unknown",
                ]

                # ----------------------------------------------------
                # 1. Быстрые счётчики фаз

                phase_counts = (
                    idx_active
                    .groupby("_phase_norm")
                    .size()
                    .reset_index(name=t('spectra.phase_count_col'))
                    .rename(columns={"_phase_norm": t('spectra.phase_state_col')})
                )

                phase_pivot = (
                    idx_active
                    .pivot_table(
                        index="_phase_norm",
                        columns="_spectrum_type_norm",
                        values="spectrum_id",
                        aggfunc="count",
                        fill_value=0
                    )
                    .reset_index()
                    .rename(columns={"_phase_norm": t('spectra.phase_state_col')})
                )

                phase_summary = phase_counts.merge(
                    phase_pivot,
                    on=t('spectra.phase_state_col'),
                    how="left"
                )

                for col in ["IR", "Mass"]:
                    if col not in phase_summary.columns:
                        phase_summary[col] = 0

                known_cols = [t('spectra.phase_state_col'), t('spectra.phase_count_col'), "IR", "Mass"]
                extra_type_cols = [
                    c for c in phase_summary.columns
                    if c not in known_cols
                ]

                if extra_type_cols:
                    phase_summary[t('spectra.phase_other_col')] = phase_summary[extra_type_cols].sum(axis=1)
                else:
                    phase_summary[t('spectra.phase_other_col')] = 0

                phase_summary["_sort"] = phase_summary[t('spectra.phase_state_col')].apply(
                    lambda x: phase_order.index(x) if x in phase_order else 999
                )

                phase_summary = (
                    phase_summary
                    .sort_values(["_sort", t('spectra.phase_count_col')], ascending=[True, False])
                    .drop(columns=["_sort"] + extra_type_cols, errors="ignore")
                    .reset_index(drop=True)
                )

                phase_metric_values = {
                    row[t('spectra.phase_state_col')]: int(row[t('spectra.phase_count_col')])
                    for _, row in phase_summary.iterrows()
                }

                st.markdown(t('spectra.phase_title'))

                col_phase_1, col_phase_2, col_phase_3, col_phase_4 = st.columns(4)

                with col_phase_1:
                    st.metric(t("spectra.phase_gas"), phase_metric_values.get("gas", 0))

                with col_phase_2:
                    st.metric(t("spectra.phase_liquid"), phase_metric_values.get("liquid", 0))

                with col_phase_3:
                    st.metric(
                        t("spectra.phase_solution_film"),
                        phase_metric_values.get("solution", 0)
                        + phase_metric_values.get("film", 0)
                    )

                with col_phase_4:
                    st.metric(
                        t("spectra.phase_solid_kbr_nujol"),
                        (
                            phase_metric_values.get("solid", 0)
                            + phase_metric_values.get("kbr", 0)
                            + phase_metric_values.get("nujol", 0)
                        )
                    )

                st.dataframe(
                    phase_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 2. Тип спектра × фаза

                st.markdown(t('spectra.type_phase_title'))

                phase_type_summary = (
                    idx_active
                    .groupby(["_spectrum_type_norm", "_phase_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "_spectrum_type_norm": t('spectra.type_col'),
                        "_phase_norm": t('spectra.phase_state_col')
                    })
                    .sort_values([t('spectra.type_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    phase_type_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 3. Типы спектров

                st.markdown(t('spectra.types_title'))

                type_summary = (
                    idx_active
                    .groupby("_spectrum_type_norm")
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={"_spectrum_type_norm": t('spectra.type_col')})
                    .sort_values(t('spectra.count_col'), ascending=False)
                )

                st.dataframe(
                    type_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 4. Источник × тип спектра

                st.markdown(t('spectra.sources_title'))

                source_type_summary = (
                    idx_active
                    .groupby(["source", "_spectrum_type_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "source": t('spectra.source_col'),
                        "_spectrum_type_norm": t('spectra.type_col')
                    })
                    .sort_values([t('spectra.source_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    source_type_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 5. База-источник × тип спектра

                st.markdown(t('spectra.source_databases_title'))

                source_database_summary = (
                    idx_active
                    .groupby(["source_database", "_spectrum_type_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "source_database": t('spectra.source_database_col'),
                        "_spectrum_type_norm": t('spectra.type_col')
                    })
                    .sort_values([t('spectra.source_database_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    source_database_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 6. Тип интенсивности × тип спектра

                st.markdown(t('spectra.intensity_title'))

                intensity_summary = (
                    idx_active
                    .groupby(["intensity_type", "_spectrum_type_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "intensity_type": t('spectra.intensity_col'),
                        "_spectrum_type_norm": t('spectra.type_col')
                    })
                    .sort_values([t('spectra.intensity_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    intensity_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 7. Sample type × тип спектра

                st.markdown(t('spectra.sample_type_title'))

                sample_type_summary = (
                    idx_active
                    .groupby(["sample_type", "_spectrum_type_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "sample_type": t('spectra.sample_type_col'),
                        "_spectrum_type_norm": t('spectra.type_col')
                    })
                    .sort_values([t('spectra.sample_type_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    sample_type_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 8. Статусы всех записей, не только активных

                st.markdown(t('spectra.status_title'))

                status_summary = (
                    idx
                    .groupby(["status", "_spectrum_type_norm"])
                    .size()
                    .reset_index(name=t('spectra.count_col'))
                    .rename(columns={
                        "status": t('spectra.status_col'),
                        "_spectrum_type_norm": t('spectra.type_col')
                    })
                    .sort_values([t('spectra.status_col'), t('spectra.count_col')], ascending=[True, False])
                )

                st.dataframe(
                    status_summary,
                    width="stretch",
                    hide_index=True
                )

                # ----------------------------------------------------
                # 9. Скачать все сводки одним CSV

                combined_summary_tables = []

                phase_summary_export = phase_summary.copy()
                phase_summary_export.insert(0, t('spectra.export_section'), t('spectra.export_phases'))
                combined_summary_tables.append(phase_summary_export)

                phase_type_export = phase_type_summary.copy()
                phase_type_export.insert(0, t('spectra.export_section'), t('spectra.export_type_phase'))
                combined_summary_tables.append(phase_type_export)

                type_summary_export = type_summary.copy()
                type_summary_export.insert(0, t('spectra.export_section'), t('spectra.export_types'))
                combined_summary_tables.append(type_summary_export)

                source_type_export = source_type_summary.copy()
                source_type_export.insert(0, t('spectra.export_section'), t('spectra.export_sources'))
                combined_summary_tables.append(source_type_export)

                source_database_export = source_database_summary.copy()
                source_database_export.insert(0, t('spectra.export_section'), t('spectra.export_databases'))
                combined_summary_tables.append(source_database_export)

                intensity_export = intensity_summary.copy()
                intensity_export.insert(0, t('spectra.export_section'), t('spectra.export_intensity'))
                combined_summary_tables.append(intensity_export)

                sample_type_export = sample_type_summary.copy()
                sample_type_export.insert(0, t('spectra.export_section'), t('spectra.export_sample_type'))
                combined_summary_tables.append(sample_type_export)

                status_export = status_summary.copy()
                status_export.insert(0, t('spectra.export_section'), t('spectra.export_status'))
                combined_summary_tables.append(status_export)

                spectra_summary_export = pd.concat(
                    combined_summary_tables,
                    ignore_index=True,
                    sort=False
                )

                csv_spectra_summary = qspr_core.qspr_csv_download_bytes(spectra_summary_export)

                st.download_button(
                    t('spectra.download_combined_summary'),
                    csv_spectra_summary,
                    "spectra_bank_combined_summary.csv",
                    "text/csv",
                    key="download_spectra_combined_summary"
                )

    if is_admin() and st.checkbox(t('spectra.show_index_checkbox'), key="show_spectra_index"):
        if spectra_index.empty:
            st.info(t('spectra.index_empty'))
        else:
            st.dataframe(spectra_index, width="stretch")

    current_df = data.copy()

    compounds_for_search = spectra_core_module.spectra_prepare_compounds_from_df(
        current_df,
        smiles_col=smiles_col_current
    )

    if is_admin():
        st.subheader(t('spectra.search_settings'))
        st.markdown(t('spectra.spectrum_types_title'))

        col_type_1, col_type_2, col_type_spacer = st.columns([1, 1, 6])

        with col_type_1:
            search_ir = st.checkbox(t('spectra.checkbox_ir'), value=True, key="spectra_type_ir")

        with col_type_2:
            search_mass = st.checkbox(
                t('spectra.checkbox_mass'),
                value=True,
                key="spectra_type_mass",
            )

        selected_spectrum_types = []

        if search_ir:
            selected_spectrum_types.append("IR")

        if search_mass:
            selected_spectrum_types.append("Mass")

        if not selected_spectrum_types:
            st.warning(t('spectra.warning_select_type'))
        else:
            st.caption(t('spectra.types_for_search', types=" + ".join(selected_spectrum_types)))
    else:
        search_ir = True
        search_mass = True
        selected_spectrum_types = ["IR", "Mass"]
        st.subheader(t("spectra.suitable_spectra_title"))
        st.caption(t("spectra.auto_bank_check_caption"))

    # Быстрая проверка spectra_bank без тысяч повторных чтений spectra_index.csv

    ir_statuses = []
    mass_statuses = []
    overall_statuses = []

    index_fast = spectra_index.copy()

    if index_fast is None or index_fast.empty:
        index_fast = pd.DataFrame(columns=[
            "inchikey",
            "canonical_smiles",
            "spectrum_type",
            "active"
        ])

    for col in ["inchikey", "canonical_smiles", "spectrum_type", "active"]:
        if col not in index_fast.columns:
            index_fast[col] = ""

    index_fast["inchikey"] = index_fast["inchikey"].astype(str).str.strip()
    index_fast["canonical_smiles"] = index_fast["canonical_smiles"].astype(str).str.strip()
    index_fast["spectrum_type"] = index_fast["spectrum_type"].astype(str).str.strip()
    index_fast["active"] = index_fast["active"].astype(str).str.strip()

    index_fast["_spectrum_type_norm"] = index_fast["spectrum_type"].apply(
        spectra_core_module.spectra_normalize_spectrum_type
    )

    active_values = ["true", "1", "yes", "y", "да", "active", ""]
    index_fast["_active_norm"] = (
        index_fast["active"]
        .astype(str)
        .str.lower()
        .isin(active_values)
    )

    index_fast = index_fast[index_fast["_active_norm"]].copy()

    ir_bank = index_fast[index_fast["_spectrum_type_norm"] == "IR"].copy()
    mass_bank = index_fast[index_fast["_spectrum_type_norm"] == "Mass"].copy()

    ir_inchikey_set = set(ir_bank["inchikey"].dropna().astype(str).str.strip())
    ir_smiles_set = set(ir_bank["canonical_smiles"].dropna().astype(str).str.strip())

    mass_inchikey_set = set(mass_bank["inchikey"].dropna().astype(str).str.strip())
    mass_smiles_set = set(mass_bank["canonical_smiles"].dropna().astype(str).str.strip())

    for _, row in compounds_for_search.iterrows():
        inchikey_value = str(row.get("inchikey", "")).strip()
        canonical_smiles_value = str(row.get("canonical_smiles", "")).strip()

        existing_ir = (
            inchikey_value in ir_inchikey_set
            or canonical_smiles_value in ir_smiles_set
        )

        existing_mass = (
            inchikey_value in mass_inchikey_set
            or canonical_smiles_value in mass_smiles_set
        )

        ir_status = t('spectra.status_has_ir') if existing_ir else t('spectra.status_no_ir')
        mass_status = t('spectra.status_has_mass') if existing_mass else t('spectra.status_no_mass')

        ir_statuses.append(ir_status)
        mass_statuses.append(mass_status)

        if existing_ir and existing_mass:
            overall_statuses.append(t('spectra.status_both'))
        elif existing_ir:
            overall_statuses.append(t('spectra.status_only_ir'))
        elif existing_mass:
            overall_statuses.append(t('spectra.status_only_mass'))
        else:
            overall_statuses.append(t('spectra.status_none'))

    compounds_for_search["IR_status"] = ir_statuses
    compounds_for_search["Mass_status"] = mass_statuses
    compounds_for_search["spectrum_bank_status"] = overall_statuses

    st.subheader(t('spectra.coverage_subheader'))

    ir_available = int((compounds_for_search["IR_status"] == t('spectra.status_has_ir')).sum())
    mass_available = int((compounds_for_search["Mass_status"] == t('spectra.status_has_mass')).sum())

    if selected_spectrum_types == ["IR"]:
        spectra_available = ir_available
        spectra_missing = len(compounds_for_search) - ir_available
    elif selected_spectrum_types == ["Mass"]:
        spectra_available = mass_available
        spectra_missing = len(compounds_for_search) - mass_available
    else:
        both_available = int(
            (
                (compounds_for_search["IR_status"] == t('spectra.status_has_ir')) &
                (compounds_for_search["Mass_status"] == t('spectra.status_has_mass'))
            ).sum()
        )
        spectra_available = both_available
        spectra_missing = len(compounds_for_search) - both_available

    coverage_percent = (
        spectra_available / len(compounds_for_search) * 100
        if len(compounds_for_search) > 0
        else 0
    )

    col_cov1, col_cov2, col_cov3, col_cov4 = st.columns(4)

    with col_cov1:
        st.metric(t('spectra.metric_total'), len(compounds_for_search))

    with col_cov2:
        st.metric(t('spectra.metric_has_ir'), ir_available)

    with col_cov3:
        st.metric(t('spectra.metric_has_mass'), mass_available)

    if selected_spectrum_types == ["IR"]:
        missing_label = t('spectra.missing_ir')
    elif selected_spectrum_types == ["Mass"]:
        missing_label = t('spectra.missing_mass')
    else:
        missing_label = t('spectra.missing_both')

    with col_cov4:
        st.metric(missing_label, spectra_missing)

    st.progress(min(coverage_percent / 100, 1.0))
    if selected_spectrum_types == ["IR"]:
        coverage_label = t('spectra.coverage_ir')
    elif selected_spectrum_types == ["Mass"]:
        coverage_label = t('spectra.coverage_mass')
    else:
        coverage_label = t('spectra.coverage_both')

    st.caption(t('spectra.coverage_percent', label=coverage_label, percent=coverage_percent))

    with st.expander(t('spectra.show_compounds_expander'), expanded=False):
        st.caption(t('spectra.compact_caption'))

        compact_cols = [
            "row_index",
            "input_smiles",
            "structure_status",
            "IR_status",
            "Mass_status",
            "spectrum_bank_status",
        ]

        compact_cols = [
            col for col in compact_cols
            if col in compounds_for_search.columns
        ]

        compact_view = compounds_for_search[compact_cols].copy()

        if "row_index" in compact_view.columns:
            compact_view = compact_view.rename(columns={"row_index": t('spectra.col_row')})
            compact_view[t('spectra.col_row')] = compact_view[t('spectra.col_row')] + 1

        compact_view = compact_view.rename(columns={
            "input_smiles": t('spectra.col_smiles'),
            "structure_status": t('spectra.col_structure'),
            "IR_status": t('spectra.col_ir'),
            "Mass_status": t('spectra.col_mass'),
            "spectrum_bank_status": t('spectra.col_spectrum_status'),
        })

        st.dataframe(
            compact_view,
            width="stretch",
            hide_index=True
        )

        details_df = compounds_for_search.copy()

        try:
            debug_index = spectra_core_module.spectra_load_index()

            for col in [
                "inchikey",
                "canonical_smiles",
                "spectrum_type",
                "active",
                "raw_file",
                "processed_file",
            ]:
                if col not in debug_index.columns:
                    debug_index[col] = ""

            debug_index["inchikey"] = (
                debug_index["inchikey"]
                .astype(str)
                .str.strip()
            )

            debug_index["canonical_smiles"] = (
                debug_index["canonical_smiles"]
                .astype(str)
                .str.strip()
            )

            debug_index["_spectrum_type_norm"] = (
                debug_index["spectrum_type"]
                .astype(str)
                .apply(spectra_core_module.spectra_normalize_spectrum_type)
            )

            active_values_debug = [
                "true",
                "1",
                "yes",
                "y",
                "да",
                "active",
                "",
                "nan",
                "none",
            ]

            debug_index["_active_norm"] = (
                debug_index["active"]
                .astype(str)
                .str.strip()
                .str.lower()
                .isin(active_values_debug)
            )

            debug_index_active = debug_index[
                debug_index["_active_norm"]
            ].copy()

            debug_ir = debug_index_active[
                debug_index_active["_spectrum_type_norm"] == "IR"
            ].copy()

            debug_mass = debug_index_active[
                debug_index_active["_spectrum_type_norm"] == "Mass"
            ].copy()

            ir_inchikeys = set(
                debug_ir["inchikey"]
                .astype(str)
                .str.strip()
                .replace("", np.nan)
                .dropna()
                .tolist()
            )

            ir_smiles = set(
                debug_ir["canonical_smiles"]
                .astype(str)
                .str.strip()
                .replace("", np.nan)
                .dropna()
                .tolist()
            )

            mass_inchikeys = set(
                debug_mass["inchikey"]
                .astype(str)
                .str.strip()
                .replace("", np.nan)
                .dropna()
                .tolist()
            )

            mass_smiles = set(
                debug_mass["canonical_smiles"]
                .astype(str)
                .str.strip()
                .replace("", np.nan)
                .dropna()
                .tolist()
            )

            if "inchikey" in details_df.columns:
                details_df["matches_IR_by_inchikey"] = (
                    details_df["inchikey"]
                    .astype(str)
                    .str.strip()
                    .isin(ir_inchikeys)
                )

                details_df["matches_Mass_by_inchikey"] = (
                    details_df["inchikey"]
                    .astype(str)
                    .str.strip()
                    .isin(mass_inchikeys)
                )
            else:
                details_df["matches_IR_by_inchikey"] = False
                details_df["matches_Mass_by_inchikey"] = False

            if "canonical_smiles" in details_df.columns:
                details_df["matches_IR_by_smiles"] = (
                    details_df["canonical_smiles"]
                    .astype(str)
                    .str.strip()
                    .isin(ir_smiles)
                )

                details_df["matches_Mass_by_smiles"] = (
                    details_df["canonical_smiles"]
                    .astype(str)
                    .str.strip()
                    .isin(mass_smiles)
                )
            else:
                details_df["matches_IR_by_smiles"] = False
                details_df["matches_Mass_by_smiles"] = False

            details_df["spectra_index_active_IR_records"] = len(debug_ir)
            details_df["spectra_index_active_Mass_records"] = len(debug_mass)

        except Exception as e:
            details_df["spectra_index_diagnostics_error"] = str(e)

        csv_details = details_df.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            t('spectra.download_details_csv'),
            csv_details,
            "current_dataset_spectra_status_details.csv",
            "text/csv",
            key="download_current_dataset_spectra_status_details"
        )

    matched_spectra_rows = []

    if not index_fast.empty and not compounds_for_search.empty:
        matched_index = index_fast.copy()

        for col in ["spectrum_id", "phase", "source", "source_database"]:
            if col not in matched_index.columns:
                matched_index[col] = ""

        for _, compound_row in compounds_for_search.iterrows():
            input_smiles = str(compound_row.get("input_smiles", "")).strip()
            canonical_smiles_value = str(compound_row.get("canonical_smiles", "")).strip()
            inchikey_value = str(compound_row.get("inchikey", "")).strip()

            try:
                row_number = int(compound_row.get("row_index", 0)) + 1
            except Exception:
                row_number = ""

            match_mask = pd.Series(False, index=matched_index.index)

            if inchikey_value:
                match_mask = match_mask | (
                    matched_index["inchikey"].astype(str).str.strip() == inchikey_value
                )

            if canonical_smiles_value:
                match_mask = match_mask | (
                    matched_index["canonical_smiles"].astype(str).str.strip() == canonical_smiles_value
                )

            compound_matches = matched_index[
                match_mask
                & matched_index["_spectrum_type_norm"].isin(selected_spectrum_types)
            ].copy()

            for _, spectrum_row in compound_matches.iterrows():
                source_value = str(spectrum_row.get("source_database", "")).strip()

                if not source_value or source_value.lower() in ["nan", "none", "unknown"]:
                    source_value = str(spectrum_row.get("source", "")).strip()

                matched_spectra_rows.append({
                    "Строка": row_number,
                    "SMILES": input_smiles or canonical_smiles_value,
                    "InChIKey": inchikey_value,
                    "Тип спектра": spectrum_row.get("_spectrum_type_norm", ""),
                    "ID спектра": spectrum_row.get("spectrum_id", ""),
                    "Фаза": spectrum_row.get("phase", ""),
                    "Источник": source_value,
                })

    matched_spectra_df = pd.DataFrame(matched_spectra_rows)

    if not is_admin():
        st.subheader(t("spectra.matched_spectra_title"))

        if matched_spectra_df.empty:
            st.info(t("spectra.no_matched_spectra"))
        else:
            st.dataframe(
                matched_spectra_df,
                width="stretch",
                hide_index=True
            )

            matched_csv = matched_spectra_df.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                t("spectra.download_matched_csv"),
                matched_csv,
                "matched_augur_spectra.csv",
                "text/csv",
                key="download_matched_augur_spectra_csv"
            )

    if is_admin():
        st.markdown(t('spectra.search_in_title'))

        st.caption(t('spectra.search_cascade'))

        st.markdown(t('spectra.main_sources_title'))

        col_src_1, col_src_2 = st.columns(2)

        with col_src_1:
            use_local_bank = st.checkbox(
                t('spectra.source_local_bank'),
                value=True,
                key="spectra_use_local_bank"
            )

            use_nist = st.checkbox(
                t('spectra.source_nist'),
                value=True,
                key="spectra_use_nist"
            )

            use_mona_mass = st.checkbox(
                t('spectra.source_mona'),
                value=True,
                key="spectra_use_mona_mass",
                help=t('spectra.source_mona_help')
            )

        with st.expander(t('spectra.extra_sources_title'), expanded=False):
            use_local_jdx_folder = st.checkbox(
                t('spectra.source_local_jdx'),
                value=False,
                key="spectra_use_local_jdx_folder",
                disabled=True,
                help=t('spectra.source_local_jdx_help')
            )

            use_spectralbench = st.checkbox(
                t('spectra.source_spectralbench'),
                value=False,
                key="spectra_use_spectralbench",
                disabled=True,
                help=t('spectra.source_spectralbench_help')
            )

            use_nist_epa_srd35 = st.checkbox(
                t('spectra.source_nist_epa'),
                value=False,
                key="spectra_use_nist_epa_srd35",
                disabled=True,
                help=t('spectra.source_nist_epa_help')
            )


    else:
        use_local_bank = True
        use_nist = False
        use_mona_mass = False
        st.caption(t("spectra.auto_bank_only_caption"))

    selected_sources = []

    if use_local_bank:
        selected_sources.append("local_bank")

    if search_ir and use_nist:
        selected_sources.append("nist_webbook")

    if search_mass and use_mona_mass:
        selected_sources.append("mona_mass")

    if not selected_sources:
        st.warning(t('spectra.warning_select_source'))
    else:
        source_labels = {
            "local_bank": t('spectra.source_label_local_bank'),
            "nist_webbook": t('spectra.source_label_nist'),
            "mona_mass": t('spectra.source_label_mona'),
        }

        if is_admin():
            st.caption(t('spectra.search_order', order=" → ".join([source_labels.get(s, s) for s in selected_sources])))

        if is_admin():
            with st.expander(t('spectra.cache_expander'), expanded=False):
                st.caption(t('spectra.cache_caption'))

                cache_df = spectra_core_module.spectra_load_search_cache()

                if cache_df.empty:
                    st.info(t('spectra.cache_empty'))
                else:
                    cache_view = cache_df.copy()

                    if "spectrum_type" not in cache_view.columns:
                        cache_view["spectrum_type"] = ""

                    cache_view["_spectrum_type_norm"] = cache_view["spectrum_type"].apply(
                        spectra_core_module.spectra_normalize_spectrum_type
                    )

                    n_cache_total = len(cache_view)
                    n_cache_ir = int((cache_view["_spectrum_type_norm"] == "IR").sum())
                    n_cache_mass = int((cache_view["_spectrum_type_norm"] == "Mass").sum())

                    cache_col_1, cache_col_2, cache_col_3 = st.columns(3)

                    with cache_col_1:
                        st.metric(t('spectra.cache_total'), n_cache_total)

                    with cache_col_2:
                        st.metric(t('spectra.cache_ir'), n_cache_ir)

                    with cache_col_3:
                        st.metric(t('spectra.cache_mass'), n_cache_mass)

                    st.dataframe(
                        cache_df.tail(100),
                        width="stretch",
                        hide_index=True
                    )

                st.markdown(t('spectra.clear_cache_title'))

                clear_col_1, clear_col_2, clear_col_3 = st.columns(3)

                with clear_col_1:
                    if st.button(t('spectra.clear_ir_button'), key="clear_spectra_search_cache_ir"):
                        try:
                            cache_df = spectra_core_module.spectra_load_search_cache()

                            if not cache_df.empty and "spectrum_type" in cache_df.columns:
                                work = cache_df.copy()
                                work["_spectrum_type_norm"] = work["spectrum_type"].apply(
                                    spectra_core_module.spectra_normalize_spectrum_type
                                )
                                cache_df = work[
                                    work["_spectrum_type_norm"] != "IR"
                                ].drop(columns=["_spectrum_type_norm"], errors="ignore")

                                spectra_core_module.spectra_save_search_cache(cache_df)

                            st.success(t('spectra.clear_ir_success'))
                            st.rerun()

                        except Exception as e:
                            st.error(t('spectra.clear_error', error=e))

                with clear_col_2:
                    if st.button(t('spectra.clear_mass_button'), key="clear_spectra_search_cache_mass"):
                        try:
                            cache_df = spectra_core_module.spectra_load_search_cache()

                            if not cache_df.empty and "spectrum_type" in cache_df.columns:
                                work = cache_df.copy()
                                work["_spectrum_type_norm"] = work["spectrum_type"].apply(
                                    spectra_core_module.spectra_normalize_spectrum_type
                                )
                                cache_df = work[
                                    work["_spectrum_type_norm"] != "Mass"
                                ].drop(columns=["_spectrum_type_norm"], errors="ignore")

                                spectra_core_module.spectra_save_search_cache(cache_df)

                            st.success(t('spectra.clear_mass_success'))
                            st.rerun()

                        except Exception as e:
                            st.error(t('spectra.clear_error', error=e))

                with clear_col_3:
                    if st.button(t('spectra.clear_all_button'), key="clear_spectra_search_cache_all"):
                        try:
                            cache_df = spectra_core_module.spectra_load_search_cache()
                            spectra_core_module.spectra_save_search_cache(pd.DataFrame(columns=cache_df.columns))

                            st.success(t('spectra.clear_all_success'))
                            st.rerun()

                        except Exception as e:
                            st.error(t('spectra.clear_error', error=e))

                st.markdown(t('spectra.clear_current_file_title'))

                if st.button(
                    t('spectra.clear_current_file_button'),
                    key="clear_spectra_search_cache_current_file"
                ):
                    try:
                        cache_df = spectra_core_module.spectra_load_search_cache()

                        if cache_df.empty:
                            st.info(t('spectra.cache_already_empty'))
                        else:
                            if "inchikey" not in cache_df.columns:
                                cache_df["inchikey"] = ""

                            if "spectrum_type" not in cache_df.columns:
                                cache_df["spectrum_type"] = ""

                            current_inchikeys = set()

                            if (
                                "compounds_for_search" in locals()
                                and compounds_for_search is not None
                                and not compounds_for_search.empty
                                and "inchikey" in compounds_for_search.columns
                            ):
                                current_inchikeys = set(
                                    compounds_for_search["inchikey"]
                                    .astype(str)
                                    .str.strip()
                                    .replace("", np.nan)
                                    .dropna()
                                    .tolist()
                                )

                            if not current_inchikeys:
                                st.warning(t('spectra.no_inchikey_warning'))
                            else:
                                work_cache = cache_df.copy()

                                work_cache["inchikey"] = (
                                    work_cache["inchikey"]
                                    .astype(str)
                                    .str.strip()
                                )

                                work_cache["_spectrum_type_norm"] = (
                                    work_cache["spectrum_type"]
                                    .astype(str)
                                    .apply(spectra_core_module.spectra_normalize_spectrum_type)
                                )

                                remove_mask = work_cache["inchikey"].isin(current_inchikeys)

                                if (
                                    "selected_spectrum_types" in locals()
                                    and selected_spectrum_types
                                ):
                                    selected_types_norm = [
                                        spectra_core_module.spectra_normalize_spectrum_type(x)
                                        for x in selected_spectrum_types
                                    ]

                                    remove_mask = remove_mask & work_cache[
                                        "_spectrum_type_norm"
                                    ].isin(selected_types_norm)

                                removed_count = int(remove_mask.sum())

                                new_cache_df = work_cache.loc[~remove_mask].copy()
                                new_cache_df = new_cache_df.drop(
                                    columns=["_spectrum_type_norm"],
                                    errors="ignore"
                                )

                                spectra_core_module.spectra_save_search_cache(new_cache_df)

                                st.success(t('spectra.clear_current_file_success',
                                    removed=removed_count,
                                    remaining=len(new_cache_df)
                                ))

                                add_log(t('spectra.clear_current_file_log', removed=removed_count))

                                st.rerun()

                    except Exception as e:
                        st.error(t('spectra.clear_current_file_error', error=e))


    if is_admin():
        only_missing = st.checkbox(
            t('spectra.only_missing_checkbox'),
            value=True,
            key="spectra_only_missing"
        )

        search_cache_mode = st.radio(
            t('spectra.cache_mode_radio'),
            [
                t('spectra.cache_mode_use'),
                t('spectra.cache_mode_ignore'),
                t('spectra.cache_mode_not_use')
            ],
            index=0,
            key="spectra_search_cache_mode",
            horizontal=False
        )

        use_search_cache = search_cache_mode == t('spectra.cache_mode_use')
        ignore_search_cache = search_cache_mode == t('spectra.cache_mode_ignore')

        if search_cache_mode == t('spectra.cache_mode_use'):
            st.caption(t('spectra.cache_mode_use_caption'))
        elif search_cache_mode == t('spectra.cache_mode_ignore'):
            st.caption(t('spectra.cache_mode_ignore_caption'))
        else:
            st.caption(t('spectra.cache_mode_not_use_caption'))

        total_compounds_for_spectra = len(compounds_for_search)

        if selected_spectrum_types == ["IR"]:
            missing_spectra_count = int((compounds_for_search["IR_status"] == t('spectra.status_no_ir')).sum())
        elif selected_spectrum_types == ["Mass"]:
            missing_spectra_count = int((compounds_for_search["Mass_status"] == t('spectra.status_no_mass')).sum())
        else:
            missing_spectra_count = int(
                (
                    (compounds_for_search["IR_status"] == t('spectra.status_no_ir')) |
                    (compounds_for_search["Mass_status"] == t('spectra.status_no_mass'))
                ).sum()
            )

        default_search_count = total_compounds_for_spectra
        default_search_count = max(1, default_search_count)

        max_to_search = st.number_input(
            t('spectra.max_to_search'),
            min_value=1,
            max_value=max(total_compounds_for_spectra, 1),
            value=default_search_count,
            step=1,
            key="spectra_max_to_search"
        )

        delay_seconds = st.number_input(
            t('spectra.delay_seconds'),
            min_value=0.0,
            max_value=10.0,
            value=0.5,
            step=0.1,
            key="spectra_delay_seconds"
        )

        spectra_search_workers = st.number_input(
            t("spectra.search_workers_label"),
            min_value=1,
            max_value=8,
            value=4,
            step=1,
            key="spectra_search_workers",
            help=t("spectra.search_workers_help")
        )

        spectra_source_timeout_seconds = st.number_input(
            t("spectra.source_timeout_label"),
            min_value=3.0,
            max_value=60.0,
            value=10.0,
            step=1.0,
            key="spectra_source_timeout_seconds",
            help=t("spectra.source_timeout_help")
        )

        if st.button(t('spectra.stop_search_button'), key="stop_spectra_search"):
            st.session_state.stop_spectra_search_requested = True
            st.session_state.spectra_search_status = "stopped_by_user"
            spectra_core_module.spectra_request_stop()

            stop_msg_placeholder = st.empty()

            stop_msg_placeholder.warning(t('spectra.stop_search_warning'))

            time.sleep(5)
            stop_msg_placeholder.empty()

        spectra_results_rendered_this_run = False

        if qspr_is_online_mode():
            qspr_online_lock_notice("Online spectral search and local spectral bank writes")

        if st.button(
            t('spectra.search_button'),
            type="primary",
            key="run_spectra_search",
            disabled=qspr_is_online_mode(),
        ):
            st.session_state.stop_spectra_search_requested = False
            st.session_state.spectra_search_status = "running"
            spectra_core_module.spectra_clear_stop()

            if not selected_sources:
                st.error(t('spectra.error_no_source'))
                st.stop()

            if not selected_spectrum_types:
                st.error(t('spectra.error_no_type'))
                st.stop()

            try:
                active_source_timeout = spectra_core_module.spectra_set_http_timeout(
                    spectra_source_timeout_seconds
                )
            except Exception:
                active_source_timeout = float(spectra_source_timeout_seconds)

            search_df = compounds_for_search.copy()

            # Лимит применяется к веществам, а не к задачам.
            # Если выбраны IR + Mass, 116 веществ должны дать до 232 задач.
            search_df = search_df.head(int(max_to_search)).copy()

            # ------------------------------------------------------------
            # Нормальная очередь поиска:
            # одна задача = одна структура + один тип спектра.
            #
            # Это защищает от ошибок вида:
            # - IR уже есть, но при выборе IR+Mass снова запускается IR;
            # - вещество уже проверялось и не найдено, но снова уходит в поиск;
            # - одинаковый InChIKey несколько раз скачивается в одном запуске.

            bank_by_inchikey = {}
            bank_by_smiles = {}

            try:
                bank_index_df = spectra_core_module.spectra_load_index()
            except Exception:
                bank_index_df = pd.DataFrame()

            if bank_index_df is not None and not bank_index_df.empty:
                bank_work = bank_index_df.copy()

                for col in [
                    "inchikey",
                    "canonical_smiles",
                    "spectrum_type",
                    "active",
                    "source",
                    "source_database",
                    "spectrum_id",
                    "raw_file",
                    "processed_file",
                ]:
                    if col not in bank_work.columns:
                        bank_work[col] = ""

                bank_work["inchikey"] = bank_work["inchikey"].astype(str).str.strip()
                bank_work["canonical_smiles"] = bank_work["canonical_smiles"].astype(str).str.strip()
                bank_work["_spectrum_type_norm"] = bank_work["spectrum_type"].astype(str).apply(
                    spectra_core_module.spectra_normalize_spectrum_type
                )

                active_values = ["true", "1", "yes", "y", "да", "active", ""]
                bank_work["_active_norm"] = (
                    bank_work["active"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(active_values)
                )

                bank_work = bank_work[bank_work["_active_norm"]].copy()

                for _, bank_row in bank_work.iterrows():
                    row_dict = bank_row.to_dict()
                    bank_type = str(row_dict.get("_spectrum_type_norm", "")).strip()
                    bank_inchikey = str(row_dict.get("inchikey", "")).strip()
                    bank_smiles = str(row_dict.get("canonical_smiles", "")).strip()

                    if bank_inchikey and bank_type:
                        bank_by_inchikey[(bank_inchikey, bank_type)] = row_dict

                    if bank_smiles and bank_type:
                        bank_by_smiles[(bank_smiles, bank_type)] = row_dict

            cache_by_inchikey = {}
            cache_by_smiles = {}

            if use_search_cache and not ignore_search_cache:
                try:
                    cache_df = spectra_core_module.spectra_load_search_cache()
                except Exception:
                    cache_df = pd.DataFrame()

                if cache_df is not None and not cache_df.empty:
                    cache_work = cache_df.copy()

                    for col in [
                        "inchikey",
                        "canonical_smiles",
                        "spectrum_type",
                        "final_status",
                        "selected_sources_key",
                        "selected_sources",
                        "selected_source",
                        "candidate_count",
                        "spectrum_id",
                        "raw_file",
                        "processed_file",
                        "message",
                        "date_checked",
                    ]:
                        if col not in cache_work.columns:
                            cache_work[col] = ""

                    cache_work["inchikey"] = cache_work["inchikey"].astype(str).str.strip()
                    cache_work["canonical_smiles"] = cache_work["canonical_smiles"].astype(str).str.strip()
                    cache_work["_spectrum_type_norm"] = cache_work["spectrum_type"].astype(str).apply(
                        spectra_core_module.spectra_normalize_spectrum_type
                    )

                    for _, cache_row in cache_work.iterrows():
                        row_dict = cache_row.to_dict()
                        cache_type = str(row_dict.get("_spectrum_type_norm", "")).strip()
                        cache_inchikey = str(row_dict.get("inchikey", "")).strip()
                        cache_smiles = str(row_dict.get("canonical_smiles", "")).strip()

                        if not str(row_dict.get("selected_sources_key", "")).strip():
                            row_dict["selected_sources_key"] = (
                                str(row_dict.get("selected_sources", ""))
                                .replace(" | ", "|")
                                .strip()
                            )

                        if cache_inchikey and cache_type:
                            cache_by_inchikey[(cache_inchikey, cache_type)] = row_dict

                        if cache_smiles and cache_type:
                            cache_by_smiles[(cache_smiles, cache_type)] = row_dict

            search_results = []
            skipped_results = []
            tasks = []
            queued_task_keys = set()

            for _, compound_row in search_df.iterrows():
                compound = compound_row.to_dict()

                inchikey_value = str(compound.get("inchikey", "")).strip()
                canonical_smiles_value = str(compound.get("canonical_smiles", "")).strip()
                structure_status_value = str(compound.get("structure_status", "")).strip()

                for spectrum_type in selected_spectrum_types:
                    spectrum_type_norm = spectra_core_module.spectra_normalize_spectrum_type(spectrum_type)

                    base_result = {
                        "source_line_number": compound.get("source_line_number", compound.get("row_index", "")),
                        "compound_id": compound.get("compound_id", ""),
                        "name": compound.get("name", ""),
                        "cas": compound.get("cas", ""),
                        "input_smiles": compound.get("input_smiles", ""),
                        "canonical_smiles": canonical_smiles_value,
                        "inchikey": inchikey_value,
                        "structure_status": structure_status_value,
                        "spectrum_type": spectrum_type_norm,
                        "spectrum_status": "",
                        "selected_source": "",
                        "candidate_count": 0,
                        "spectrum_id": "",
                        "raw_file": "",
                        "processed_file": "",
                        "message": "",
                        "_from_real_search": False,
                    }

                    if structure_status_value != "ok":
                        base_result["spectrum_status"] = "invalid_structure"
                        base_result["message"] = t('spectra.message_invalid_structure')
                        skipped_results.append(base_result)
                        continue

                    bank_record = None

                    if inchikey_value:
                        bank_record = bank_by_inchikey.get(
                            (inchikey_value, spectrum_type_norm)
                        )

                    if bank_record is None and canonical_smiles_value:
                        bank_record = bank_by_smiles.get(
                            (canonical_smiles_value, spectrum_type_norm)
                        )

                    if bank_record is not None:
                        selected_source_value = (
                            bank_record.get("source_database", "")
                            or bank_record.get("source", "")
                            or "local_bank"
                        )

                        base_result.update({
                            "spectrum_status": "already_in_bank",
                            "selected_source": selected_source_value,
                            "candidate_count": 1,
                            "spectrum_id": bank_record.get("spectrum_id", ""),
                            "raw_file": bank_record.get("raw_file", ""),
                            "processed_file": bank_record.get("processed_file", ""),
                            "message": t('spectra.message_skipped_in_bank', spectrum_type=spectrum_type_norm),
                        })
                        skipped_results.append(base_result)
                        continue

                    cache_record = None

                    if use_search_cache and not ignore_search_cache:
                        if inchikey_value:
                            cache_record = cache_by_inchikey.get(
                                (inchikey_value, spectrum_type_norm)
                            )

                        if cache_record is None and canonical_smiles_value:
                            cache_record = cache_by_smiles.get(
                                (canonical_smiles_value, spectrum_type_norm)
                            )

                    if cache_record is not None:
                        cached_final_status = (
                            cache_record.get("final_status", "")
                            or cache_record.get("spectrum_status", "")
                            or "already_checked"
                        )

                        cached_final_status_norm = str(cached_final_status).strip()
                        current_sources_key = spectra_core_module.spectra_make_sources_key(selected_sources)
                        cached_sources_key = str(
                            cache_record.get("selected_sources_key", "")
                        ).strip()

                        if not cached_sources_key:
                            cached_sources_key = (
                                str(cache_record.get("selected_sources", ""))
                                .replace(" | ", "|")
                                .strip()
                            )

                        # Найденные спектры можно безопасно брать из журнала/банка.
                        # Отрицательные и ошибочные результаты для Mass/MoNA не должны
                        # блокировать повторный поиск: MoNA обновляется, а старый баг
                        # HTTP-функции мог уже записать ложный not_found_in_all_sources.
                        cache_success_statuses = {
                            "found_downloaded",
                            "already_in_bank",
                        }
                        retryable_cache_statuses = {
                            "not_found_in_all_sources",
                            "candidate_link_found",
                            "parse_error",
                            "download_error",
                            "no_numeric_spectrum",
                            "search_error",
                            "mona_records_found_but_not_parsed",
                        }

                        should_skip_by_cache = cached_final_status_norm in cache_success_statuses

                        if not should_skip_by_cache:
                            same_sources = cached_sources_key == current_sources_key
                            is_mona_mass_retry = False

                            should_skip_by_cache = same_sources and not is_mona_mass_retry

                        if should_skip_by_cache:
                            extra_msg = cache_record.get('message', '')
                            base_result.update({
                                "spectrum_status": "skipped_already_checked",
                                "selected_source": cache_record.get("selected_source", ""),
                                "candidate_count": cache_record.get("candidate_count", 0),
                                "spectrum_id": cache_record.get("spectrum_id", ""),
                                "raw_file": cache_record.get("raw_file", ""),
                                "processed_file": cache_record.get("processed_file", ""),
                                "message": t('spectra.message_skipped_by_cache',
                                    status=cached_final_status,
                                    extra_message=extra_msg
                                ),
                            })
                            skipped_results.append(base_result)
                            continue

                    structure_key = inchikey_value or canonical_smiles_value

                    if not structure_key:
                        structure_key = str(compound.get("row_index", ""))

                    queue_key = (
                        str(structure_key).strip(),
                        str(spectrum_type_norm).strip()
                    )

                    if queue_key in queued_task_keys:
                        base_result.update({
                            "spectrum_status": "skipped_duplicate_in_current_queue",
                            "selected_source": "current_queue",
                            "message": t('spectra.message_skipped_duplicate'),
                        })
                        skipped_results.append(base_result)
                        continue

                    queued_task_keys.add(queue_key)
                    tasks.append((compound, spectrum_type_norm))

            skipped_df = pd.DataFrame(skipped_results)

            n_skipped_bank = 0
            n_skipped_cache = 0
            n_skipped_duplicates = 0
            n_skipped_invalid = 0

            if not skipped_df.empty and "spectrum_status" in skipped_df.columns:
                n_skipped_bank = int((skipped_df["spectrum_status"] == "already_in_bank").sum())
                n_skipped_cache = int((skipped_df["spectrum_status"] == "skipped_already_checked").sum())
                n_skipped_duplicates = int((skipped_df["spectrum_status"] == "skipped_duplicate_in_current_queue").sum())
                n_skipped_invalid = int((skipped_df["spectrum_status"] == "invalid_structure").sum())

            st.success(t('spectra.success_tasks_sent', tasks=len(tasks)))

            with st.expander(t('spectra.expander_skipped_before_search'), expanded=False):
                n_skipped_total = (
                    n_skipped_bank
                    + n_skipped_cache
                    + n_skipped_duplicates
                    + n_skipped_invalid
                )

                col_skip_0, col_skip_1, col_skip_2, col_skip_3, col_skip_4 = st.columns(5)

                with col_skip_0:
                    st.metric(t('spectra.metric_total_skipped'), n_skipped_total)

                with col_skip_1:
                    st.metric(t('spectra.metric_skipped_in_bank'), n_skipped_bank)

                with col_skip_2:
                    st.metric(t('spectra.metric_skipped_in_cache'), n_skipped_cache)

                with col_skip_3:
                    st.metric(t('spectra.metric_skipped_duplicates'), n_skipped_duplicates)

                with col_skip_4:
                    st.metric(t('spectra.metric_skipped_invalid'), n_skipped_invalid)

                if not skipped_df.empty:
                    show_skip_cols = [
                        "source_line_number",
                        "name",
                        "canonical_smiles",
                        "inchikey",
                        "spectrum_type",
                        "spectrum_status",
                        "message",
                    ]

                    show_skip_cols = [
                        c for c in show_skip_cols
                        if c in skipped_df.columns
                    ]

                    st.dataframe(
                        skipped_df[show_skip_cols].head(300),
                        width="stretch",
                        hide_index=True
                    )

            if not tasks:
                result_df = pd.DataFrame(skipped_results)
                st.session_state.spectra_search_results = result_df
                st.session_state.spectra_search_status = "completed"
                st.session_state.spectra_search_total_tasks = len(result_df)

                no_tasks_msg_placeholder = st.empty()

                no_tasks_msg_placeholder.success(t('spectra.no_tasks_message'))

                time.sleep(5)
                no_tasks_msg_placeholder.empty()

            if tasks:
                preview_rows = []

                for compound, spectrum_type in tasks:
                    row = dict(compound)
                    row[t('spectra.col_what_to_search')] = spectrum_type
                    preview_rows.append(row)

                preview_df = pd.DataFrame(preview_rows)

                with st.expander(t('spectra.expander_check_queue'), expanded=False):
                    preview_cols = [
                        t('spectra.col_what_to_search'),
                        "source_line_number",
                        "cas",
                        "name",
                        "input_smiles",
                        "canonical_smiles",
                        "inchikey",
                        "IR_status",
                        "Mass_status",
                    ]

                    preview_cols = [
                        c for c in preview_cols
                        if c in preview_df.columns
                    ]

                    st.dataframe(
                        preview_df[preview_cols].head(100),
                        width="stretch",
                        hide_index=True
                    )

                progress = st.progress(0)
                timer_box = st.empty()
                col_status_ir, col_status_ms = st.columns(2)

                with col_status_ir:
                    status_box_ir = st.empty()

                with col_status_ms:
                    status_box_ms = st.empty()

                def _normalize_search_result(compound, spectrum_type_norm, result):
                    normalized = {
                        "source_line_number": compound.get("source_line_number", compound.get("row_index", "")),
                        "compound_id": compound.get("compound_id", ""),
                        "name": compound.get("name", ""),
                        "cas": compound.get("cas", ""),
                        "input_smiles": compound.get("input_smiles", ""),
                        "canonical_smiles": compound.get("canonical_smiles", ""),
                        "inchikey": compound.get("inchikey", ""),
                        "structure_status": compound.get("structure_status", ""),
                        "spectrum_type": spectrum_type_norm,
                        "spectrum_status": "",
                        "selected_source": "",
                        "candidate_count": 0,
                        "spectrum_id": "",
                        "raw_file": "",
                        "processed_file": "",
                        "candidate_url": "",
                        "message": "",
                        "_from_real_search": True,
                    }

                    if not isinstance(result, dict):
                        normalized["spectrum_status"] = "search_error"
                        normalized["message"] = t('spectra.search_error_result')
                        return normalized

                    normalized["spectrum_status"] = (
                        result.get("spectrum_status", "")
                        or result.get("status", "")
                        or result.get("final_status", "")
                    )

                    normalized["message"] = (
                        result.get("message", "")
                        or result.get("status_message", "")
                        or result.get("error", "")
                    )

                    normalized["selected_source"] = (
                        result.get("selected_source", "")
                        or result.get("source_database", "")
                        or result.get("source", "")
                    )

                    normalized["candidate_count"] = (
                        result.get("candidate_count", 0)
                        or result.get("n_candidates", 0)
                        or result.get("candidates_count", 0)
                    )

                    normalized["spectrum_id"] = result.get("spectrum_id", "") or result.get("id", "")
                    normalized["raw_file"] = (
                        result.get("raw_file", "")
                        or result.get("raw_path", "")
                        or result.get("raw_jdx_path", "")
                        or result.get("downloaded_file", "")
                        or result.get("file_path", "")
                    )
                    normalized["processed_file"] = (
                        result.get("processed_file", "")
                        or result.get("processed_path", "")
                        or result.get("processed_csv", "")
                    )
                    normalized["candidate_url"] = result.get("candidate_url", "")

                    for record_key in ["record", "spectrum_record", "index_record", "saved_record"]:
                        record = result.get(record_key, None)

                        if isinstance(record, dict):
                            normalized["selected_source"] = (
                                normalized["selected_source"]
                                or record.get("selected_source", "")
                                or record.get("source_database", "")
                                or record.get("source", "")
                            )
                            normalized["spectrum_id"] = (
                                normalized["spectrum_id"]
                                or record.get("spectrum_id", "")
                                or record.get("id", "")
                            )
                            normalized["raw_file"] = (
                                normalized["raw_file"]
                                or record.get("raw_file", "")
                                or record.get("raw_path", "")
                                or record.get("raw_jdx_path", "")
                                or record.get("downloaded_file", "")
                                or record.get("file_path", "")
                            )
                            normalized["processed_file"] = (
                                normalized["processed_file"]
                                or record.get("processed_file", "")
                                or record.get("processed_path", "")
                                or record.get("processed_csv", "")
                            )

                    return normalized

                def _spectra_search_task(compound, spectrum_type_norm):
                    try:
                        result = spectra_core_module.spectra_search_one_compound(
                            compound=compound,
                            spectrum_type=spectrum_type_norm,
                            selected_sources=selected_sources,
                            delay_seconds=delay_seconds
                        )

                        return _normalize_search_result(compound, spectrum_type_norm, result)

                    except Exception as e:
                        return {
                            "source_line_number": compound.get("source_line_number", compound.get("row_index", "")),
                            "compound_id": compound.get("compound_id", ""),
                            "name": compound.get("name", ""),
                            "cas": compound.get("cas", ""),
                            "input_smiles": compound.get("input_smiles", ""),
                            "canonical_smiles": compound.get("canonical_smiles", ""),
                            "inchikey": compound.get("inchikey", ""),
                            "structure_status": compound.get("structure_status", ""),
                            "spectrum_type": spectrum_type_norm,
                            "spectrum_status": "search_error",
                            "selected_source": "",
                            "candidate_count": 0,
                            "spectrum_id": "",
                            "raw_file": "",
                            "processed_file": "",
                            "message": str(e),
                            "_from_real_search": True,
                        }

                max_workers = max(
                    1,
                    min(
                        int(spectra_search_workers),
                        len(tasks)
                    )
                )

                ir_total_tasks = sum(1 for _, spectrum_type in tasks if spectrum_type == "IR")
                ms_total_tasks = sum(1 for _, spectrum_type in tasks if spectrum_type == "Mass")

                ir_done_tasks = 0
                ms_done_tasks = 0
                done_tasks = 0
                total_tasks = len(tasks)
                st.session_state.spectra_search_total_tasks = len(skipped_results) + total_tasks

                if ir_total_tasks > 0:
                    status_box_ir.info(t('spectra.ir_search_started', total=ir_total_tasks))
                else:
                    status_box_ir.info(t('spectra.ir_search_not_selected'))

                if ms_total_tasks > 0:
                    status_box_ms.info(t('spectra.mass_search_started', total=ms_total_tasks))
                else:
                    status_box_ms.info(t('spectra.mass_search_not_selected'))

                stop_requested = False
                cache_write_buffer = []
                cache_flush_every = 25
                search_started_at = time.perf_counter()
                last_task_seconds = 0.0
                source_timing_stats = {}

                def format_search_duration(seconds):
                    try:
                        seconds = max(0, int(seconds))
                    except Exception:
                        seconds = 0

                    hours = seconds // 3600
                    minutes = (seconds % 3600) // 60
                    secs = seconds % 60

                    if hours > 0:
                        return f"{hours} ч {minutes:02d} мин {secs:02d} сек"

                    if minutes > 0:
                        return f"{minutes} мин {secs:02d} сек"

                    return f"{secs} сек"

                def display_spectra_status(status):
                    status_key = str(status).strip().lower()
                    status_labels = {
                        "found_downloaded": "найден и скачан",
                        "already_in_bank": "уже есть в банке",
                        "not_found_in_all_sources": "не найден во всех источниках",
                        "candidate_link_found": "найдена ссылка-кандидат",
                        "skipped_already_checked": "уже проверен ранее",
                        "skipped_duplicate_in_current_queue": "дубликат в текущей очереди",
                        "invalid_structure": "некорректная структура",
                        "parse_error": "ошибка парсинга",
                        "download_error": "ошибка скачивания",
                        "search_error": "ошибка поиска",
                        "no_numeric_spectrum": "нет численного спектра",
                        "stopped_by_user": "остановлено пользователем",
                    }

                    return status_labels.get(status_key, str(status).strip() or "—")

                def source_label_for_timing(result_row, spectrum_type_norm):
                    source_label = str(result_row.get("selected_source", "")).strip()

                    if source_label:
                        label_low = source_label.lower()

                        if "mona" in label_low:
                            return "MoNA"

                        if "nist" in label_low:
                            return "NIST"

                        return source_label[:24]

                    spectrum_type_norm = spectra_core_module.spectra_normalize_spectrum_type(spectrum_type_norm)

                    if spectrum_type_norm == "IR":
                        return "NIST"

                    if spectrum_type_norm == "Mass":
                        return "MoNA"

                    return spectrum_type_norm or "source"

                def record_source_timing(source_label, task_seconds):
                    if not source_label:
                        return

                    stats = source_timing_stats.setdefault(
                        source_label,
                        {"count": 0, "seconds": 0.0}
                    )
                    stats["count"] += 1
                    stats["seconds"] += float(task_seconds or 0)

                def format_source_timing_stats():
                    if not source_timing_stats:
                        return "источники: —"

                    parts = []

                    for source_label, stats in source_timing_stats.items():
                        count = int(stats.get("count", 0) or 0)
                        seconds = float(stats.get("seconds", 0) or 0)
                        avg = seconds / count if count else 0.0
                        parts.append(f"{source_label}: {count}, {avg:.1f} сек")

                    return "источники: " + " | ".join(parts)

                def update_spectra_search_timer():
                    elapsed_seconds = time.perf_counter() - search_started_at
                    avg_seconds = elapsed_seconds / done_tasks if done_tasks else 0.0
                    tasks_per_minute = (
                        done_tasks / (elapsed_seconds / 60.0)
                        if elapsed_seconds > 0 and done_tasks
                        else 0.0
                    )
                    remaining_tasks = max(total_tasks - done_tasks, 0)
                    eta_text = (
                        format_search_duration((remaining_tasks / tasks_per_minute) * 60.0)
                        if tasks_per_minute > 0 and remaining_tasks > 0
                        else ("готово" if remaining_tasks == 0 else "оценивается")
                    )

                    timer_box.info(
                        "Время поиска: "
                        f"{format_search_duration(elapsed_seconds)} | "
                        f"остаток: {eta_text} | "
                        f"обработано: {done_tasks}/{total_tasks} | "
                        f"скорость: {tasks_per_minute:.1f} задач/мин | "
                        f"среднее: {avg_seconds:.1f} сек/задача | "
                        f"последняя: {last_task_seconds:.1f} сек | "
                        f"потоки: {max_workers} | "
                        f"таймаут: {active_source_timeout:.0f} сек | "
                        f"{format_source_timing_stats()}"
                    )

                def flush_spectra_search_cache_buffer(force=False):
                    if not cache_write_buffer:
                        return

                    if not force and len(cache_write_buffer) < cache_flush_every:
                        return

                    rows_to_cache = list(cache_write_buffer)
                    cache_write_buffer.clear()

                    try:
                        spectra_core_module.spectra_add_many_to_search_cache(
                            rows_to_cache,
                            selected_sources
                        )
                    except Exception as cache_error:
                        cache_error_message = t(
                            'spectra.cache_write_error',
                            error=cache_error
                        )

                        for cached_row in rows_to_cache:
                            cached_row["message"] = (
                                str(cached_row.get("message", ""))
                                + cache_error_message
                            )

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    task_iter = iter(tasks)
                    future_to_task = {}

                    def submit_next_task():
                        if (
                            st.session_state.get("stop_spectra_search_requested", False)
                            or spectra_core_module.spectra_is_stop_requested()
                        ):
                            return False

                        try:
                            compound_next, spectrum_type_next = next(task_iter)
                        except StopIteration:
                            return False

                        future = executor.submit(
                            _spectra_search_task,
                            compound_next,
                            spectrum_type_next
                        )

                        future_to_task[future] = (
                            compound_next,
                            spectrum_type_next,
                            time.perf_counter()
                        )

                        return True

                    # Стартуем только max_workers задач, а не всю очередь сразу.
                    for _ in range(max_workers):
                        if (
                            st.session_state.get("stop_spectra_search_requested", False)
                            or spectra_core_module.spectra_is_stop_requested()
                        ):
                            stop_requested = True
                            break

                        submitted = submit_next_task()

                        if not submitted:
                            break

                    update_spectra_search_timer()

                    while future_to_task:
                        done_futures, _ = wait(
                            list(future_to_task.keys()),
                            timeout=1.0,
                            return_when=FIRST_COMPLETED
                        )

                        if not done_futures:
                            update_spectra_search_timer()
                            continue

                        for future in done_futures:
                            compound, spectrum_type, task_started_at = future_to_task.pop(future)
                            last_task_seconds = max(
                                0.0,
                                time.perf_counter() - task_started_at
                            )

                            try:
                                result_row = future.result()
                            except Exception as e:
                                result_row = {
                                    "source_line_number": compound.get("source_line_number", compound.get("row_index", "")),
                                    "compound_id": compound.get("compound_id", ""),
                                    "name": compound.get("name", ""),
                                    "cas": compound.get("cas", ""),
                                    "input_smiles": compound.get("input_smiles", ""),
                                    "canonical_smiles": compound.get("canonical_smiles", ""),
                                    "inchikey": compound.get("inchikey", ""),
                                    "structure_status": compound.get("structure_status", ""),
                                    "spectrum_type": spectrum_type,
                                    "spectrum_status": "search_error",
                                    "selected_source": "",
                                    "candidate_count": 0,
                                    "spectrum_id": "",
                                    "raw_file": "",
                                    "processed_file": "",
                                    "message": str(e),
                                    "_from_real_search": True,
                                }

                            result_row["_task_seconds"] = round(last_task_seconds, 3)
                            result_row["_source_timing_label"] = source_label_for_timing(
                                result_row,
                                spectrum_type
                            )
                            record_source_timing(
                                result_row["_source_timing_label"],
                                last_task_seconds
                            )

                            search_results.append(result_row)
                            partial_results = []
                            if skipped_results:
                                partial_results.extend(skipped_results)
                            partial_results.extend(search_results)
                            partial_df = pd.DataFrame(partial_results)
                            st.session_state.spectra_search_results = partial_df
                            st.session_state.spectra_search_status = "running"

                            # ------------------------------------------------------------
                            # Сразу пишем результат реального поиска в spectra_search_cache.
                            # Это важно: если поиск остановлен или Streamlit перезапустился,
                            # уже проверенные not_found_in_all_sources не должны потеряться.

                            result_status = str(result_row.get("spectrum_status", "")).strip()
                            result_message = str(result_row.get("message", "")).strip()
                            from_real_search = (
                                _qspr_bool_setting(result_row.get("_from_real_search"))
                                is True
                            )

                            if from_real_search:
                                should_cache_result = result_status in [
                                    "found_downloaded",
                                    "not_found_in_all_sources",
                                    "candidate_link_found",
                                    "already_in_bank",
                                    "parse_error",
                                    "download_error",
                                    "no_numeric_spectrum",
                                ]

                                if result_status == "search_error":
                                    if (
                                        "is not defined" not in result_message
                                        and "NameError" not in result_message
                                    ):
                                        should_cache_result = True

                                if result_status == "stopped_by_user":
                                    should_cache_result = False

                                if should_cache_result:
                                    cache_write_buffer.append(result_row)
                                    flush_spectra_search_cache_buffer()

                            done_tasks += 1

                            if spectrum_type == "IR":
                                ir_done_tasks += 1
                            elif spectrum_type == "Mass":
                                ms_done_tasks += 1

                            progress.progress(done_tasks / total_tasks)
                            update_spectra_search_timer()

                            compound_name = str(result_row.get("name", "")).strip() or t('spectra.unnamed')
                            compound_smiles = str(result_row.get("canonical_smiles", "")).strip()

                            if not compound_smiles:
                                compound_smiles = str(result_row.get("input_smiles", "")).strip()

                            compound_inchikey = str(result_row.get("inchikey", "")).strip()
                            compound_line = result_row.get("source_line_number", "")
                            compound_status = str(result_row.get("spectrum_status", "")).strip()
                            compound_status_display = display_spectra_status(compound_status)
                            compound_task_seconds = float(result_row.get("_task_seconds", 0) or 0)
                            compound_source = str(result_row.get("selected_source", "")).strip() or "—"
                            compound_message = str(result_row.get("message", "")).strip() or "—"
                            compound_raw_file = str(result_row.get("raw_file", "")).strip() or "—"
                            compound_processed_file = str(result_row.get("processed_file", "")).strip() or "—"

                            details_lines = [
                                t('spectra.detail_last_compound') + f" {compound_name}",
                                t('spectra.detail_line') + f" {compound_line}",
                                t('spectra.detail_smiles') + f" `{compound_smiles}`",
                                t('spectra.detail_inchikey') + f" `{compound_inchikey}`",
                                t('spectra.detail_source') + f" {compound_source}",
                                t('spectra.detail_status') + f" {compound_status_display}",
                                t('spectra.detail_message') + f" {compound_message}",
                                t('spectra.detail_raw_file') + f" `{compound_raw_file}`",
                                t('spectra.detail_processed_file') + f" `{compound_processed_file}`",
                                f"Время задачи: {compound_task_seconds:.1f} сек"
                            ]
                            details = "\n\n".join(details_lines)

                            if spectrum_type == "IR":
                                status_box_ir.info(t('spectra.ir_search_progress', done=ir_done_tasks, total=ir_total_tasks) + "\n\n" + details)

                            elif spectrum_type == "Mass":
                                status_box_ms.info(t('spectra.mass_search_progress', done=ms_done_tasks, total=ms_total_tasks) + "\n\n" + details)

                            # После завершения задачи проверяем флаг остановки.
                            # Если остановка запрошена — новые задачи не ставим.
                            if (
                                st.session_state.get("stop_spectra_search_requested", False)
                                or spectra_core_module.spectra_is_stop_requested()
                            ):
                                stop_requested = True
                            else:
                                submit_next_task()

                flush_spectra_search_cache_buffer(force=True)
                final_elapsed_seconds = time.perf_counter() - search_started_at
                final_tasks_per_minute = (
                    done_tasks / (final_elapsed_seconds / 60.0)
                    if final_elapsed_seconds > 0 and done_tasks
                    else 0.0
                )
                final_avg_seconds = (
                    final_elapsed_seconds / done_tasks
                    if done_tasks
                    else 0.0
                )
                final_remaining_tasks = max(total_tasks - done_tasks, 0)
                final_eta_text = (
                    format_search_duration((final_remaining_tasks / final_tasks_per_minute) * 60.0)
                    if final_tasks_per_minute > 0 and final_remaining_tasks > 0
                    else ("готово" if final_remaining_tasks == 0 else "оценивается")
                )
                st.session_state.spectra_search_timing = {
                    "elapsed_seconds": final_elapsed_seconds,
                    "elapsed_text": format_search_duration(final_elapsed_seconds),
                    "eta_text": final_eta_text,
                    "done_tasks": done_tasks,
                    "total_tasks": total_tasks,
                    "tasks_per_minute": final_tasks_per_minute,
                    "avg_seconds_per_task": final_avg_seconds,
                    "last_task_seconds": last_task_seconds,
                    "max_workers": max_workers,
                    "source_timeout_seconds": active_source_timeout,
                    "source_timing_text": format_source_timing_stats(),
                    "source_timing_stats": source_timing_stats,
                }
                update_spectra_search_timer()

                all_results = []

                if skipped_results:
                    all_results.extend(skipped_results)

                if search_results:
                    all_results.extend(search_results)

                result_df = pd.DataFrame(all_results)
                st.session_state.spectra_search_results = result_df

                if stop_requested:
                    st.session_state.spectra_search_status = "stopped_by_user"
                    st.warning(t('spectra.stop_warning'))
                else:
                    st.session_state.spectra_search_status = "completed"
                    st.success(t('spectra.search_completed'))

                if "spectra_search_results" in st.session_state:
                    st.subheader(t('spectra.results_subheader'))

                    if st.button(t('spectra.clear_results_button'), key="clear_spectra_search_results"):
                        del st.session_state.spectra_search_results
                        st.rerun()

                    search_results_df = st.session_state.spectra_search_results.copy()

                    if search_results_df.empty:
                        st.info(t('spectra.no_results_yet'))
                    elif "spectrum_status" not in search_results_df.columns:
                        st.warning(t('spectra.old_or_invalid_result'))
                        st.dataframe(search_results_df, width="stretch")
                    else:
                        total_checked = len(search_results_df)


                for col in [
                    "spectrum_status",
                    "spectrum_type",
                    "inchikey",
                    "canonical_smiles",
                ]:
                    if col not in search_results_df.columns:
                        search_results_df[col] = ""

                search_results_df["_spectrum_status_norm"] = (
                    search_results_df["spectrum_status"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                search_results_df["_spectrum_type_norm"] = (
                    search_results_df["spectrum_type"]
                    .astype(str)
                    .str.strip()
                    .apply(spectra_core_module.spectra_normalize_spectrum_type)
                )

                search_results_df["_compound_key"] = (
                    search_results_df["inchikey"]
                    .astype(str)
                    .str.strip()
                )

                empty_key_mask = search_results_df["_compound_key"] == ""

                search_results_df.loc[empty_key_mask, "_compound_key"] = (
                    search_results_df.loc[empty_key_mask, "canonical_smiles"]
                    .astype(str)
                    .str.strip()
                )

                found_statuses = [
                    "found_downloaded",
                    "already_in_bank",
                ]

                found_rows_df = search_results_df[
                    search_results_df["_spectrum_status_norm"].isin(found_statuses)
                ].copy()

                found_ir_rows = found_rows_df[
                    found_rows_df["_spectrum_type_norm"] == "IR"
                ].copy()

                found_mass_rows = found_rows_df[
                    found_rows_df["_spectrum_type_norm"] == "Mass"
                ].copy()

                found_ir_spectra = int(len(found_ir_rows))
                found_mass_spectra = int(len(found_mass_rows))

                found_ir_keys = set(
                    found_ir_rows["_compound_key"]
                    .astype(str)
                    .str.strip()
                    .replace("", np.nan)
                    .dropna()
                )

                found_mass_keys = set(
                    found_mass_rows["_compound_key"]
                    .astype(str)
                    .str.strip()
                    .replace("", np.nan)
                    .dropna()
                )

                found_both_keys = found_ir_keys & found_mass_keys
                found_any_keys = found_ir_keys | found_mass_keys

                found_downloaded = int(
                    (search_results_df["_spectrum_status_norm"] == "found_downloaded").sum()
                )

                already_in_bank = int(
                    (search_results_df["_spectrum_status_norm"] == "already_in_bank").sum()
                )

                not_found = int(
                    (search_results_df["_spectrum_status_norm"] == "not_found_in_all_sources").sum()
                )

                skipped_checked = int(
                    (search_results_df["_spectrum_status_norm"] == "skipped_already_checked").sum()
                )

                candidate_links = int(
                    (search_results_df["_spectrum_status_norm"] == "candidate_link_found").sum()
                )

                parse_errors = int(
                    (search_results_df["_spectrum_status_norm"] == "parse_error").sum()
                )

                download_errors = int(
                    (search_results_df["_spectrum_status_norm"] == "download_error").sum()
                )

                invalid_structures = int(
                    (search_results_df["_spectrum_status_norm"] == "invalid_structure").sum()
                )

                no_numeric_spectrum = int(
                    (search_results_df["_spectrum_status_norm"] == "no_numeric_spectrum").sum()
                )
                search_timing = st.session_state.get("spectra_search_timing", {}) or {}
                elapsed_text = str(search_timing.get("elapsed_text", ""))
                eta_text = str(search_timing.get("eta_text", ""))
                tasks_per_minute = float(search_timing.get("tasks_per_minute", 0) or 0)
                avg_seconds_per_task = float(search_timing.get("avg_seconds_per_task", 0) or 0)
                last_task_seconds = float(search_timing.get("last_task_seconds", 0) or 0)
                timing_workers = int(search_timing.get("max_workers", 0) or 0)
                timing_timeout = float(search_timing.get("source_timeout_seconds", 0) or 0)
                source_timing_text = str(search_timing.get("source_timing_text", ""))

                summary_cards = pd.DataFrame({
                    t('spectra.summary_indicator'): [
                        "Время поиска",
                        "Оценка остатка",
                        "Скорость поиска",
                        "Среднее время задачи",
                        "Последняя задача",
                        "Параллельных задач",
                        "Таймаут источника",
                        "Источники",
                        t('spectra.summary_checked_rows'),
                        t('spectra.summary_downloaded_total'),
                        t('spectra.summary_downloaded_ir'),
                        t('spectra.summary_downloaded_mass'),
                        t('spectra.summary_compounds_both'),
                        t('spectra.summary_compounds_any'),
                        t('spectra.summary_compounds_ir_only'),
                        t('spectra.summary_compounds_mass_only'),
                        t('spectra.summary_already_in_bank'),
                        t('spectra.summary_candidate_links'),
                        t('spectra.summary_not_found'),
                        t('spectra.summary_no_numeric'),
                        t('spectra.summary_parse_errors'),
                        t('spectra.summary_download_errors'),
                        t('spectra.summary_invalid_structures'),
                        t('spectra.summary_skipped_checked'),
                    ],
                    t('spectra.summary_value'): [
                        elapsed_text or "—",
                        eta_text or "—",
                        f"{tasks_per_minute:.1f} задач/мин",
                        f"{avg_seconds_per_task:.1f} сек",
                        f"{last_task_seconds:.1f} сек",
                        timing_workers or "—",
                        f"{timing_timeout:.0f} сек" if timing_timeout else "—",
                        source_timing_text or "—",
                        total_checked,
                        found_downloaded,
                        found_ir_spectra,
                        found_mass_spectra,
                        len(found_both_keys),
                        len(found_any_keys),
                        len(found_ir_keys - found_mass_keys),
                        len(found_mass_keys - found_ir_keys),
                        already_in_bank,
                        candidate_links,
                        not_found,
                        no_numeric_spectrum,
                        parse_errors,
                        download_errors,
                        invalid_structures,
                        skipped_checked,
                    ]
                })

                card_cols = st.columns(4)

                for i, row in summary_cards.iterrows():
                    with card_cols[i % 4]:
                        st.markdown(
                            f"""
                            <div style="
                                border: 1px solid rgba(128,128,128,0.35);
                                border-radius: 10px;
                                padding: 12px 14px;
                                margin-bottom: 10px;
                                min-height: 82px;
                                background: rgba(255,255,255,0.03);
                            ">
                                <div style="font-size: 13px; opacity: 0.78; min-height: 32px;">
                                    {row[t('spectra.summary_indicator')]}
                                </div>
                                <div style="font-size: 28px; font-weight: 700; margin-top: 4px;">
                                    {row[t('spectra.summary_value')]}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                st.subheader(t('spectra.status_summary_subheader'))

                status_summary = (
                    search_results_df
                    .groupby("spectrum_status")
                    .size()
                    .reset_index(name=t('spectra.status_count'))
                    .rename(columns={"spectrum_status": t('spectra.status_label')})
                    .sort_values(t('spectra.status_count'), ascending=False)
                )
                status_summary[t('spectra.status_label')] = (
                    status_summary[t('spectra.status_label')]
                    .apply(display_spectra_status)
                )

                st.dataframe(status_summary, width="stretch", hide_index=True)

                if "spectrum_type" in search_results_df.columns:
                    st.subheader(t('spectra.type_summary_subheader'))
                    type_summary = (
                        search_results_df
                        .groupby(["spectrum_type", "spectrum_status"])
                        .size()
                        .reset_index(name=t('spectra.status_count'))
                        .sort_values(["spectrum_type", t('spectra.status_count')], ascending=[True, False])
                    )
                    type_summary["spectrum_status"] = (
                        type_summary["spectrum_status"]
                        .apply(display_spectra_status)
                    )
                    st.dataframe(type_summary, width="stretch", hide_index=True)

                with st.expander(t('spectra.show_full_table_expander')):
                    st.dataframe(
                        search_results_df.drop(
                            columns=["_from_real_search", "_from_real_search_bool"],
                            errors="ignore",
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                csv_search = qspr_core.qspr_csv_download_bytes(search_results_df)
                st.download_button(
                    t('spectra.download_search_results'),
                    csv_search,
                    "spectra_search_results.csv",
                    "text/csv"
                )

                if st.button(t('spectra.refresh_spectra_bank_button'), key="refresh_spectra_status_after_search"):
                    st.rerun()

                spectra_results_rendered_this_run = True

        if not spectra_results_rendered_this_run:
            render_spectra_search_results_if_available()

        st.divider()



    else:
        st.info(
            t("spectra.auto_bank_limited_info")
        )

    st.subheader(t('spectra_desc.subheader'))

    st.markdown(t('spectra_desc.description'))

    spectral_admin_mode = is_admin()
    spectrum_type_options = ["IR", "Mass", "IR + Mass"]
    descriptor_spectrum_selection = st.selectbox(
        t('spectra_desc.spectrum_type_select'),
        spectrum_type_options,
        index=0,
        key="spectral_descriptor_type"
    )
    descriptor_spectrum_types = (
        ["IR", "Mass"]
        if descriptor_spectrum_selection == "IR + Mass"
        else [descriptor_spectrum_selection]
    )
    descriptor_spectrum_type = descriptor_spectrum_types[0]
    descriptor_spectrum_label = (
        "IR + Mass"
        if len(descriptor_spectrum_types) > 1
        else descriptor_spectrum_type
    )

    # ------------------------------------------------------------
    # Методический режим

    if spectral_admin_mode:
        descriptor_method_mode = st.radio(
            t('spectra_desc.method_mode_radio'),
            [
                t('spectra_desc.mode_vazhev'),
                t('spectra_desc.mode_compressed'),
                t('spectra_desc.mode_custom'),
            ],
            index=0,
            key="spectral_descriptor_method_mode",
            help=t('spectra_desc.method_mode_help')
        )

        if descriptor_method_mode == t('spectra_desc.mode_vazhev'):
            st.info(t('spectra_desc.info_vazhev'))
        elif descriptor_method_mode == t('spectra_desc.mode_compressed'):
            st.info(t('spectra_desc.info_compressed'))
        else:
            st.info(t('spectra_desc.info_custom'))
    else:
        descriptor_method_mode = t('spectra_desc.mode_vazhev')

    # ------------------------------------------------------------
    # Отбор спектров

    st.markdown(t('spectra_desc.selection_title'))

    if descriptor_method_mode == t('spectra_desc.mode_vazhev'):
        default_phase_mode_label = t('spectra_desc.phase_only_gas')
    else:
        default_phase_mode_label = t('spectra_desc.phase_prefer_gas')

    phase_options = [
        t('spectra_desc.phase_prefer_gas'),
        t('spectra_desc.phase_only_gas'),
        t('spectra_desc.phase_any_active'),
        t('spectra_desc.phase_manual'),
    ]

    spectral_phase_mode_label = st.radio(
        t('spectra_desc.phase_radio_label'),
        phase_options,
        index=phase_options.index(default_phase_mode_label),
        key="spectral_phase_mode_label",
        help=t('spectra_desc.phase_radio_help')
    )

    phase_mode_map = {
        t('spectra_desc.phase_prefer_gas'): "prefer_gas",
        t('spectra_desc.phase_only_gas'): "only_gas",
        t('spectra_desc.phase_any_active'): "any",
        t('spectra_desc.phase_manual'): "manual",
    }

    spectral_phase_mode = phase_mode_map.get(
        spectral_phase_mode_label,
        "prefer_gas"
    )

    allowed_phases_for_desc = None
    phase_checkbox_options = [
        ("gas", "gas"),
        ("liquid", "liquid"),
        ("solid", "solid"),
        ("solution", "solution"),
        ("film", "film"),
        ("kbr", "KBr"),
        ("nujol", "Nujol"),
        ("unknown", "unknown"),
    ]

    if spectral_phase_mode in ["manual", "any"]:
        st.markdown(t("spectra_desc.allowed_phases_title"))
        st.caption(
            t("spectra_desc.allowed_phases_caption")
        )

        allowed_phases_for_desc = []
        phase_cols = st.columns(4)
        default_all_phases = spectral_phase_mode == "any"

        for phase_idx, (phase_value, phase_label) in enumerate(phase_checkbox_options):
            with phase_cols[phase_idx % len(phase_cols)]:
                phase_checked = st.checkbox(
                    phase_label,
                    value=default_all_phases or phase_value == "gas",
                    key=f"spectral_allowed_phase_checkbox_{phase_value}_{spectral_phase_mode}"
                )

            if phase_checked:
                allowed_phases_for_desc.append(phase_value)

        spectral_phase_mode = "manual"

        if not allowed_phases_for_desc:
            st.warning(t('spectra_desc.phase_manual_warning'))

    elif spectral_phase_mode == "only_gas":
        allowed_phases_for_desc = ["gas"]

    if spectral_phase_mode == "manual":
        st.info(
            "Будут использоваться только спектры или готовые дескрипторы отмеченных фаз: "
            + ", ".join(allowed_phases_for_desc or [])
        )
    elif spectral_phase_mode == "prefer_gas":
        st.info(t('spectra_desc.phase_prefer_info'))
    elif spectral_phase_mode == "only_gas":
        st.info(t('spectra_desc.phase_only_info'))

    # ------------------------------------------------------------
    # Источники и типы интенсивности

    idx_for_desc_filters = spectra_core_module.spectra_load_index()

    available_spectral_sources = []
    available_intensity_types = []

    if idx_for_desc_filters is not None and not idx_for_desc_filters.empty:
        temp_idx = idx_for_desc_filters.copy()

        if "spectrum_type" not in temp_idx.columns:
            temp_idx["spectrum_type"] = ""

        temp_idx["_spectrum_type_norm"] = temp_idx["spectrum_type"].apply(
            spectra_core_module.spectra_normalize_spectrum_type
        )

        selected_type_norms = [
            spectra_core_module.spectra_normalize_spectrum_type(x)
            for x in descriptor_spectrum_types
        ]
        temp_idx = temp_idx[
            temp_idx["_spectrum_type_norm"].isin(selected_type_norms)
        ].copy()

        if "source" in temp_idx.columns:
            available_spectral_sources = (
                temp_idx["source"]
                .astype(str)
                .str.strip()
                .replace("", "unknown")
                .dropna()
                .unique()
                .tolist()
            )

        if "intensity_type" in temp_idx.columns:
            available_intensity_types = (
                temp_idx["intensity_type"]
                .astype(str)
                .str.strip()
                .replace("", "unknown")
                .dropna()
                .unique()
                .tolist()
            )

    available_spectral_sources = sorted([
        x for x in available_spectral_sources
        if str(x).strip() != ""
    ])

    available_intensity_types = sorted([
        x for x in available_intensity_types
        if str(x).strip() != ""
    ])

    if not available_spectral_sources:
        available_spectral_sources = ["unknown"]

    if not available_intensity_types:
        available_intensity_types = ["unknown"]

    if spectral_admin_mode:
        with st.expander(t('spectra_desc.extended_filters_expander'), expanded=False):
            selected_sources_for_desc = st.multiselect(
                t('spectra_desc.allowed_sources_label'),
                options=available_spectral_sources,
                default=available_spectral_sources,
                key="spectral_selected_sources_for_desc"
            )

            selected_intensity_types_for_desc = st.multiselect(
                t('spectra_desc.allowed_intensity_types_label'),
                options=available_intensity_types,
                default=available_intensity_types,
                key="spectral_selected_intensity_types_for_desc"
            )

            experimental_only_for_desc = st.checkbox(
                t('spectra_desc.experimental_only_checkbox'),
                value=True,
                key="spectral_experimental_only_for_desc"
            )

            prefer_quantitative_for_desc = st.checkbox(
                t('spectra_desc.prefer_quantitative_checkbox'),
                value=False,
                key="spectral_prefer_quantitative_for_desc",
                help=t('spectra_desc.prefer_quantitative_help')
            )
    else:
        selected_sources_for_desc = available_spectral_sources
        selected_intensity_types_for_desc = available_intensity_types
        experimental_only_for_desc = True
        prefer_quantitative_for_desc = False

    # ------------------------------------------------------------
    # Сетка и нормировка

    if descriptor_spectrum_type == "IR":
        axis_label = t('spectra_desc.axis_label_ir')
        prefix_label = "IR"
        min_allowed = 100
        max_allowed = 5000

        if descriptor_method_mode == t('spectra_desc.mode_vazhev'):
            default_min = 550
            default_max = 3798
            default_step = 4
            default_norm = "sum"
            default_invert = False
        elif descriptor_method_mode == t('spectra_desc.mode_compressed'):
            default_min = 550
            default_max = 3800
            default_step = 8
            default_norm = "vector"
            default_invert = False
        else:
            default_min = 550
            default_max = 3798
            default_step = 4
            default_norm = "min-max"
            default_invert = False

    else:
        axis_label = t('spectra_desc.axis_label_mass')
        prefix_label = "Mass"
        min_allowed = 1
        max_allowed = 2000

        if descriptor_method_mode == t('spectra_desc.mode_vazhev'):
            default_min = 1
            default_max = 300
            default_step = 1
            default_norm = "sum"
            default_invert = False
        elif descriptor_method_mode == t('spectra_desc.mode_compressed'):
            default_min = 1
            default_max = 500
            default_step = 1
            default_norm = "vector"
            default_invert = False
        else:
            default_min = 1
            default_max = 500
            default_step = 1
            default_norm = "min-max"
            default_invert = False

    if spectral_admin_mode:
        st.markdown(t('spectra_desc.grid_title'))

        col_grid_1, col_grid_2, col_grid_3 = st.columns(3)

        with col_grid_1:
            wn_min = st.number_input(
                t('spectra_desc.axis_min', label=axis_label),
                min_value=min_allowed,
                max_value=max_allowed,
                value=default_min,
                step=1 if descriptor_spectrum_type == "Mass" else 10,
                key=f"{descriptor_spectrum_type.lower()}_desc_axis_min"
            )

        with col_grid_2:
            wn_max = st.number_input(
                t('spectra_desc.axis_max', label=axis_label),
                min_value=min_allowed,
                max_value=max_allowed,
                value=default_max,
                step=1 if descriptor_spectrum_type == "Mass" else 10,
                key=f"{descriptor_spectrum_type.lower()}_desc_axis_max"
            )

        with col_grid_3:
            wn_step = st.number_input(
                t('spectra_desc.axis_step', label=axis_label),
                min_value=1,
                max_value=100,
                value=default_step,
                step=1,
                key=f"{descriptor_spectrum_type.lower()}_desc_axis_step"
            )

        norm_options = ["min-max", "sum", "vector", "none"]

        normalization = st.selectbox(
            t('spectra_desc.normalization_label'),
            norm_options,
            index=norm_options.index(default_norm),
            key=f"{descriptor_spectrum_type.lower()}_desc_normalization"
        )

        invert_signal = st.checkbox(
            t('spectra_desc.invert_signal_label'),
            value=default_invert,
            key=f"{descriptor_spectrum_type.lower()}_desc_invert_signal",
            help=t('spectra_desc.invert_signal_help')
        )

        show_markdown_help(
            t('spectra_desc.method_help_title'),
            os.path.join(HELP_DIR, "spectral_descriptor_method_help.md"),
            expanded=False
        )
    else:
        wn_min = default_min
        wn_max = default_max
        wn_step = default_step
        normalization = default_norm
        invert_signal = default_invert

    # ------------------------------------------------------------
    # Типы создаваемых дескрипторов

    if descriptor_method_mode == t('spectra_desc.mode_vazhev'):
        default_use_grid = True
        default_use_binary = True
        default_use_bands = True
        default_use_svd = True
    elif descriptor_method_mode == t('spectra_desc.mode_compressed'):
        default_use_grid = True
        default_use_binary = True
        default_use_bands = True
        default_use_svd = True
    else:
        default_use_grid = True
        default_use_binary = True
        default_use_bands = True
        default_use_svd = True

    spectral_descriptor_configs = {}
    descriptor_section_start = 2

    for spectrum_type_idx, spectrum_type_name in enumerate(descriptor_spectrum_types):
        prefix_label = spectra_core_module.spectra_normalize_spectrum_type(spectrum_type_name)
        type_defaults = qspr_spectral_ready_defaults_for_type(prefix_label)
        section_number = descriptor_section_start + spectrum_type_idx

        if spectral_admin_mode:
            section_title = t('spectra_desc.descriptor_types_title')
        elif len(descriptor_spectrum_types) > 1:
            section_title = f"{section_number}. Какие {prefix_label}-дескрипторы использовать"
        else:
            section_title = "2. Какие дескрипторы использовать"

        st.markdown(section_title)

        col_d1, col_d2 = st.columns(2)

        with col_d1:
            cfg_use_grid = st.checkbox(
                t('spectra_desc.checkbox_grid', prefix=prefix_label),
                value=default_use_grid,
                key=f"{prefix_label.lower()}_ready_desc_use_grid"
            )

            cfg_use_binary = st.checkbox(
                t('spectra_desc.checkbox_binary', prefix=prefix_label),
                value=default_use_binary,
                key=f"{prefix_label.lower()}_ready_desc_use_binary"
            )

        with col_d2:
            cfg_use_bands = st.checkbox(
                t('spectra_desc.checkbox_bands', prefix=prefix_label),
                value=default_use_bands,
                key=f"{prefix_label.lower()}_ready_desc_use_bands"
            )

            cfg_use_svd = st.checkbox(
                t('spectra_desc.checkbox_svd', prefix=prefix_label),
                value=default_use_svd,
                key=f"{prefix_label.lower()}_ready_desc_use_svd"
            )

        if not any([cfg_use_grid, cfg_use_binary, cfg_use_bands, cfg_use_svd]):
            st.warning(t('spectra_desc.warning_select_descriptor'))

        cfg = {
            "spectrum_type": prefix_label,
            "wn_min": type_defaults["wn_min"],
            "wn_max": type_defaults["wn_max"],
            "wn_step": type_defaults["wn_step"],
            "normalization": type_defaults["normalization"],
            "invert_signal": type_defaults["invert_signal"],
            "use_grid": cfg_use_grid,
            "use_binary": cfg_use_binary,
            "use_bands": cfg_use_bands,
            "use_svd": cfg_use_svd,
            "binary_window": type_defaults["binary_window"],
            "binary_threshold": type_defaults["binary_threshold"],
            "numeric_window": type_defaults["numeric_window"],
            "svd_components": type_defaults["svd_components"],
            "axis_label": type_defaults["axis_label"],
        }

        if spectral_admin_mode and len(descriptor_spectrum_types) == 1:
            cfg["wn_min"] = wn_min
            cfg["wn_max"] = wn_max
            cfg["wn_step"] = wn_step
            cfg["normalization"] = normalization
            cfg["invert_signal"] = invert_signal

            col_param_1, col_param_2, col_param_3 = st.columns(3)

            with col_param_1:
                cfg["binary_window"] = st.number_input(
                    t('spectra_desc.binary_window_label', unit=type_defaults["window_unit"]),
                    min_value=1,
                    max_value=500,
                    value=type_defaults["binary_window"],
                    step=1,
                    key=f"{prefix_label.lower()}_desc_binary_window"
                )

            with col_param_2:
                cfg["binary_threshold"] = st.number_input(
                    t('spectra_desc.binary_threshold_label'),
                    min_value=0.01,
                    max_value=1.00,
                    value=0.10,
                    step=0.01,
                    key=f"{prefix_label.lower()}_desc_binary_threshold"
                )

            with col_param_3:
                cfg["numeric_window"] = st.number_input(
                    t('spectra_desc.numeric_window_label', unit=type_defaults["window_unit"]),
                    min_value=1,
                    max_value=1000,
                    value=type_defaults["numeric_window"],
                    step=1,
                    key=f"{prefix_label.lower()}_desc_numeric_window"
                )

            cfg["svd_components"] = st.number_input(
                t('spectra_desc.svd_components_label'),
                min_value=1,
                max_value=100,
                value=10 if descriptor_method_mode != t('spectra_desc.mode_vazhev') else 20,
                step=1,
                key=f"{prefix_label.lower()}_desc_svd_components"
            )

        spectral_descriptor_configs[prefix_label] = cfg

    primary_config = spectral_descriptor_configs[descriptor_spectrum_type]
    use_grid_desc = primary_config["use_grid"]
    use_binary_fp = primary_config["use_binary"]
    use_binned_numeric = primary_config["use_bands"]
    use_svd_desc = primary_config["use_svd"]
    binary_window = primary_config["binary_window"]
    binary_threshold = primary_config["binary_threshold"]
    numeric_window = primary_config["numeric_window"]
    svd_components = primary_config["svd_components"]

    # ------------------------------------------------------------
    # Спарринг-свойство / контрольные колонки

    sparring_section_number = 2 + len(descriptor_spectrum_types)

    if spectral_admin_mode:
        st.markdown(t('spectra_desc.sparring_title'))
    else:
        st.markdown(f"{sparring_section_number}. Контрольные признаки для спарринг-проверки")

    if spectral_admin_mode:
        add_sparring_columns = st.checkbox(
            t('spectra_desc.sparring_checkbox'),
            value=True if descriptor_method_mode == t('spectra_desc.mode_vazhev') else False,
            key=f"{descriptor_spectrum_type.lower()}_desc_add_sparring_columns",
            help=t('spectra_desc.sparring_help')
        )
    else:
        add_sparring_columns = True

    st.caption(t('spectra_desc.sparring_caption'))

    # ------------------------------------------------------------
    # Запуск расчёта

    run_section_number = sparring_section_number + 1

    if spectral_admin_mode:
        st.markdown(t('spectra_desc.run_title'))
    else:
        st.markdown(f"{run_section_number}. Расчёт")

    run_admin_cache_all_spectra = False

    if is_admin():
        st.markdown(t("spectra_desc.admin_ready_cache_title"))
        st.caption(
            t("spectra_desc.admin_ready_cache_caption")
        )
        admin_skip_existing_inchikey = st.checkbox(
            t("spectra_desc.admin_skip_existing_label"),
            value=True,
            key=f"admin_skip_existing_inchikey_{descriptor_spectrum_type.lower()}",
            help=t("spectra_desc.admin_skip_existing_help")
        )
        admin_autosave_every = st.number_input(
            t("spectra_desc.admin_autosave_every_label"),
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            key=f"admin_descriptor_cache_autosave_every_{descriptor_spectrum_type.lower()}",
            help=t("spectra_desc.admin_autosave_every_help")
        )
        run_admin_cache_all_spectra = st.button(
            t("spectra_desc.admin_cache_all_button", spectrum_type=descriptor_spectrum_type),
            key=f"admin_cache_all_spectra_{descriptor_spectrum_type.lower()}",
            type="secondary"
        )

    run_ready_spectral_descriptors = st.button(
        t("spectra_desc.use_ready_descriptors_button"),
        type="primary",
        key=f"use_ready_spectral_descriptors_{descriptor_spectrum_label.lower().replace(' ', '_').replace('+', 'plus')}",
        disabled=qspr_is_online_mode(),
        help=t("spectra_desc.use_ready_descriptors_help")
    )

    if run_admin_cache_all_spectra:
        if not any([use_grid_desc, use_binary_fp, use_binned_numeric]):
            st.error(t("spectra_desc.ready_cache_no_grid_bin_band"))
        elif wn_min >= wn_max:
            st.error(t('spectra_desc.error_axis_min_max'))
        else:
            admin_progress_bar = st.progress(0.0)
            admin_progress_status = st.empty()

            def update_admin_cache_progress(current, total, stage, payload):
                total = max(int(total or 0), 1)
                current = max(0, min(int(current or 0), total))
                admin_progress_bar.progress(current / total)

                payload = payload or {}
                spectrum_id_text = str(payload.get("spectrum_id", "")).strip()

                if stage == "loading_spectrum":
                    msg = f"Чтение локального processed-спектра: {current + 1}/{total}"
                elif stage == "skipped_existing_inchikey":
                    msg = f"InChIKey уже есть в банке, пропуск: {current}/{total}"
                elif stage == "done":
                    msg = f"Готовый дескриптор сохранён: {current}/{total}"
                elif stage == "autosaved":
                    msg = f"Файл-банк автосохранён: {current}/{total}"
                else:
                    msg = f"Подготовка кэша спектральных дескрипторов: {current}/{total}"

                if spectrum_id_text:
                    msg += " | " + spectrum_id_text

                admin_progress_status.info(msg)

            with st.spinner("Рассчитываем готовые спектральные дескрипторы для локального банка..."):
                cache_df_all, cache_report = spectra_core_module.spectral_build_descriptor_cache_for_all_indexed_spectra(
                    spectrum_type=descriptor_spectrum_type,
                    wn_min=wn_min,
                    wn_max=wn_max,
                    step=wn_step,
                    normalization=normalization,
                    invert_signal=invert_signal,
                    use_grid=use_grid_desc,
                    use_binary_fp=use_binary_fp,
                    use_binned_numeric=use_binned_numeric,
                    binary_window=binary_window,
                    binary_threshold=binary_threshold,
                    numeric_window=numeric_window,
                    active_only=True,
                    skip_existing_inchikey=admin_skip_existing_inchikey,
                    autosave_every=admin_autosave_every,
                    progress_callback=update_admin_cache_progress,
                )

            admin_progress_bar.progress(1.0)
            admin_progress_status.success(t("spectra_desc.ready_cache_finished"))

            st.session_state.spectral_admin_cache_report = cache_report

            st.success(
                f"Файл-банк спектральных дескрипторов обновлён сразу. "
                f"Было строк: {cache_report.get('cache_rows_before', 0)}; "
                f"рассчитано сейчас: {cache_report.get('cache_rows_added', 0)}; "
                f"стало строк после объединения: {cache_report.get('cache_rows_after', 0)}. "
                f"Файл: {cache_report.get('cache_file', '')}"
            )

            summary_rows = [
                {"Показатель": "Строк в индексе выбранного типа", "Значение": cache_report.get("total_index_rows", 0)},
                {"Показатель": "Успешно рассчитано", "Значение": cache_report.get("processed", 0)},
                {"Показатель": "Строк в банке до расчёта", "Значение": cache_report.get("cache_rows_before", 0)},
                {"Показатель": "Строк рассчитано сейчас", "Значение": cache_report.get("cache_rows_added", 0)},
                {"Показатель": "Строк в банке после объединения", "Значение": cache_report.get("cache_rows_after", 0)},
                {"Показатель": "Автосохранений файла", "Значение": cache_report.get("autosave_count", 0)},
                {"Показатель": "Интервал автосохранения", "Значение": cache_report.get("autosave_every", 0)},
                {"Показатель": "Пропущено: InChIKey уже есть", "Значение": cache_report.get("skipped_existing_inchikey", 0)},
                {"Показатель": "Нет локального processed_file", "Значение": cache_report.get("missing_processed_file", 0)},
                {"Показатель": "Ошибки чтения/парсинга", "Значение": cache_report.get("parse_errors", 0)},
                {"Показатель": "Пустая сетка", "Значение": cache_report.get("empty_grid", 0)},
                {"Показатель": "Файл кэша", "Значение": cache_report.get("cache_file", "")},
            ]
            st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            if cache_df_all is not None and not cache_df_all.empty:
                st.dataframe(cache_df_all.head(50), width="stretch", hide_index=True)

    if run_ready_spectral_descriptors:
        use_ready_descriptor_cache_only = True
        selected_descriptor_configs = list(spectral_descriptor_configs.values())

        if any(
            not any([
                cfg["use_grid"],
                cfg["use_binary"],
                cfg["use_bands"],
                cfg["use_svd"],
            ])
            for cfg in selected_descriptor_configs
        ):
            st.error(t('spectra_desc.error_no_descriptor_type'))
        elif any(cfg["wn_min"] >= cfg["wn_max"] for cfg in selected_descriptor_configs):
            st.error(t('spectra_desc.error_axis_min_max'))
        else:
            progress_bar = st.progress(0.0)
            progress_status = st.empty()

            def update_spectral_progress(current, total, stage, payload):
                total = max(int(total or 0), 1)
                current = max(0, min(int(current or 0), total))
                progress_bar.progress(current / total)

                payload = payload or {}
                inchikey_text = str(payload.get("inchikey", "")).strip()
                spectrum_id_text = str(payload.get("spectrum_id", "")).strip()

                payload_spectrum_type = str(payload.get("spectrum_type", descriptor_spectrum_label)).strip()

                if stage == "loading_ready_descriptors":
                    msg = f"Поиск готовых {payload_spectrum_type}-дескрипторов: {current + 1}/{total}"
                elif stage == "no_ready_descriptors":
                    msg = f"Готовые дескрипторы не найдены: {current}/{total}"
                elif stage == "searching":
                    msg = f"Поиск подходящего {payload_spectrum_type}-спектра: {current + 1}/{total}"
                elif stage == "loading_spectrum":
                    msg = f"Скачивание/чтение спектра из банка: {current + 1}/{total}"
                elif stage == "done":
                    msg = f"Спектр обработан: {current}/{total}"
                elif stage == "no_spectrum":
                    msg = f"Подходящий спектр не найден: {current}/{total}"
                elif stage in ["parse_error", "empty_grid"]:
                    msg = f"Спектр найден, но не удалось подготовить дескрипторы: {current}/{total}"
                else:
                    msg = f"Обработка спектров: {current}/{total}"

                details = []

                if inchikey_text:
                    details.append(inchikey_text)

                if spectrum_id_text:
                    details.append(spectrum_id_text)

                if details:
                    msg += " | " + " | ".join(details)

                progress_status.info(msg)

            spinner_text = (
                "Подключаем готовые спектральные дескрипторы..."
            )

            with st.spinner(spinner_text):
                def run_one_spectral_descriptor_builder(cfg):
                    spectral_builder = spectra_core_module.spectral_build_descriptors_from_ready_cache_for_dataset

                    def update_typed_progress(current, total, stage, payload):
                        payload = dict(payload or {})
                        payload["spectrum_type"] = cfg["spectrum_type"]
                        update_spectral_progress(current, total, stage, payload)

                    return spectral_builder(
                        input_df=current_df,
                        smiles_col=smiles_col_current,
                        spectrum_type=cfg["spectrum_type"],
                        wn_min=cfg["wn_min"],
                        wn_max=cfg["wn_max"],
                        step=cfg["wn_step"],
                        normalization=cfg["normalization"],
                        invert_signal=cfg["invert_signal"],
                        use_grid=cfg["use_grid"],
                        use_binary_fp=cfg["use_binary"],
                        use_binned_numeric=cfg["use_bands"],
                        binary_window=cfg["binary_window"],
                        binary_threshold=cfg["binary_threshold"],
                        numeric_window=cfg["numeric_window"],
                        use_svd=cfg["use_svd"],
                        svd_components=cfg["svd_components"],
                        spectrum_phase_mode=spectral_phase_mode,
                        allowed_phases=allowed_phases_for_desc,
                        allowed_sources=selected_sources_for_desc,
                        allowed_intensity_types=selected_intensity_types_for_desc,
                        prefer_quantitative=prefer_quantitative_for_desc,
                        experimental_only=experimental_only_for_desc,
                        progress_callback=update_typed_progress,
                    )

                st.session_state.descriptor_comparison_spectral_parts = {}
                if len(selected_descriptor_configs) == 1:
                    descriptors_df, spectral_report = run_one_spectral_descriptor_builder(
                        selected_descriptor_configs[0]
                    )
                    st.session_state.descriptor_comparison_spectral_parts[selected_descriptor_configs[0]["spectrum_type"]] = qspr_comparison_spectral_positions(descriptors_df, selected_descriptor_configs[0]["spectrum_type"])
                else:
                    partial_results = []
                    partial_reports = {}

                    for cfg in selected_descriptor_configs:
                        part_df, part_report = run_one_spectral_descriptor_builder(cfg)
                        st.session_state.descriptor_comparison_spectral_parts[cfg["spectrum_type"]] = qspr_comparison_spectral_positions(part_df, cfg["spectrum_type"])
                        partial_reports[cfg["spectrum_type"]] = part_report
                        partial_results.append(
                            (
                                cfg["spectrum_type"],
                                qspr_prepare_spectral_df_for_merge(part_df, cfg["spectrum_type"]),
                            )
                        )

                    key_cols = [
                        "row_index",
                        "compound_id",
                        "name",
                        "input_smiles",
                        "canonical_smiles",
                        "inchikey",
                    ]
                    descriptors_df = None

                    for spectrum_type_name, part_df in partial_results:
                        if part_df is None or part_df.empty:
                            descriptors_df = pd.DataFrame()
                            break

                        merge_keys = [
                            c for c in key_cols
                            if c in part_df.columns
                            and (
                                descriptors_df is None
                                or c in descriptors_df.columns
                            )
                        ]

                        if descriptors_df is None:
                            descriptors_df = part_df.copy()
                        else:
                            descriptors_df = descriptors_df.merge(
                                part_df,
                                on=merge_keys,
                                how="inner"
                            )

                    if descriptors_df is None:
                        descriptors_df = pd.DataFrame()

                    first_report = next(iter(partial_reports.values()), {})
                    spectral_report = {
                        "total_compounds": int(first_report.get("total_compounds", len(current_df))),
                        "with_spectrum": int(len(descriptors_df)),
                        "without_spectrum": max(
                            int(first_report.get("total_compounds", len(current_df))) - int(len(descriptors_df)),
                            0
                        ),
                        "parse_errors": sum(int(r.get("parse_errors", 0)) for r in partial_reports.values()),
                        "used_spectra": [],
                        "used_phases": {},
                        "spectrum_selection_reasons": {},
                        "descriptor_cache_hits": int(len(descriptors_df)),
                        "descriptor_cache_misses": max(
                            int(first_report.get("total_compounds", len(current_df))) - int(len(descriptors_df)),
                            0
                        ),
                        "ready_descriptor_mode": use_ready_descriptor_cache_only,
                        "combined_spectrum_types": list(partial_reports.keys()),
                        "combined_intersection_only": True,
                        "partial_reports": partial_reports,
                        "spectra_bank_status": first_report.get("spectra_bank_status", {}),
                    }

                    for spectrum_type_name, part_report in partial_reports.items():
                        spectral_report["used_spectra"].extend(part_report.get("used_spectra", []))

                        for phase_key, phase_count in part_report.get("used_phases", {}).items():
                            combined_key = f"{spectrum_type_name}: {phase_key}"
                            spectral_report["used_phases"][combined_key] = int(phase_count)

                        for reason_key, reason_count in part_report.get("spectrum_selection_reasons", {}).items():
                            combined_key = f"{spectrum_type_name}: {reason_key}"
                            spectral_report["spectrum_selection_reasons"][combined_key] = int(reason_count)

                progress_bar.progress(1.0)
                if use_ready_descriptor_cache_only:
                    progress_status.success(t("spectra_desc.ready_descriptors_connected"))
                else:
                    progress_status.success(t("spectra_desc.spectra_loading_finished"))

                if add_sparring_columns and descriptors_df is not None and not descriptors_df.empty:
                    molwt_rows = []

                    for _, row_desc in descriptors_df.iterrows():
                        smi = str(row_desc.get("canonical_smiles", "")).strip()

                        molwt = np.nan
                        exact_molwt = np.nan

                        try:
                            mol = Chem.MolFromSmiles(smi)

                            if mol is not None:
                                from rdkit.Chem import Descriptors

                                molwt = float(Descriptors.MolWt(mol))
                                exact_molwt = float(Descriptors.ExactMolWt(mol))
                        except Exception:
                            pass

                        molwt_rows.append({
                            "inchikey": row_desc.get("inchikey", ""),
                            "spectral_sparring_MolWt": molwt,
                            "spectral_sparring_ExactMolWt": exact_molwt,
                        })

                    molwt_df = pd.DataFrame(molwt_rows)

                    descriptors_df = descriptors_df.merge(
                        molwt_df,
                        on="inchikey",
                        how="left"
                    )

                    spectral_report["sparring_columns_added"] = True
                    spectral_report["sparring_columns"] = [
                        "spectral_sparring_MolWt",
                        "spectral_sparring_ExactMolWt",
                    ]
                else:
                    spectral_report["sparring_columns_added"] = False

                spectral_report["descriptor_method_mode"] = descriptor_method_mode
                spectral_report["descriptor_spectrum_type"] = descriptor_spectrum_label
                spectral_report["descriptor_type_configs"] = spectral_descriptor_configs
                spectral_report["axis_min"] = float(primary_config["wn_min"])
                spectral_report["axis_max"] = float(primary_config["wn_max"])
                spectral_report["axis_step"] = float(primary_config["wn_step"])
                spectral_report["axis_label"] = primary_config["axis_label"]
                spectral_report["normalization"] = primary_config["normalization"]
                spectral_report["invert_signal"] = bool(primary_config["invert_signal"])
                spectral_report["descriptor_input_mode"] = (
                    "ready_descriptor_cache"
                    if use_ready_descriptor_cache_only
                    else "spectra_bank_processed"
                )

                st.session_state.spectral_descriptors_df = descriptors_df
                st.session_state.spectral_descriptors_report = spectral_report
                st.session_state.keep_spectra_expander_open = True

                if descriptors_df is not None and not descriptors_df.empty:
                    saved_path = spectra_core_module.spectral_save_descriptors(
                        descriptors_df,
                        spectrum_type=descriptor_spectrum_label
                    )
                    st.session_state.spectral_descriptors_saved_path = saved_path

                    st.success(t('spectra_desc.success_calculation', count=len(descriptors_df)))
                else:
                    st.warning(t('spectra_desc.warning_empty_table'))

    if "spectral_descriptors_report" in st.session_state:
        st.subheader(t('spectra_report.subheader'))
        rep = st.session_state.spectral_descriptors_report

        col_rep1, col_rep2, col_rep3 = st.columns(3)

        with col_rep1:
            st.metric(t('spectra_report.total_compounds'), rep.get("total_compounds", 0))

        with col_rep2:
            st.metric(t('spectra_report.with_spectrum'), rep.get("with_spectrum", 0))

        with col_rep3:
            st.metric(t('spectra_report.without_spectrum'), rep.get("without_spectrum", 0))

        if rep.get("descriptor_cache_hits", 0) or rep.get("ready_descriptor_mode", False):
            col_cache_1, col_cache_2 = st.columns(2)

            with col_cache_1:
                st.metric(t("spectra_report.ready_descriptors_found"), rep.get("descriptor_cache_hits", 0))

            with col_cache_2:
                st.metric(t("spectra_report.ready_descriptors_missing"), rep.get("descriptor_cache_misses", 0))

        if rep.get("combined_intersection_only"):
            partial_reports = rep.get("partial_reports", {})
            detail_parts = []

            if isinstance(partial_reports, dict):
                for spectrum_type_name, part_report in partial_reports.items():
                    detail_parts.append(
                        f"{spectrum_type_name}: {part_report.get('descriptor_cache_hits', 0)}"
                    )

            detail_text = "; ".join(detail_parts)
            st.info(
                t("spectra_report.ir_mass_intersection_info", detail=detail_text)
            )

        bank_status = rep.get("spectra_bank_status", {})

        if isinstance(bank_status, dict) and rep.get("with_spectrum", 0) == 0:
            st.warning(
                t("spectra_report.no_active_spectra_for_descriptors")
            )

            with st.expander(t("spectra_report.bank_diagnostics_title"), expanded=True):
                remote_errors = bank_status.get("remote_errors", [])
                if isinstance(remote_errors, list):
                    for remote_error in remote_errors:
                        if not isinstance(remote_error, dict):
                            continue
                        message = str(remote_error.get("message", "")).strip()
                        code = str(remote_error.get("code", "")).strip()
                        operation = str(remote_error.get("operation", "remote operation")).strip()
                        if message:
                            suffix = f" (код: {code})" if code else ""
                            st.error(f"Спектральный банк [{operation}]: {message}{suffix}")

                diagnostic_rows = [
                    {
                        "Параметр": "spectra_index.csv найден",
                        "Значение": "да" if bank_status.get("index_exists") else "нет",
                    },
                    {
                        "Параметр": "Строк в spectra_index.csv",
                        "Значение": bank_status.get("index_rows", 0),
                    },
                    {
                        "Параметр": "IR-записей в индексе",
                        "Значение": bank_status.get("index_ir_rows", 0),
                    },
                    {
                        "Параметр": "Mass-записей в индексе",
                        "Значение": bank_status.get("index_mass_rows", 0),
                    },
                    {
                        "Параметр": "spectra_manifest.csv найден",
                        "Значение": "да" if bank_status.get("manifest_exists") else "нет",
                    },
                    {
                        "Параметр": "Строк в spectra_manifest.csv",
                        "Значение": bank_status.get("manifest_rows", 0),
                    },
                    {
                        "Параметр": "Processed-файлов в manifest",
                        "Значение": bank_status.get("manifest_processed_rows", 0),
                    },
                    {
                        "Параметр": "spectra_search_cache.csv найден",
                        "Значение": "да" if bank_status.get("search_cache_exists") else "нет",
                    },
                    {
                        "Параметр": "Строк в spectra_search_cache.csv",
                        "Значение": bank_status.get("search_cache_rows", 0),
                    },
                    {
                        "Параметр": "AUGUR_SPECTRA_INDEX_* настроен",
                        "Значение": "да" if bank_status.get("remote_index_configured") else "нет",
                    },
                    {
                        "Параметр": "AUGUR_SPECTRA_MANIFEST_* настроен",
                        "Значение": "да" if bank_status.get("remote_manifest_configured") else "нет",
                    },
                    {
                        "Параметр": "AUGUR_SPECTRA_SEARCH_CACHE_* настроен",
                        "Значение": "да" if bank_status.get("remote_search_cache_configured") else "нет",
                    },
                    {
                        "Параметр": "AUGUR_SPECTRA_*_DESCRIPTOR_CACHE_URL настроен",
                        "Значение": "да" if bank_status.get("remote_descriptor_cache_configured") else "нет",
                    },
                    {
                        "Параметр": "GitHub/raw spectral_descriptor_shards доступен",
                        "Значение": "да" if bank_status.get("remote_descriptor_shards_configured") else "нет",
                    },
                    {
                        "Параметр": "AUGUR_SPECTRA_BANK_FOLDER_* настроен",
                        "Значение": "да" if bank_status.get("remote_bank_folder_configured") else "нет",
                    },
                    {
                        "Параметр": "AUGUR_GOOGLE_DRIVE_API_KEY настроен",
                        "Значение": "да" if bank_status.get("google_drive_api_key_configured") else "нет",
                    },
                    {
                        "Параметр": "Локальных IR processed CSV",
                        "Значение": bank_status.get("local_ir_processed_files", 0),
                    },
                    {
                        "Параметр": "Локальных Mass processed CSV",
                        "Значение": bank_status.get("local_mass_processed_files", 0),
                    },
                    {
                        "Параметр": "Строк в IR descriptor cache",
                        "Значение": bank_status.get("local_ir_descriptor_cache_rows", 0),
                    },
                    {
                        "Параметр": "IR shard-файлов дескрипторов",
                        "Значение": bank_status.get("local_ir_descriptor_shard_files", 0),
                    },
                    {
                        "Параметр": "Строк в IR descriptor shards",
                        "Значение": bank_status.get("local_ir_descriptor_shard_rows", 0),
                    },
                    {
                        "Параметр": "Строк в Mass descriptor cache",
                        "Значение": bank_status.get("local_mass_descriptor_cache_rows", 0),
                    },
                    {
                        "Параметр": "Mass shard-файлов дескрипторов",
                        "Значение": bank_status.get("local_mass_descriptor_shard_files", 0),
                    },
                    {
                        "Параметр": "Строк в Mass descriptor shards",
                        "Значение": bank_status.get("local_mass_descriptor_shard_rows", 0),
                    },
                ]

                st.dataframe(
                    pd.DataFrame(diagnostic_rows),
                    width="stretch",
                    hide_index=True
                )

                if not bank_status.get("index_exists") or int(bank_status.get("index_rows", 0) or 0) == 0:
                    st.info(
                        t("spectra_report.cloud_index_missing_info")
                    )
                elif not bank_status.get("manifest_exists") or int(bank_status.get("manifest_rows", 0) or 0) == 0:
                    st.info(
                        t("spectra_report.manifest_missing_info")
                    )
                elif int(bank_status.get("manifest_processed_rows", 0) or 0) == 0:
                    st.info(
                        t("spectra_report.manifest_no_processed_info")
                    )
                else:
                    st.info(
                        t("spectra_report.bank_found_no_matches_info")
                    )

        if rep.get("used_phases"):
            st.markdown(t('spectra_report.used_phases_title'))

            used_phases_df = pd.DataFrame([
                {
                    t('spectra_report.phase_state'): k,
                    t('spectra_report.count'): v
                }
                for k, v in rep.get("used_phases", {}).items()
            ])

            if not used_phases_df.empty:
                used_phases_df = used_phases_df.sort_values(
                    t('spectra_report.count'),
                    ascending=False
                )

                st.dataframe(
                    used_phases_df,
                    width="stretch",
                    hide_index=True
                )
            used_phases_dict = rep.get("used_phases", {})

            if isinstance(used_phases_dict, dict) and len(used_phases_dict) > 1:
                st.warning(t('spectra_report.warning_mixed_phases'))

        if rep.get("spectrum_selection_reasons"):
            st.markdown(t('spectra_report.reasons_title'))

            reason_df = pd.DataFrame([
                {
                    t('spectra_report.reason'): spectral_selection_reason_to_ru(k),
                    t('spectra_report.technical_code'): k,
                    t('spectra_report.count'): v
                }
                for k, v in rep.get("spectrum_selection_reasons", {}).items()
            ])

            if not reason_df.empty:
                reason_df = reason_df.sort_values(
                    t('spectra_report.count'),
                    ascending=False
                )

                st.dataframe(
                    reason_df,
                    width="stretch",
                    hide_index=True
                )

        if "svd_components_created" in rep:
            st.info(t('spectra_report.svd_info',
                created=rep.get('svd_components_created'),
                variance=rep.get('svd_explained_variance_sum', 0)
            ))

        if "svd_error" in rep:
            st.warning(t('spectra_report.svd_error', error=rep['svd_error']))

    if "spectral_descriptors_df" in st.session_state:
        spectral_df = st.session_state.spectral_descriptors_df

        if spectral_df.empty:
            st.warning(t('spectra_report.no_descriptors'))
        else:
            st.subheader(t('spectra_report.table_subheader'))
            st.dataframe(spectral_df.head(100), width="stretch", hide_index=True)
            st.caption(t('spectra_report.table_size',
                rows=spectral_df.shape[0],
                cols=spectral_df.shape[1]
            ))

            csv_spec_desc = qspr_core.qspr_csv_download_bytes(spectral_df)
            st.download_button(
                t('spectra_report.download_csv'),
                csv_spec_desc,
                "spectral_descriptors.csv",
                "text/csv"
            )

            if "spectral_descriptors_saved_path" in st.session_state:
                st.info(t('spectra_report.file_saved',
                    path=st.session_state.spectral_descriptors_saved_path
                ))

            st.markdown(t('spectra_report.transfer_title'))

            st.caption(t('spectra_report.transfer_caption'))

            if st.button(
                t('spectra_report.transfer_button'),
                type="primary",
                key="use_selected_descriptors_for_qspr"
            ):
                try:
                    st.session_state.spectral_descriptors_transferred_ready = True
                    st.session_state.spectral_source_autoselect_requested = True
                    st.session_state.keep_spectra_expander_open = True
                    st.session_state.qspr_descriptor_matrix_ready_message = ""
                    st.session_state.pending_qspr_descriptor_bundle = None
                    st.session_state.pending_qspr_descriptor_bundle_ready = False
                    st.session_state.pending_qspr_descriptor_bundle_message = ""

                    invalidate_descriptor_state()

                    add_log(
                        t('spectra_report.transfer_log',
                            rows=spectral_df.shape[0],
                            cols=spectral_df.shape[1]
                        )
                    )

                    st.success(t('spectra_report.transfer_ready',
                        rows=spectral_df.shape[0],
                        cols=spectral_df.shape[1]
                    ))
                    st.rerun()

                except Exception as e:
                    st.error(t('spectra_report.transfer_error', error=e))

if st.session_state.get("qspr_descriptor_matrix_ready_message"):
    st.success(st.session_state.qspr_descriptor_matrix_ready_message)

# ------------------------------------------------------------------
# Descriptor source

st.subheader(t('descriptor_source.subheader'))

DESCRIPTOR_SOURCE_OPTIONS = {
    "calculate": "descriptor_source.option_calculate",
    "file": "descriptor_source.option_file",
}

# миграция старых значений из старых сессий
old_source_mode = st.session_state.get("descriptor_source_mode", "calculate")

if old_source_mode not in DESCRIPTOR_SOURCE_OPTIONS:
    old_text = str(old_source_mode)

    if old_text in {
        "Рассчитать дескрипторы программой",
        t("descriptor_source.option_calculate"),
        t("spectra.source_mode_calc"),
    }:
        st.session_state.descriptor_source_mode = "calculate"
    elif old_text in {
        "Использовать дескрипторы из файла",
        t("descriptor_source.option_file"),
    }:
        st.session_state.descriptor_source_mode = "file"
    else:
        st.session_state.descriptor_source_mode = "calculate"

descriptor_source_mode = st.radio(
    t("descriptor_source.radio_label"),
    options=list(DESCRIPTOR_SOURCE_OPTIONS.keys()),
    index=list(DESCRIPTOR_SOURCE_OPTIONS.keys()).index(
        st.session_state.get("descriptor_source_mode", "calculate")
    ),
    format_func=lambda key: t(DESCRIPTOR_SOURCE_OPTIONS[key]),
    key="descriptor_source_mode_radio_v2"
)

if descriptor_source_mode != st.session_state.descriptor_source_mode:
    previous_descriptor_source_mode = st.session_state.descriptor_source_mode

    keep_connected_matrix = (
        st.session_state.get("desc_calculated", False)
        and st.session_state.get("descriptor_calculation_mode", "") == "spectral_or_combined"
        and st.session_state.get("X_all") is not None
        and st.session_state.get("y_all") is not None
        and st.session_state.get("desc_names") is not None
    )

    st.session_state.descriptor_source_mode = descriptor_source_mode

    if keep_connected_matrix:
        add_log(t("descriptor_source.log_matrix_kept"))
    else:
        invalidate_descriptor_state()

        add_log(t(
            "descriptor_source.log_source_changed",
            old=previous_descriptor_source_mode,
            new=descriptor_source_mode
        ))

if descriptor_source_mode == "file":
    st.info(t('descriptor_source.file_info'))

    excluded_cols = ["SMILES", target_col]
    optional_meta_cols = ["compound_id", "name", "CAS", "cas", "source", "units"]
    excluded_cols += [c for c in optional_meta_cols if c in data.columns]

    candidate_descriptor_cols = [c for c in data.columns if c not in excluded_cols]

    numeric_like_cols = []

    for col in candidate_descriptor_cols:
        test_series = pd.to_numeric(data[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        if test_series.notna().mean() >= 0.7:
            numeric_like_cols.append(col)

    st.write(t('descriptor_source.found_descriptors', count=len(numeric_like_cols)))

    custom_descriptor_cols = st.multiselect(
        t('descriptor_source.select_columns'),
        numeric_like_cols,
        default=numeric_like_cols,
        key="custom_descriptor_cols_multiselect"
    )

    st.session_state.custom_descriptor_cols = custom_descriptor_cols

    descriptor_structure_mismatch = bool(
        st.session_state.get("uploaded_descriptor_structure_mismatch", False)
    )
    if descriptor_structure_mismatch:
        st.error(
            st.session_state.get(
                "uploaded_descriptor_structure_mismatch_message",
                "Uploaded descriptors may not match the current standardized SMILES."
            )
        )
        st.caption(t("descriptor_source.structure_mismatch_recommendation"))
        allow_mismatched_uploaded_descriptors = st.checkbox(
            t("descriptor_source.confirm_structure_match"),
            value=False,
            key="allow_mismatched_uploaded_descriptors",
        )
    else:
        allow_mismatched_uploaded_descriptors = True

    leakage_df = qspr_detect_data_leakage_columns(
        descriptor_cols=custom_descriptor_cols,
        target_col=target_col,
        data=data,
        y=pd.to_numeric(
            data[target_col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce"
        ),
        language_cache_key=st.session_state.get("lang", "ru"),
    )

    qspr_show_data_leakage_warning(
        leakage_df,
        title=t('descriptor_source.leakage_warning_title')
    )

    if st.button(t('descriptor_source.use_button'), type="primary"):
        try:
            if descriptor_structure_mismatch and not allow_mismatched_uploaded_descriptors:
                st.error(t("descriptor_source.structure_mismatch_blocked"))
                st.stop()

            leakage_df = qspr_detect_data_leakage_columns(
                descriptor_cols=st.session_state.custom_descriptor_cols,
                target_col=target_col,
                data=data,
                y=pd.to_numeric(
                    data[target_col].astype(str).str.replace(",", ".", regex=False),
                    errors="coerce"
                ),
                language_cache_key=st.session_state.get("lang", "ru"),
            )

            if qspr_leakage_has_blockers(leakage_df):
                qspr_show_data_leakage_warning(
                    leakage_df,
                    title=t('descriptor_source.leakage_stopped_title')
                )
                st.error(t('descriptor_source.leakage_stopped_error'))
                st.stop()

            bundle = qspr_core.qspr_prepare_custom_descriptors_from_file(
                data=data,
                target_col=target_col,
                descriptor_cols=st.session_state.custom_descriptor_cols,
                smiles_col=smiles_col_current
            )

            store_descriptor_bundle(bundle, "custom_descriptors")
            st.session_state.descriptor_calculation_mode = "custom_descriptors"

            descriptors_df = bundle["df_desc"].copy()
            descriptor_row_positions = pd.to_numeric(
                pd.Series(bundle.get("row_positions", bundle["valid_indices"])),
                errors="coerce",
            )
            if (
                descriptor_row_positions.isna().any()
                or not descriptor_row_positions.between(0, len(data) - 1).all()
            ):
                raise ValueError(
                    "Descriptor bundle row positions are not valid for the current dataset."
                )
            descriptor_row_positions = descriptor_row_positions.astype(int).tolist()
            descriptors_df["SMILES"] = data[smiles_col_current].iloc[descriptor_row_positions].values
            descriptors_df[target_col] = bundle["y_all"]
            cols = ["SMILES", target_col] + [c for c in descriptors_df.columns if c not in ["SMILES", target_col]]
            descriptors_df = descriptors_df[cols]

            qspr_core.qspr_save_results_auto(descriptors_df, "custom_descriptors", target_col, len(bundle["y_all"]))

            st.success(t('descriptor_source.use_success',
                n_desc=len(bundle['desc_names']),
                n_compounds=len(bundle['y_all'])
            ))
            add_log(t('descriptor_source.log_used',
                n_desc=len(bundle['desc_names'])
            ))

        except Exception as e:
            st.error(t('descriptor_source.use_error', error=e))

else:
    st.subheader(t("descriptor_settings.matrix_builder_title"))
    st.caption(t("descriptor_settings.matrix_builder_caption"))

    # Keep this block at a stable frontend path when comparison results appear.
    # Older Streamlit frontends can otherwise confuse a prior element with a block.
    with st.container():
        comparison = st.session_state.get("descriptor_comparison")
        if (isinstance(comparison, dict) and comparison.get("signature") == st.session_state.get("dataset_signature")
                and comparison.get("target") == target_col and comparison.get("smiles") == smiles_col_current):
            comparison_data = comparison["data"]
            comparison_sources = comparison["sources"]
            scenarios = descriptor_coverage_options.compare_source_combinations(
                comparison_data, target_col, smiles_col_current, comparison_sources
            )
            source_labels = {"molecular": t("descriptor_coverage.source_molecular"), "xTB": "xTB",
                             "Morfeus": "Morfeus", "DScribe": "DScribe", "IR": "IR", "Mass": "Mass"}
            with st.expander(t("descriptor_coverage.compare_title"), expanded=True):
                st.caption(t("descriptor_coverage.compare_explanation"))
                if st.session_state.get("descriptor_comparison_build_error"):
                    st.warning(st.session_state.descriptor_comparison_build_error)
                summary = pd.DataFrame([
                    {t("descriptor_coverage.compare_sources"): " + ".join(source_labels[n] for n in item["sources"]),
                     t("descriptor_coverage.summary_rows"): item["count"]}
                    for item in scenarios
                ])
                st.dataframe(summary, hide_index=True, width="stretch")
                scenario_index = st.selectbox(
                    t("descriptor_coverage.compare_select"), range(len(scenarios)),
                    format_func=lambda i: " + ".join(source_labels[n] for n in scenarios[i]["sources"])
                                          + f" — {scenarios[i]['count']}",
                    key="descriptor_comparison_choice",
                )
                selected_scenario = scenarios[scenario_index]
                positions = set(selected_scenario["positions"])
                view = pd.DataFrame({"row_position": np.arange(len(comparison_data)),
                                     "SMILES": comparison_data[smiles_col_current].to_numpy(),
                                     target_col: comparison_data[target_col].to_numpy()})
                for field in ("record_id", "source_index", "name"):
                    if field in comparison_data and field not in view:
                        view[field] = comparison_data[field].to_numpy()
                for name in selected_scenario["sources"]:
                    view[source_labels[name]] = [i in comparison_sources[name] for i in range(len(view))]
                view[t("descriptor_coverage.compare_included")] = [i in positions for i in range(len(view))]
                numeric_targets = qspr_core.qspr_to_numeric(comparison_data[target_col]).to_numpy(dtype=float)
                view[t("descriptor_coverage.reason_column")] = [
                    "; ".join(([t("descriptor_coverage.reason_target_missing")] if not np.isfinite(numeric_targets[i]) else [])
                              + [t("descriptor_coverage.reason_source_missing", source=source_labels[name])
                                 for name in selected_scenario["sources"] if i not in comparison_sources[name]])
                    for i in range(len(view))
                ]
                st.dataframe(view, hide_index=True, width="stretch")
                st.download_button(t("descriptor_coverage.compare_download"), qspr_core.qspr_csv_download_bytes(view),
                                   "descriptor_variant.csv", "text/csv", key="download_descriptor_variant")
                def apply_descriptor_comparison():
                    chosen = set(scenarios[st.session_state.descriptor_comparison_choice]["sources"])
                    st.session_state.use_molecular_descriptors_source = "molecular" in chosen
                    st.session_state.use_quantum_descriptors_source = bool(chosen & {"xTB", "Morfeus", "DScribe"})
                    for source, key in (("xTB", "use_xtb_descriptors_source"),
                                        ("Morfeus", "use_morfeus_descriptors_source"),
                                        ("DScribe", "use_dscribe_descriptors_source")):
                        st.session_state[key] = source in chosen
                    st.session_state.use_spectral_descriptors_source = bool(chosen & {"IR", "Mass"})
                    if chosen & {"IR", "Mass"}:
                        st.session_state.spectral_descriptor_type = ("IR + Mass" if {"IR", "Mass"} <= chosen
                                                                     else "IR" if "IR" in chosen else "Mass")
                    invalidate_descriptor_state()
                st.button(t("descriptor_coverage.compare_apply"), on_click=apply_descriptor_comparison,
                          disabled=not selected_scenario["count"], key="apply_descriptor_comparison")
                st.caption(t("descriptor_coverage.compare_recalculate"))

    spectral_ready_for_source = (
        st.session_state.get("spectral_descriptors_transferred_ready", False)
        or (
            st.session_state.get("desc_calculated", False)
            and st.session_state.get("descriptor_calculation_mode", "") == "spectral_or_combined"
        )
        or isinstance(st.session_state.get("spectral_descriptors_df"), pd.DataFrame)
    )

    if (
        st.session_state.pop("spectral_source_autoselect_requested", False)
        and not qspr_is_online_mode()
    ):
        st.session_state.use_spectral_descriptors_source = True

    col_desc_source_1, col_desc_source_2, col_desc_source_3 = st.columns(3)

    with col_desc_source_1:
        use_molecular_descriptors_source = st.checkbox(
            t('descriptor_settings.checkbox_molecular'),
            value=True,
            key="use_molecular_descriptors_source"
        )
        molecular_mode_container = st.container()

    with col_desc_source_2:
        use_quantum_descriptors_source = st.checkbox(
            t('descriptor_settings.checkbox_quantum'),
            value=False,
            disabled=qspr_is_online_mode(),
            key="use_quantum_descriptors_source"
        )
        if qspr_is_online_mode():
            st.caption(ONLINE_LOCK_MESSAGE)

    with col_desc_source_3:
        use_spectral_descriptors_source = st.checkbox(
            t('descriptor_settings.checkbox_spectral'),
            disabled=qspr_is_online_mode(),
            key="use_spectral_descriptors_source"
        )
        if qspr_is_online_mode():
            st.caption(ONLINE_LOCK_MESSAGE)

    # По умолчанию подисточники квантово-химического блока выключены.
    use_xtb_descriptors_source = False
    use_morfeus_descriptors_source = False
    use_dscribe_descriptors_source = False

    if qspr_is_online_mode():
        use_quantum_descriptors_source = False
        use_spectral_descriptors_source = False

    with st.expander(t("descriptor_settings.quality_filter_title"), expanded=False):
        max_descriptor_missing_fraction = st.slider(
            t("descriptor_settings.quality_filter_max_missing"),
            min_value=0.0,
            max_value=0.9,
            value=0.30,
            step=0.05,
            key="max_descriptor_missing_fraction",
            help=t("descriptor_settings.quality_filter_help"),
        )

    (
        descriptor_tab_molecular,
        descriptor_tab_quantum,
        descriptor_tab_spectral,
    ) = st.tabs([
        t("descriptor_settings.tab_molecular"),
        t("descriptor_settings.tab_quantum"),
        t("descriptor_settings.tab_spectral"),
    ])

    descriptor_matrix_container = st.container()

    if use_morfeus_descriptors_source and not morfeus_available:
        st.warning(t('descriptor_settings.morfeus_not_available', error=morfeus_import_error))

    with descriptor_tab_quantum:
        if use_quantum_descriptors_source:
            with st.expander(t('descriptor_settings.quantum_expander'), expanded=True):
                st.markdown(t('descriptor_settings.quantum_sources_title'))

                col_q_1, col_q_2, col_q_3 = st.columns(3)

                with col_q_1:
                    use_xtb_descriptors_source = st.checkbox(
                        t('descriptor_settings.xtb_checkbox'),
                        value=True,
                        key="use_xtb_descriptors_source"
                    )

                with col_q_2:
                    use_morfeus_descriptors_source = st.checkbox(
                        t('descriptor_settings.morfeus_checkbox'),
                        value=False,
                        key="use_morfeus_descriptors_source"
                    )

                with col_q_3:
                    use_dscribe_descriptors_source = st.checkbox(
                        t('descriptor_settings.dscribe_checkbox'),
                        value=False,
                        key="use_dscribe_descriptors_source"
                    )

                if use_morfeus_descriptors_source and not morfeus_available:
                    st.warning(t('descriptor_settings.morfeus_not_available', error=morfeus_import_error))
                if use_dscribe_descriptors_source and not dscribe_available:
                    st.warning(t('descriptor_settings.dscribe_not_available', error=dscribe_import_error))

                with st.expander(t('descriptor_settings.bank_expander'), expanded=False):
                    use_descriptor_bank = st.checkbox(
                        t('descriptor_settings.bank_use_checkbox'),
                        value=True,
                        key="use_descriptor_bank",
                    )

                    save_descriptor_bank = st.checkbox(
                        t('descriptor_settings.bank_save_checkbox'),
                        value=True,
                        key="save_descriptor_bank",
                    )

                    st.caption(t('descriptor_settings.bank_caption'))

                # ------------------------------------------------------------
                # xTB settings

                if use_xtb_descriptors_source:
                    st.markdown(t('descriptor_settings.xtb_title'))

                    col_xtb_1, col_xtb_2, col_xtb_3 = st.columns(3)

                    with col_xtb_1:
                        xtb_method = st.selectbox(
                            t('descriptor_settings.xtb_method_label'),
                            ["GFN2-xTB", "GFN1-xTB", "GFN0-xTB"],
                            index=0,
                            key="xtb_method"
                        )

                        xtb_accuracy = st.number_input(
                            t('descriptor_settings.xtb_accuracy_label'),
                            min_value=0.01,
                            max_value=10.0,
                            value=1.0,
                            step=0.1,
                            key="xtb_accuracy"
                        )

                    with col_xtb_2:
                        xtb_charge = st.number_input(
                            t('descriptor_settings.xtb_charge_label'),
                            min_value=-10,
                            max_value=10,
                            value=0,
                            step=1,
                            key="xtb_charge"
                        )

                        xtb_etemp = st.number_input(
                            t('descriptor_settings.xtb_temp_label'),
                            min_value=0.0,
                            max_value=10000.0,
                            value=300.0,
                            step=50.0,
                            key="xtb_etemp"
                        )

                    with col_xtb_3:
                        xtb_uhf = st.number_input(
                            t('descriptor_settings.xtb_uhf_label'),
                            min_value=0,
                            max_value=20,
                            value=0,
                            step=1,
                            key="xtb_uhf"
                        )

                        xtb_max_iter = st.number_input(
                            t('descriptor_settings.xtb_iter_label'),
                            min_value=50,
                            max_value=2000,
                            value=250,
                            step=50,
                            key="xtb_max_iter"
                        )

                    xtb_optimize_rdkit = st.checkbox(
                        t('descriptor_settings.xtb_optimize_checkbox'),
                        value=True,
                        key="xtb_optimize_rdkit"
                    )

                    xtb_conformer_mode = st.selectbox(
                        t("descriptor_settings.xtb_conformer_mode"),
                        ["fast", "standard", "ensemble"],
                        index=0,
                        format_func=lambda value: {
                            "fast": t("descriptor_settings.xtb_conformer_fast"),
                            "standard": t("descriptor_settings.xtb_conformer_standard"),
                            "ensemble": t("descriptor_settings.xtb_conformer_ensemble"),
                        }.get(value, value),
                        key="xtb_conformer_mode",
                    )

                    xtb_conformer_count = st.number_input(
                        t("descriptor_settings.xtb_conformer_count"),
                        min_value=1,
                        max_value=50,
                        value=1,
                        step=1,
                        key="xtb_conformer_count",
                    )

                    xtb_max_embed_attempts = st.number_input(
                        t("descriptor_settings.xtb_max_embed_attempts"),
                        min_value=1,
                        max_value=100,
                        value=20,
                        step=1,
                        key="xtb_max_embed_attempts",
                    )

                    xtb_limit = st.number_input(
                        t('descriptor_settings.xtb_limit_label'),
                        min_value=0,
                        value=0,
                        step=10,
                        key="xtb_limit"
                    )
                    xtb_sampling_strategy = st.selectbox(
                        t("descriptor_settings.xtb_sampling_strategy"),
                        ["first", "random", "property_range"],
                        index=0,
                        format_func=lambda value: {
                            "first": t("descriptor_settings.xtb_sampling_first"),
                            "random": t("descriptor_settings.xtb_sampling_random"),
                            "property_range": t("descriptor_settings.xtb_sampling_property_range"),
                        }.get(value, value),
                        key="xtb_sampling_strategy",
                    )
                    xtb_merge_policy = st.selectbox(
                        t("descriptor_settings.xtb_merge_policy"),
                        ["inner", "left"],
                        index=0,
                        format_func=lambda value: {
                            "inner": t("descriptor_settings.xtb_merge_inner"),
                            "left": t("descriptor_settings.xtb_merge_left"),
                        }.get(value, value),
                        key="xtb_merge_policy",
                    )

                    show_markdown_help(
                        t('descriptor_settings.xtb_help_title'),
                        os.path.join(HELP_DIR, "xtb_settings_help.md"),
                        expanded=False
                    )

                # ------------------------------------------------------------
                # morfeus settings

                if use_morfeus_descriptors_source:
                    st.markdown(t('descriptor_settings.morfeus_title'))

                    morfeus_calc_sasa = st.checkbox(
                        t('descriptor_settings.morfeus_sasa_checkbox'),
                        value=True,
                        key="morfeus_calc_sasa"
                    )

                    morfeus_calc_dispersion = st.checkbox(
                        t('descriptor_settings.morfeus_dispersion_checkbox'),
                        value=True,
                        key="morfeus_calc_dispersion"
                    )

                    morfeus_calc_xtb = st.checkbox(
                        t('descriptor_settings.morfeus_xtb_checkbox'),
                        value=True,
                        key="morfeus_calc_xtb"
                    )

                    morfeus_optimize_3d = st.checkbox(
                        t('descriptor_settings.morfeus_optimize_checkbox'),
                        value=True,
                        key="morfeus_optimize_3d"
                    )

                    morfeus_limit = st.number_input(
                        t('descriptor_settings.morfeus_limit_label'),
                        min_value=0,
                        value=0,
                        step=10,
                        key="morfeus_limit"
                    )

                    st.caption(t('descriptor_settings.morfeus_caption'))

                # ------------------------------------------------------------
                # DScribe settings

                if use_dscribe_descriptors_source:
                    st.markdown(t('descriptor_settings.dscribe_title'))

                    dscribe_descriptor_type = st.selectbox(
                        t('descriptor_settings.dscribe_type_label'),
                        [t('descriptor_settings.dscribe_type_coulomb')],
                        index=0,
                        key="dscribe_descriptor_type"
                    )

                    dscribe_max_atoms = st.number_input(
                        t('descriptor_settings.dscribe_max_atoms_label'),
                        min_value=5,
                        max_value=300,
                        value=60,
                        step=5,
                        key="dscribe_max_atoms"
                    )

                    dscribe_optimize_3d = st.checkbox(
                        t('descriptor_settings.dscribe_optimize_checkbox'),
                        value=True,
                        key="dscribe_optimize_3d"
                    )

                    dscribe_limit = st.number_input(
                        t('descriptor_settings.dscribe_limit_label'),
                        min_value=0,
                        value=0,
                        step=10,
                        key="dscribe_limit"
                    )

                    st.caption(t('descriptor_settings.dscribe_caption'))

    if (
        not use_molecular_descriptors_source
        and not use_xtb_descriptors_source
        and not use_morfeus_descriptors_source
        and not use_dscribe_descriptors_source
        and not use_spectral_descriptors_source
    ):
        st.warning(t('descriptor_settings.warning_select_descriptor_type'))

    mode = None
    allowed_rdkit_names = []
    allowed_mordred_names = []
    allowed_padel_names = []

if (
    use_molecular_descriptors_source
    or use_xtb_descriptors_source
    or use_morfeus_descriptors_source
    or use_dscribe_descriptors_source
    or use_spectral_descriptors_source
):
    online_heavy_descriptor_mode = False
    with molecular_mode_container:
        if use_molecular_descriptors_source:
            DESCRIPTOR_MODE_OPTIONS = {
                "rdkit_fast": "descriptor_mode.speed",
                "mordred": "descriptor_mode.extended",
                "mordred_padel_unique": "descriptor_mode.smart",
                "max_coverage": "descriptor_mode.accuracy",
            }

            DESCRIPTOR_MODE_HELP = {
                "rdkit_fast": "descriptor_mode.help_speed",
                "mordred": "descriptor_mode.help_extended",
                "mordred_padel_unique": "descriptor_mode.help_smart",
                "max_coverage": "descriptor_mode.help_accuracy",
            }

            # Streamlit removes widget state when its block is hidden. Preserve the
            # user's molecular mode independently while spectral-only variants run.
            mode_key = "descriptor_mode_radio_v2"
            saved_mode_key = "descriptor_mode_saved_v1"
            default_mode = "rdkit_fast" if qspr_is_online_mode() else "mordred"
            if mode_key not in st.session_state:
                st.session_state[mode_key] = st.session_state.get(saved_mode_key, default_mode)
            if st.session_state[mode_key] == "max_accuracy":
                st.session_state[mode_key] = "max_coverage"
            if st.session_state[mode_key] not in DESCRIPTOR_MODE_OPTIONS:
                st.session_state[mode_key] = default_mode
            st.session_state[saved_mode_key] = st.session_state[mode_key]

            def save_molecular_descriptor_mode():
                st.session_state[saved_mode_key] = st.session_state[mode_key]

            mode = st.radio(
                t("descriptor_mode.radio_label"),
                options=list(DESCRIPTOR_MODE_OPTIONS.keys()),
                index=None,
                format_func=lambda key: t(DESCRIPTOR_MODE_OPTIONS[key]),
                key=mode_key,
                on_change=save_molecular_descriptor_mode,
            )

            st.caption(
                t("descriptor_mode.help_prefix") + " " + t(DESCRIPTOR_MODE_HELP[mode])
            )

            built_comparison = st.session_state.get("descriptor_comparison") or {}
            built_molecular_mode = built_comparison.get("molecular_mode")
            if (st.session_state.get("desc_calculated", False)
                    and built_molecular_mode in DESCRIPTOR_MODE_OPTIONS
                    and built_molecular_mode != mode):
                st.warning(t("descriptor_mode.recalculate_after_change",
                             mode=t(DESCRIPTOR_MODE_OPTIONS[built_molecular_mode])))

            online_heavy_descriptor_mode = qspr_is_online_mode() and mode != "rdkit_fast"
            if online_heavy_descriptor_mode:
                qspr_online_lock_notice(t("descriptor_settings.online_heavy_descriptor_modes"))

    with descriptor_tab_molecular:
        if use_molecular_descriptors_source:
            (
                allowed_rdkit_names,
                allowed_mordred_names,
                allowed_padel_names
            ) = qspr_descriptor_group_selection_ui(
                mode=mode,
                desc_lists=st.session_state.desc_lists
            )

        else:
            st.info(t("descriptor_settings.molecular_disabled"))

    with descriptor_tab_spectral:
        if use_spectral_descriptors_source:
            render_spectra_descriptor_workbench()

            spectral_df_for_status = st.session_state.get("spectral_descriptors_df")
            if isinstance(spectral_df_for_status, pd.DataFrame) and not spectral_df_for_status.empty:
                st.success(t(
                    "descriptor_settings.spectral_ready",
                    rows=spectral_df_for_status.shape[0],
                    cols=spectral_df_for_status.shape[1],
                ))
            else:
                spectral_report_for_status = st.session_state.get("spectral_descriptors_report")
                if isinstance(spectral_report_for_status, dict):
                    st.warning(t(
                        "descriptor_settings.spectral_connected_empty",
                        hits=int(spectral_report_for_status.get("descriptor_cache_hits", 0) or 0),
                        misses=int(spectral_report_for_status.get("descriptor_cache_misses", 0) or 0),
                    ))
                else:
                    st.warning(t("descriptor_settings.spectral_enabled_not_calculated"))
        else:
            st.info(t("descriptor_settings.spectral_disabled"))

    with descriptor_matrix_container:
        st.subheader(t("descriptor_settings.final_matrix_title"))
        selected_summary = []
        if use_molecular_descriptors_source:
            selected_summary.append(t("descriptor_settings.selected_molecular"))
        if use_xtb_descriptors_source or use_morfeus_descriptors_source or use_dscribe_descriptors_source:
            selected_summary.append(t("descriptor_settings.selected_quantum"))
        if use_spectral_descriptors_source:
            selected_summary.append(t("descriptor_settings.selected_spectral"))
        st.caption(t(
            "descriptor_settings.selected_for_matrix",
            sources=", ".join(selected_summary) if selected_summary else t("descriptor_settings.selected_none"),
        ))
        if (
            use_molecular_descriptors_source
            or use_xtb_descriptors_source
            or use_morfeus_descriptors_source
            or use_dscribe_descriptors_source
            or use_spectral_descriptors_source
        ):

            if st.button(
                t('descriptor_calc.calculate_button'),
                type="primary",
                disabled=online_heavy_descriptor_mode,
            ):
                comparison_created = False
                try:
                    st.session_state.pop("descriptor_comparison_build_error", None)
                    invalidate_descriptor_state()
                    current_df = data.copy()
                    bundle = None
                    source_label = ""
                    selected_descriptor_sources = []
                    descriptor_source_selection = {
                        t("descriptor_coverage.source_molecular"): bool(use_molecular_descriptors_source),
                        "xTB": bool(use_xtb_descriptors_source),
                        "Morfeus": bool(use_morfeus_descriptors_source),
                        "DScribe": bool(use_dscribe_descriptors_source),
                        t("descriptor_coverage.source_spectral"): bool(use_spectral_descriptors_source),
                    }
                    descriptor_source_row_sets = {}

                    if use_molecular_descriptors_source:
                        selected_descriptor_sources.append(t('descriptor_calc.source_molecular'))

                    if use_xtb_descriptors_source:
                        selected_descriptor_sources.append(t('descriptor_calc.source_xtb'))

                    if use_morfeus_descriptors_source:
                        selected_descriptor_sources.append(t('descriptor_calc.source_morfeus'))

                    if use_dscribe_descriptors_source:
                        selected_descriptor_sources.append(t('descriptor_calc.source_dscribe'))

                    if use_spectral_descriptors_source:
                        selected_descriptor_sources.append("Спектральные дескрипторы")

                    total_descriptor_sources = len(selected_descriptor_sources)
                    current_descriptor_source_step = [0]

                    overall_progress_bar = st.progress(0)
                    overall_progress_text = st.empty()

                    def update_overall_descriptor_progress(source_name):
                        current_descriptor_source_step[0] += 1

                        if total_descriptor_sources > 0:
                            overall_progress_bar.progress(
                                min(
                                    current_descriptor_source_step[0] / total_descriptor_sources,
                                    1.0
                                )
                            )

                        overall_progress_text.caption(t('descriptor_calc.progress_text',
                            done=current_descriptor_source_step[0],
                            total=total_descriptor_sources,
                            source=source_name
                        ))


                    if use_molecular_descriptors_source:
                        with st.spinner(t('descriptor_calc.spinner_molecular')):
                            bundle = qspr_core.qspr_calculate_molecular_descriptors(
                                data=data,
                                smiles_col=smiles_col_current,
                                target_col=target_col,
                                mode=mode,
                                desc_lists=st.session_state.desc_lists,
                                allowed_rdkit_names=allowed_rdkit_names,
                                allowed_mordred_names=allowed_mordred_names,
                                allowed_padel_names=allowed_padel_names,
                                max_descriptor_missing_fraction=float(max_descriptor_missing_fraction),
                            )

                        source_label = "molecular_calculated"
                        descriptor_source_row_sets[t("descriptor_coverage.source_molecular")] = set(
                            int(pos) for pos in bundle.get("valid_indices", [])
                        )
                        update_overall_descriptor_progress(t('descriptor_calc.source_molecular'))

                    if use_xtb_descriptors_source:
                        xtb_max_molecules = None if int(xtb_limit) <= 0 else int(xtb_limit)

                        use_descriptor_bank = bool(st.session_state.get("use_descriptor_bank", True))
                        save_descriptor_bank = bool(st.session_state.get("save_descriptor_bank", True))
                        xtb_can_calculate = bool(getattr(qspr_core, "xtb_python_available", xtb_python_available))

                        xtb_use_bank_default_profile = (
                            use_descriptor_bank
                            and str(xtb_method) == "GFN2-xTB"
                            and int(xtb_charge) == 0
                            and int(xtb_uhf) == 0
                            and abs(float(xtb_accuracy) - 1.0) < 1e-12
                            and abs(float(xtb_etemp) - 300.0) < 1e-12
                            and int(xtb_max_iter) == 250
                            and bool(xtb_optimize_rdkit) is True
                            and str(xtb_conformer_mode) == "fast"
                            and int(xtb_conformer_count) == 1
                            and int(xtb_max_embed_attempts) == 20
                        )

                        xtb_input_data = qspr_core.qspr_select_xtb_work_rows(
                            data=data,
                            target_col=target_col,
                            max_molecules=xtb_max_molecules,
                            sampling_strategy=str(xtb_sampling_strategy),
                            random_seed=1,
                        )

                        if use_descriptor_bank and not xtb_use_bank_default_profile:
                            st.warning(t('descriptor_calc.warning_xtb_bank_profile'))

                        if xtb_use_bank_default_profile:
                            cached_xtb_df, xtb_missing_df, bank_report = descriptor_bank_core.descriptor_bank_get_cached_and_missing(
                                df=xtb_input_data,
                                smiles_col=smiles_col_current,
                                descriptor_family="quantum",
                                descriptor_source="xtb",
                                descriptor_profile="default",
                                max_molecules=None,
                            )

                            descriptor_bank_core.descriptor_bank_show_report(
                                bank_report,
                                title=t('descriptor_calc.bank_xtb_title'),
                            )

                            calculated_xtb_df = pd.DataFrame()
                            calculated_xtb_report = {}

                            if not xtb_missing_df.empty:
                                if xtb_can_calculate:
                                    with st.spinner(t('descriptor_calc.spinner_xtb_missing')):
                                        calculated_xtb_df, calculated_xtb_report = qspr_core.qspr_calc_xtb_descriptors_dataframe(
                                            data=xtb_missing_df,
                                            smiles_col=smiles_col_current,
                                            target_col=target_col,
                                            method=xtb_method,
                                            charge=int(xtb_charge),
                                            uhf=int(xtb_uhf),
                                            accuracy=float(xtb_accuracy),
                                            electronic_temperature=float(xtb_etemp),
                                            max_iterations=int(xtb_max_iter),
                                            random_seed=1,
                                            conformer_mode=str(xtb_conformer_mode),
                                            conformer_count=int(xtb_conformer_count),
                                            max_embed_attempts=int(xtb_max_embed_attempts),
                                            optimize_with_rdkit=bool(xtb_optimize_rdkit),
                                            max_molecules=None,
                                        )

                                    if save_descriptor_bank and calculated_xtb_df is not None and not calculated_xtb_df.empty:
                                        try:
                                            calculated_xtb_df["descriptor_profile"] = "default"
                                            calculated_xtb_df["xtb_method"] = str(xtb_method)
                                            calculated_xtb_df["xtb_charge_setting"] = int(xtb_charge)
                                            calculated_xtb_df["xtb_uhf_setting"] = int(xtb_uhf)
                                            calculated_xtb_df["xtb_accuracy_setting"] = float(xtb_accuracy)
                                            calculated_xtb_df["xtb_electronic_temperature_setting"] = float(xtb_etemp)
                                            calculated_xtb_df["xtb_conformer_mode_setting"] = str(xtb_conformer_mode)
                                            calculated_xtb_df["xtb_conformer_count_setting"] = int(xtb_conformer_count)
                                            calculated_xtb_df["xtb_max_embed_attempts_setting"] = int(xtb_max_embed_attempts)
                                            calculated_xtb_df["xtb_max_iterations_setting"] = int(xtb_max_iter)
                                            calculated_xtb_df["xtb_rdkit_optimize_setting"] = bool(xtb_optimize_rdkit)
                                            calculated_xtb_df["xtb_random_seed_setting"] = 1

                                            descriptor_bank_core.descriptor_bank_append(
                                                desc_df=calculated_xtb_df,
                                                descriptor_family="quantum",
                                                descriptor_source="xtb",
                                                descriptor_profile="default",
                                                target_col=target_col,
                                            )
                                            st.success(t('descriptor_calc.xtb_bank_success'))
                                        except Exception as e:
                                            st.warning(t('descriptor_calc.xtb_bank_error', error=e))
                                else:
                                    st.warning(
                                        "xTB выбран, но xtb-python не доступен. Используем только готовые xTB-дескрипторы из банка; "
                                        "строки без готового xTB будут исключены из итоговой матрицы."
                                    )

                            if cached_xtb_df is not None and not cached_xtb_df.empty:
                                cached_xtb_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=cached_xtb_df,
                                    source_df=xtb_input_data,
                                    target_col=target_col,
                                )

                            if calculated_xtb_df is not None and not calculated_xtb_df.empty:
                                calculated_xtb_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=calculated_xtb_df,
                                    source_df=xtb_input_data,
                                    target_col=target_col,
                                )

                            xtb_parts = []

                            if cached_xtb_df is not None and not cached_xtb_df.empty:
                                xtb_parts.append(cached_xtb_df)

                            if calculated_xtb_df is not None and not calculated_xtb_df.empty:
                                xtb_parts.append(calculated_xtb_df)

                            if xtb_parts:
                                xtb_df = pd.concat(xtb_parts, ignore_index=True, sort=False)

                                if "_original_index" in xtb_df.columns:
                                    xtb_df = xtb_df.sort_values("_original_index").reset_index(drop=True)

                                xtb_report = dict(calculated_xtb_report or {})
                                xtb_report["descriptor_bank"] = bank_report
                            else:
                                xtb_df = pd.DataFrame()
                                xtb_report = {"descriptor_bank": bank_report}

                            if xtb_df.empty:
                                st.error(
                                    "xTB выбран, но для текущего датасета нет готовых xTB-дескрипторов в банке, "
                                    "а xtb-python в текущем окружении недоступен для досчёта."
                                )
                                st.stop()

                            st.session_state.xtb_descriptors_df = xtb_df
                            st.session_state.xtb_descriptors_report = xtb_report

                            with st.expander(t('descriptor_calc.xtb_table_expander'), expanded=True):
                                st.caption(t('descriptor_calc.xtb_table_caption'))

                                st.dataframe(
                                    xtb_df,
                                    width="stretch",
                                    hide_index=True
                                )

                            if use_molecular_descriptors_source:

                                bundle = qspr_append_xtb_to_bundle(
                                    base_bundle=bundle,
                                    xtb_df=xtb_df,
                                    target_col=target_col,
                                    merge_policy=str(xtb_merge_policy),
                                )
                                join_report = bundle.get("report", {})
                                descriptor_source_row_sets["xTB"] = set(join_report["xtb_matched_positions"])
                                lost_rows = int(join_report.get("rows_lost_by_xtb_join", 0) or 0)
                                if lost_rows > 0:
                                    st.warning(
                                        "xTB descriptors were available only for part of the molecular descriptor table: "
                                        f"before join {join_report.get('molecular_rows_before_xtb_join')}, "
                                        f"xTB valid {join_report.get('xtb_valid_rows_before_join')}, "
                                        f"after {join_report.get('xtb_join_type')} join {join_report.get('rows_after_xtb_join')}, "
                                        f"lost {lost_rows} rows."
                                    )
                                source_label = "molecular_plus_xtb"
                            else:
                                bundle = qspr_make_xtb_bundle_from_dataframe(
                                    xtb_df=xtb_df,
                                    target_col=target_col
                                )
                                descriptor_source_row_sets["xTB"] = set(
                                    int(pos) for pos in bundle.get("valid_indices", [])
                                )
                                source_label = "xtb_quantum_descriptors"

                            st.download_button(
                                t('descriptor_calc.xtb_download_button'),
                                xtb_df.to_csv(index=False).encode("utf-8-sig"),
                                "xtb_descriptors.csv",
                                "text/csv",
                                key="download_xtb_descriptors_csv_after_bank"
                            )
                            update_overall_descriptor_progress(t('descriptor_calc.source_xtb'))

                        else:
                            if not xtb_can_calculate:
                                st.error(t('descriptor_calc.error_xtb_not_available'))
                                st.stop()

                            with st.spinner(t('descriptor_calc.spinner_xtb_calculating')):
                                xtb_df, xtb_report = qspr_core.qspr_calc_xtb_descriptors_dataframe(
                                    data=xtb_input_data,
                                    smiles_col=smiles_col_current,
                                    target_col=target_col,
                                    method=xtb_method,
                                    charge=int(xtb_charge),
                                    uhf=int(xtb_uhf),
                                    accuracy=float(xtb_accuracy),
                                    electronic_temperature=float(xtb_etemp),
                                    max_iterations=int(xtb_max_iter),
                                    random_seed=1,
                                    conformer_mode=str(xtb_conformer_mode),
                                    conformer_count=int(xtb_conformer_count),
                                    max_embed_attempts=int(xtb_max_embed_attempts),
                                    optimize_with_rdkit=bool(xtb_optimize_rdkit),
                                    max_molecules=None,
                                    sampling_strategy=str(xtb_sampling_strategy),
                                )

                            st.session_state.xtb_descriptors_df = xtb_df
                            st.session_state.xtb_descriptors_report = xtb_report
                            with st.expander(t('descriptor_calc.xtb_table_expander'), expanded=True):
                                st.caption(t('descriptor_calc.xtb_table_caption'))

                                st.dataframe(
                                    xtb_df,
                                    width="stretch",
                                    hide_index=True
                                )

                            if use_molecular_descriptors_source:

                                bundle = qspr_append_xtb_to_bundle(
                                    base_bundle=bundle,
                                    xtb_df=xtb_df,
                                    target_col=target_col,
                                    merge_policy=str(xtb_merge_policy),
                                )
                                join_report = bundle.get("report", {})
                                descriptor_source_row_sets["xTB"] = set(join_report["xtb_matched_positions"])
                                lost_rows = int(join_report.get("rows_lost_by_xtb_join", 0) or 0)
                                if lost_rows > 0:
                                    st.warning(
                                        "xTB descriptors were available only for part of the molecular descriptor table: "
                                        f"before join {join_report.get('molecular_rows_before_xtb_join')}, "
                                        f"xTB valid {join_report.get('xtb_valid_rows_before_join')}, "
                                        f"after {join_report.get('xtb_join_type')} join {join_report.get('rows_after_xtb_join')}, "
                                        f"lost {lost_rows} rows."
                                    )
                                elif (
                                    str(join_report.get("xtb_join_type", "")).lower() == "left"
                                    and int(join_report.get("xtb_valid_rows_before_join", 0) or 0)
                                    < int(join_report.get("molecular_rows_before_xtb_join", 0) or 0)
                                ):
                                    st.warning(
                                        t("descriptor_calc.xtb_left_join_missing_warning")
                                    )
                                source_label = "molecular_plus_xtb"
                            else:
                                bundle = qspr_make_xtb_bundle_from_dataframe(
                                    xtb_df=xtb_df,
                                    target_col=target_col
                                )
                                descriptor_source_row_sets["xTB"] = set(
                                    int(pos) for pos in bundle.get("valid_indices", [])
                                )
                                source_label = "xtb_quantum_descriptors"

                            st.download_button(
                                t('descriptor_calc.xtb_download_button'),
                                xtb_df.to_csv(index=False).encode("utf-8-sig"),
                                "xtb_descriptors.csv",
                                "text/csv",
                                key="download_xtb_descriptors_csv_after_calc"
                            )
                            update_overall_descriptor_progress(t('descriptor_calc.source_xtb'))

                    if use_morfeus_descriptors_source:
                        if not morfeus_available:
                            st.error(t('descriptor_calc.morfeus_not_available', error=morfeus_import_error))
                            st.stop()

                        morfeus_max_molecules = (
                            None if int(morfeus_limit) <= 0 else int(morfeus_limit)
                        )

                        use_descriptor_bank = bool(st.session_state.get("use_descriptor_bank", True))
                        save_descriptor_bank = bool(st.session_state.get("save_descriptor_bank", True))

                        morfeus_use_bank_default_profile = (
                            use_descriptor_bank
                            and bool(morfeus_calc_sasa) is True
                            and bool(morfeus_calc_dispersion) is True
                            and bool(morfeus_calc_xtb) is True
                            and bool(morfeus_optimize_3d) is True
                        )

                        if use_descriptor_bank and not morfeus_use_bank_default_profile:
                            st.warning(t('descriptor_calc.morfeus_bank_profile_warning'))

                        if morfeus_use_bank_default_profile:
                            cached_morfeus_df, morfeus_missing_df, bank_report = descriptor_bank_core.descriptor_bank_get_cached_and_missing(
                                df=data,
                                smiles_col=smiles_col_current,
                                descriptor_family="3d",
                                descriptor_source="morfeus",
                                descriptor_profile="default",
                                max_molecules=morfeus_max_molecules,
                            )

                            descriptor_bank_core.descriptor_bank_show_report(
                                bank_report,
                                title=t('descriptor_calc.morfeus_bank_title'),
                            )

                            calculated_morfeus_df = pd.DataFrame()

                            if not morfeus_missing_df.empty:
                                progress_bar = st.progress(0)
                                progress_text = st.empty()

                                def morfeus_progress(done, total, message):
                                    if total > 0:
                                        progress_bar.progress(min(done / total, 1.0))
                                    progress_text.caption(message)

                                with st.spinner(t('descriptor_calc.spinner_morfeus_missing')):
                                    calculated_morfeus_df = morfeus_descriptor_core.calculate_morfeus_descriptors_for_dataframe(
                                        df=morfeus_missing_df,
                                        smiles_col=smiles_col_current,
                                        id_col=None,
                                        random_seed=42,
                                        optimize=bool(morfeus_optimize_3d),
                                        calc_sasa=bool(morfeus_calc_sasa),
                                        calc_dispersion=bool(morfeus_calc_dispersion),
                                        calc_xtb=bool(morfeus_calc_xtb),
                                        max_molecules=None,
                                        progress_callback=morfeus_progress
                                    )

                                progress_bar.empty()
                                progress_text.empty()

                                if save_descriptor_bank and calculated_morfeus_df is not None and not calculated_morfeus_df.empty:
                                    try:
                                        _morfeus_key_table = descriptor_bank_core.descriptor_bank_make_input_key_table(
                                            df=morfeus_missing_df,
                                            smiles_col=smiles_col_current,
                                            max_molecules=None,
                                        )

                                        calculated_morfeus_df = calculated_morfeus_df.copy()

                                        if "row_index" in calculated_morfeus_df.columns:
                                            calculated_morfeus_df["_original_index"] = pd.to_numeric(
                                                calculated_morfeus_df["row_index"],
                                                errors="coerce",
                                            ).astype("Int64")
                                        else:
                                            calculated_morfeus_df["_original_index"] = calculated_morfeus_df.index.astype("int64")

                                        calculated_morfeus_df = calculated_morfeus_df.merge(
                                            _morfeus_key_table[
                                                [
                                                    "_original_index",
                                                    "canonical_smiles",
                                                    "inchikey",
                                                    "bank_key",
                                                    "bank_key_status",
                                                ]
                                            ],
                                            on="_original_index",
                                            how="left",
                                        )

                                        calculated_morfeus_df["descriptor_profile"] = "default"
                                        calculated_morfeus_df["morfeus_calc_sasa_setting"] = bool(morfeus_calc_sasa)
                                        calculated_morfeus_df["morfeus_calc_dispersion_setting"] = bool(morfeus_calc_dispersion)
                                        calculated_morfeus_df["morfeus_calc_xtb_setting"] = bool(morfeus_calc_xtb)
                                        calculated_morfeus_df["morfeus_optimize_3d_setting"] = bool(morfeus_optimize_3d)
                                        calculated_morfeus_df["morfeus_random_seed_setting"] = 42

                                        descriptor_bank_core.descriptor_bank_append(
                                            desc_df=calculated_morfeus_df,
                                            descriptor_family="3d",
                                            descriptor_source="morfeus",
                                            descriptor_profile="default",
                                            target_col=target_col,
                                        )

                                        st.success(t('descriptor_calc.morfeus_bank_success'))

                                    except Exception as e:
                                        st.warning(t('descriptor_calc.morfeus_bank_error', error=e))

                            if cached_morfeus_df is not None and not cached_morfeus_df.empty:
                                cached_morfeus_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=cached_morfeus_df,
                                    source_df=data,
                                    target_col=target_col,
                                )

                            if calculated_morfeus_df is not None and not calculated_morfeus_df.empty:
                                calculated_morfeus_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=calculated_morfeus_df,
                                    source_df=data,
                                    target_col=target_col,
                                )

                            morfeus_parts = []

                            if cached_morfeus_df is not None and not cached_morfeus_df.empty:
                                morfeus_parts.append(cached_morfeus_df)

                            if calculated_morfeus_df is not None and not calculated_morfeus_df.empty:
                                morfeus_parts.append(calculated_morfeus_df)

                            if morfeus_parts:
                                morfeus_df = pd.concat(morfeus_parts, ignore_index=True, sort=False)

                                if "_original_index" in morfeus_df.columns:
                                    morfeus_df = morfeus_df.sort_values("_original_index").reset_index(drop=True)
                                elif "row_index" in morfeus_df.columns:
                                    morfeus_df = morfeus_df.sort_values("row_index").reset_index(drop=True)
                            else:
                                morfeus_df = pd.DataFrame()

                        else:
                            progress_bar = st.progress(0)
                            progress_text = st.empty()

                            def morfeus_progress(done, total, message):
                                if total > 0:
                                    progress_bar.progress(min(done / total, 1.0))
                                progress_text.caption(message)

                            with st.spinner(t('descriptor_calc.spinner_morfeus_3d')):
                                morfeus_df = morfeus_descriptor_core.calculate_morfeus_descriptors_for_dataframe(
                                    df=data,
                                    smiles_col=smiles_col_current,
                                    id_col=None,
                                    random_seed=42,
                                    optimize=bool(morfeus_optimize_3d),
                                    calc_sasa=bool(morfeus_calc_sasa),
                                    calc_dispersion=bool(morfeus_calc_dispersion),
                                    calc_xtb=bool(morfeus_calc_xtb),
                                    max_molecules=morfeus_max_molecules,
                                    progress_callback=morfeus_progress
                                )

                            progress_bar.empty()
                            progress_text.empty()

                        # Добавляем целевое свойство в morfeus_df.
                        # row_index хранит исходный индекс строки data.
                        if "row_index" in morfeus_df.columns:
                            morfeus_row_indices = pd.to_numeric(
                                morfeus_df["row_index"],
                                errors="coerce"
                            )

                            valid_row_mask = morfeus_row_indices.notna()
                            morfeus_df = morfeus_df.loc[valid_row_mask].copy()
                            morfeus_row_indices = morfeus_row_indices.loc[valid_row_mask].astype(int)
                            source_to_position = {
                                source_index: position
                                for position, source_index in enumerate(data.index.tolist())
                            }
                            morfeus_positions = morfeus_row_indices.map(source_to_position)
                            if morfeus_positions.isna().any():
                                numeric_positions = morfeus_row_indices.where(
                                    morfeus_row_indices.between(0, len(data) - 1)
                                )
                                morfeus_positions = morfeus_positions.fillna(numeric_positions)
                            valid_position_mask = morfeus_positions.notna()
                            morfeus_df = morfeus_df.loc[valid_position_mask].copy()
                            morfeus_row_indices = morfeus_row_indices.loc[valid_position_mask]
                            morfeus_positions = morfeus_positions.loc[valid_position_mask].astype(int)
                            morfeus_df["source_index"] = morfeus_row_indices.values
                            morfeus_df["row_position"] = morfeus_positions.values
                            morfeus_df["_original_index"] = morfeus_positions.values

                            morfeus_df[target_col] = pd.to_numeric(
                                data.iloc[morfeus_positions][target_col].values,
                                errors="coerce"
                            )
                        else:
                            morfeus_df["row_position"] = np.arange(len(morfeus_df), dtype=int)
                            morfeus_df["_original_index"] = morfeus_df["row_position"]
                            morfeus_df[target_col] = pd.to_numeric(
                                data[target_col].values[:len(morfeus_df)],
                                errors="coerce"
                            )

                        st.session_state.morfeus_descriptors_df = morfeus_df

                        with st.expander(t('descriptor_calc.morfeus_table_expander'), expanded=True):
                            st.caption(t('descriptor_calc.morfeus_table_caption'))

                            st.dataframe(
                                morfeus_df,
                                width="stretch",
                                hide_index=True
                            )

                            status_cols = [
                                c for c in [
                                    "morfeus_status",
                                    "morfeus_3d_status",
                                    "morfeus_sasa_status",
                                    "morfeus_dispersion_status",
                                    "morfeus_xtb_status",
                                ]
                                if c in morfeus_df.columns
                            ]

                            if status_cols:
                                st.markdown(t('descriptor_calc.morfeus_status_title'))

                                for status_col in status_cols:
                                    st.write(f"**{status_col}**")
                                    st.dataframe(
                                        morfeus_df[status_col].astype(str).value_counts().reset_index().rename(
                                            columns={
                                                "index": t('descriptor_calc.status_column'),
                                                status_col: t('descriptor_calc.count_column')
                                            }
                                        ),
                                        width="stretch",
                                        hide_index=True
                                    )

                        # Собираем или расширяем общий descriptor bundle.
                        morfeus_coverage_bundle = qspr_make_morfeus_bundle_from_dataframe(
                            morfeus_df=morfeus_df,
                            target_col=target_col
                        )
                        descriptor_source_row_sets["Morfeus"] = set(
                            int(pos) for pos in morfeus_coverage_bundle.get("valid_indices", [])
                        )

                        if bundle is None:
                            bundle = morfeus_coverage_bundle
                            source_label = "morfeus_3d_descriptors"
                        else:
                            bundle = qspr_append_morfeus_to_bundle(
                                base_bundle=bundle,
                                morfeus_df=morfeus_df,
                                target_col=target_col
                            )
                            source_label = bundle["report"]["descriptor_source"]

                        st.download_button(
                            t('descriptor_calc.morfeus_download_button'),
                            morfeus_df.to_csv(index=False).encode("utf-8-sig"),
                            "morfeus_descriptors.csv",
                            "text/csv",
                            key="download_morfeus_descriptors_csv_after_calc"
                        )
                        update_overall_descriptor_progress(t('descriptor_calc.source_morfeus'))

                    if use_dscribe_descriptors_source:
                        if not dscribe_available:
                            st.error(t('descriptor_calc.dscribe_not_available', error=dscribe_import_error))
                            st.stop()

                        dscribe_max_molecules = (
                            None if int(dscribe_limit) <= 0 else int(dscribe_limit)
                        )

                        use_descriptor_bank = bool(st.session_state.get("use_descriptor_bank", True))
                        save_descriptor_bank = bool(st.session_state.get("save_descriptor_bank", True))

                        dscribe_use_bank_default_profile = (
                            use_descriptor_bank
                            and str(dscribe_descriptor_type) == "Coulomb Matrix eigenspectrum"
                            and bool(dscribe_optimize_3d) is True
                            and int(dscribe_max_atoms) == 60
                        )

                        if use_descriptor_bank and not dscribe_use_bank_default_profile:
                            st.warning(t('descriptor_calc.dscribe_bank_profile_warning'))

                        dscribe_progress_bar = None
                        dscribe_progress_text = None

                        if dscribe_use_bank_default_profile:
                            cached_dscribe_df, dscribe_missing_df, bank_report = descriptor_bank_core.descriptor_bank_get_cached_and_missing(
                                df=data,
                                smiles_col=smiles_col_current,
                                descriptor_family="atomistic",
                                descriptor_source="dscribe",
                                descriptor_profile="default",
                                max_molecules=dscribe_max_molecules,
                            )

                            descriptor_bank_core.descriptor_bank_show_report(
                                bank_report,
                                title=t('descriptor_calc.dscribe_bank_title'),
                            )

                            calculated_dscribe_df = pd.DataFrame()

                            if not dscribe_missing_df.empty:
                                progress_bar = st.progress(0)
                                progress_text = st.empty()

                                def dscribe_progress(done, total, message):
                                    if total > 0:
                                        progress_bar.progress(min(done / total, 1.0))
                                    progress_text.caption(message)

                                with st.spinner(t('descriptor_calc.spinner_dscribe_missing')):
                                    calculated_dscribe_df = dscribe_descriptor_core.calculate_dscribe_descriptors_for_dataframe(
                                        df=dscribe_missing_df,
                                        smiles_col=smiles_col_current,
                                        id_col=None,
                                        random_seed=42,
                                        optimize=bool(dscribe_optimize_3d),
                                        max_atoms=int(dscribe_max_atoms),
                                        calc_coulomb=True,
                                        max_molecules=None,
                                        progress_callback=dscribe_progress
                                    )

                                progress_bar.empty()
                                progress_text.empty()

                                if save_descriptor_bank and calculated_dscribe_df is not None and not calculated_dscribe_df.empty:
                                    try:
                                        _dscribe_key_table = descriptor_bank_core.descriptor_bank_make_input_key_table(
                                            df=dscribe_missing_df,
                                            smiles_col=smiles_col_current,
                                            max_molecules=None,
                                        )

                                        calculated_dscribe_df = calculated_dscribe_df.copy()

                                        if "row_index" in calculated_dscribe_df.columns:
                                            calculated_dscribe_df["_original_index"] = pd.to_numeric(
                                                calculated_dscribe_df["row_index"],
                                                errors="coerce",
                                            ).astype("Int64")

                                        calculated_dscribe_df = calculated_dscribe_df.merge(
                                            _dscribe_key_table[
                                                [
                                                    "_original_index",
                                                    "canonical_smiles",
                                                    "inchikey",
                                                    "bank_key",
                                                    "bank_key_status",
                                                ]
                                            ],
                                            on="_original_index",
                                            how="left",
                                        )
                                        calculated_dscribe_df["descriptor_profile"] = "default"
                                        calculated_dscribe_df["dscribe_descriptor_type_setting"] = str(dscribe_descriptor_type)
                                        calculated_dscribe_df["dscribe_optimize_3d_setting"] = bool(dscribe_optimize_3d)
                                        calculated_dscribe_df["dscribe_max_atoms_setting"] = int(dscribe_max_atoms)
                                        calculated_dscribe_df["dscribe_calc_coulomb_setting"] = True
                                        calculated_dscribe_df["dscribe_random_seed_setting"] = 42

                                        descriptor_bank_core.descriptor_bank_append(
                                            desc_df=calculated_dscribe_df,
                                            descriptor_family="atomistic",
                                            descriptor_source="dscribe",
                                            descriptor_profile="default",
                                            target_col=target_col,
                                        )
                                        st.success(t('descriptor_calc.dscribe_bank_success'))
                                    except Exception as e:
                                        st.warning(t('descriptor_calc.dscribe_bank_error', error=e))

                            if cached_dscribe_df is not None and not cached_dscribe_df.empty:
                                cached_dscribe_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=cached_dscribe_df,
                                    source_df=data,
                                    target_col=target_col,
                                )

                            if calculated_dscribe_df is not None and not calculated_dscribe_df.empty:
                                calculated_dscribe_df = descriptor_bank_core.descriptor_bank_attach_target(
                                    df=calculated_dscribe_df,
                                    source_df=data,
                                    target_col=target_col,
                                )

                            dscribe_parts = []

                            if cached_dscribe_df is not None and not cached_dscribe_df.empty:
                                dscribe_parts.append(cached_dscribe_df)

                            if calculated_dscribe_df is not None and not calculated_dscribe_df.empty:
                                dscribe_parts.append(calculated_dscribe_df)

                            if dscribe_parts:
                                dscribe_df = pd.concat(dscribe_parts, ignore_index=True, sort=False)

                                if "_original_index" in dscribe_df.columns:
                                    dscribe_df = dscribe_df.sort_values("_original_index").reset_index(drop=True)
                                elif "row_index" in dscribe_df.columns:
                                    dscribe_df = dscribe_df.sort_values("row_index").reset_index(drop=True)
                            else:
                                dscribe_df = pd.DataFrame()

                        else:
                            dscribe_progress_bar = st.progress(0)
                            dscribe_progress_text = st.empty()

                            def dscribe_progress(done, total, message):
                                if total > 0:
                                    dscribe_progress_bar.progress(min(done / total, 1.0))
                                dscribe_progress_text.caption(message)

                            with st.spinner(t('descriptor_calc.spinner_dscribe_atomistic')):
                                dscribe_df = dscribe_descriptor_core.calculate_dscribe_descriptors_for_dataframe(
                                    df=data,
                                    smiles_col=smiles_col_current,
                                    id_col=None,
                                    random_seed=42,
                                    optimize=bool(dscribe_optimize_3d),
                                    max_atoms=int(dscribe_max_atoms),
                                    calc_coulomb=True,
                                    max_molecules=dscribe_max_molecules,
                                    progress_callback=dscribe_progress
                                )

                        if dscribe_progress_bar is not None:
                            dscribe_progress_bar.empty()
                        if dscribe_progress_text is not None:
                            dscribe_progress_text.empty()

                        if "row_index" in dscribe_df.columns:
                            dscribe_row_indices = pd.to_numeric(
                                dscribe_df["row_index"],
                                errors="coerce"
                            )

                            valid_row_mask = dscribe_row_indices.notna()

                            dscribe_df = dscribe_df.loc[valid_row_mask].copy()
                            dscribe_row_indices = (
                                dscribe_row_indices
                                .loc[valid_row_mask]
                                .astype(int)
                            )
                            source_to_position = {
                                source_index: position
                                for position, source_index in enumerate(data.index.tolist())
                            }
                            dscribe_positions = dscribe_row_indices.map(source_to_position)
                            if dscribe_positions.isna().any():
                                numeric_positions = dscribe_row_indices.where(
                                    dscribe_row_indices.between(0, len(data) - 1)
                                )
                                dscribe_positions = dscribe_positions.fillna(numeric_positions)
                            valid_position_mask = dscribe_positions.notna()
                            dscribe_df = dscribe_df.loc[valid_position_mask].copy()
                            dscribe_row_indices = dscribe_row_indices.loc[valid_position_mask]
                            dscribe_positions = dscribe_positions.loc[valid_position_mask].astype(int)
                            dscribe_df["source_index"] = dscribe_row_indices.values
                            dscribe_df["row_position"] = dscribe_positions.values
                            dscribe_df["_original_index"] = dscribe_positions.values

                            dscribe_df[target_col] = pd.to_numeric(
                                data.iloc[dscribe_positions][target_col].values,
                                errors="coerce"
                            )
                        else:
                            dscribe_df["row_position"] = np.arange(len(dscribe_df), dtype=int)
                            dscribe_df["_original_index"] = dscribe_df["row_position"]
                            dscribe_df[target_col] = pd.to_numeric(
                                data[target_col].values[:len(dscribe_df)],
                                errors="coerce"
                            )

                        st.session_state.dscribe_descriptors_df = dscribe_df

                        with st.expander(t('descriptor_calc.dscribe_table_expander'), expanded=True):
                            st.caption(t('descriptor_calc.dscribe_table_caption'))

                            st.dataframe(
                                dscribe_df,
                                width="stretch",
                                hide_index=True
                            )

                            status_cols = [
                                c for c in [
                                    "dscribe_status",
                                    "dscribe_3d_status",
                                    "dscribe_coulomb_status",
                                ]
                                if c in dscribe_df.columns
                            ]

                            if status_cols:
                                st.markdown(t('descriptor_calc.dscribe_status_title'))

                                for status_col in status_cols:
                                    status_table = (
                                        dscribe_df[status_col]
                                        .astype(str)
                                        .value_counts()
                                        .reset_index()
                                    )

                                    status_table.columns = [
                                        t('descriptor_calc.status_column'),
                                        t('descriptor_calc.count_column')
                                    ]

                                    st.write(f"**{status_col}**")
                                    st.dataframe(
                                        status_table,
                                        width="stretch",
                                        hide_index=True
                                    )

                        dscribe_coverage_bundle = qspr_make_dscribe_bundle_from_dataframe(
                            dscribe_df=dscribe_df,
                            target_col=target_col
                        )
                        descriptor_source_row_sets["DScribe"] = set(
                            int(pos) for pos in dscribe_coverage_bundle.get("valid_indices", [])
                        )

                        if bundle is None:
                            bundle = dscribe_coverage_bundle
                            source_label = "dscribe_atomistic_descriptors"
                        else:
                            bundle = qspr_append_dscribe_to_bundle(
                                base_bundle=bundle,
                                dscribe_df=dscribe_df,
                                target_col=target_col
                            )
                            source_label = bundle["report"]["descriptor_source"]

                        st.download_button(
                            t('descriptor_calc.dscribe_download_button'),
                            dscribe_df.to_csv(index=False).encode("utf-8-sig"),
                            "dscribe_descriptors.csv",
                            "text/csv",
                            key="download_dscribe_descriptors_csv_after_calc"
                        )
                        update_overall_descriptor_progress(t('descriptor_calc.source_dscribe'))

                    # ------------------------------------------------------------------
                    # КЛЮЧЕВОЕ МЕСТО: сборка X/y из выбранных источников
                    spectral_only_source = (
                        use_spectral_descriptors_source
                        and not use_molecular_descriptors_source
                        and not use_xtb_descriptors_source
                        and not use_morfeus_descriptors_source
                        and not use_dscribe_descriptors_source
                    )
                    spectral_source_label = t("descriptor_coverage.source_spectral")
                    spectral_df_for_coverage = st.session_state.get("spectral_descriptors_df")
                    if use_spectral_descriptors_source:
                        st.info("Спектральные дескрипторы выбраны: подключаем готовый банк и досчитываем недостающие спектры.")
                        spectral_auto_progress_bar = st.progress(0.0)
                        spectral_auto_progress_text = st.empty()

                        def update_auto_spectral_progress(current, total, stage, payload):
                            total = max(int(total or 0), 1)
                            current = max(0, min(int(current or 0), total))
                            spectral_auto_progress_bar.progress(current / total)
                            payload = payload or {}
                            spectrum_type_text = str(payload.get("spectrum_type", "spectral")).strip()
                            inchikey_text = str(payload.get("inchikey", "")).strip()
                            spectrum_id_text = str(payload.get("spectrum_id", "")).strip()
                            stage_text = {
                                "searching": "поиск спектра или готового дескриптора",
                                "loading_spectrum": "чтение/загрузка спектра",
                                "done": "готово",
                                "no_spectrum": "спектр не найден",
                                "parse_error": "ошибка разбора спектра",
                                "empty_grid": "пустая сетка спектра",
                            }.get(str(stage), "обработка")
                            details = [x for x in [inchikey_text, spectrum_id_text] if x]
                            suffix = " | " + " | ".join(details) if details else ""
                            spectral_auto_progress_text.caption(
                                f"{spectrum_type_text}: {stage_text} {current}/{total}{suffix}"
                            )

                        with st.spinner("Расчёт спектральных дескрипторов по готовому банку и недостающим спектрам..."):
                            spectral_df_for_coverage, spectral_report_for_coverage = (
                                qspr_auto_calculate_spectral_descriptors_for_dataset(
                                    current_df=current_df,
                                    smiles_col_current=smiles_col_current,
                                    progress_callback=update_auto_spectral_progress,
                                )
                            )

                        spectral_auto_progress_bar.progress(1.0)
                        if (
                            isinstance(spectral_df_for_coverage, pd.DataFrame)
                            and not spectral_df_for_coverage.empty
                        ):
                            spectral_auto_progress_text.success(
                                f"Спектральные дескрипторы готовы: {len(spectral_df_for_coverage)} строк."
                            )
                        else:
                            spectral_auto_progress_text.warning(
                                "Спектральные дескрипторы не удалось собрать для текущего датасета."
                            )

                    if (
                        use_spectral_descriptors_source
                        and isinstance(spectral_df_for_coverage, pd.DataFrame)
                        and not spectral_df_for_coverage.empty
                    ):
                        spectral_positions = (spectral_df_for_coverage["row_position"]
                                              if "row_position" in spectral_df_for_coverage
                                              else _qspr_descriptor_table_row_positions(spectral_df_for_coverage, spectral_source_label))
                        descriptor_source_row_sets[spectral_source_label] = descriptor_coverage_options.spectral_available_positions(
                            spectral_df_for_coverage, spectral_positions
                        )

                    # Keep each calculated source separately, including before an empty intersection fails.
                    comparison_sets = {}
                    molecular_name = t("descriptor_coverage.source_molecular")
                    if descriptor_source_selection.get(molecular_name):
                        comparison_sets["molecular"] = set(descriptor_source_row_sets.get(molecular_name, set()))
                    for source in ("xTB", "Morfeus", "DScribe"):
                        if descriptor_source_selection.get(source):
                            comparison_sets[source] = set(descriptor_source_row_sets.get(source, set()))
                    if use_spectral_descriptors_source:
                        for source, positions in st.session_state.get("descriptor_comparison_spectral_parts", {}).items():
                            if source in ("IR", "Mass") and positions is not None:
                                comparison_sets[source] = set(positions)
                    if comparison_sets:
                        st.session_state.descriptor_comparison = {
                            "data": current_df.copy(), "target": target_col, "smiles": smiles_col_current,
                            "sources": comparison_sets, "signature": st.session_state.get("dataset_signature"),
                            "molecular_mode": mode if use_molecular_descriptors_source else None,
                        }
                        comparison_created = True

                    if use_spectral_descriptors_source and isinstance(spectral_df_for_coverage, pd.DataFrame):
                        exploratory_only = descriptor_coverage_options.exploratory_only_spectral_sources(
                            spectral_df_for_coverage
                        )
                        if exploratory_only:
                            raise ValueError(t("descriptor_coverage.exploratory_svd_only",
                                               sources=", ".join(exploratory_only)))

                    if bundle is None and spectral_only_source:
                        spectral_df_for_bundle = st.session_state.get("spectral_descriptors_df")

                        if (
                            spectral_df_for_bundle is None
                            or not isinstance(spectral_df_for_bundle, pd.DataFrame)
                            or spectral_df_for_bundle.empty
                        ):
                            st.session_state.descriptor_comparison_build_error = t('descriptor_calc.spectral_not_found_warning')
                            if comparison_sets:
                                st.rerun()
                            st.warning(t('descriptor_calc.spectral_not_found_warning'))
                            st.stop()

                        bundle = qspr_core.qspr_build_descriptor_matrix_from_sources(
                            current_df=current_df,
                            target_col=target_col,
                            use_molecular=False,
                            molecular_desc_df=None,
                            molecular_valid_indices=None,
                            use_spectral=True,
                            spectral_desc_df=spectral_df_for_bundle,
                            smiles_col=smiles_col_current,
                            restrict_to_spectral_subset=True,
                        )
                        bundle["report"]["descriptor_source"] = "spectral_descriptors"
                        source_label = "spectral_descriptors"
                        update_overall_descriptor_progress("Спектральные дескрипторы")

                    if bundle is None:
                        st.warning(t('descriptor_calc.no_descriptor_sources'))
                        st.stop()

                    if use_spectral_descriptors_source and not spectral_only_source:
                        # --- Ветка со спектральными дескрипторами ---
                        spectral_df_for_bundle = st.session_state.get("spectral_descriptors_df")

                        if (
                            spectral_df_for_bundle is None
                            or not isinstance(spectral_df_for_bundle, pd.DataFrame)
                            or spectral_df_for_bundle.empty
                        ):
                            st.session_state.descriptor_comparison_build_error = t('descriptor_calc.spectral_not_found_warning')
                            if comparison_sets:
                                st.rerun()
                            st.warning(t('descriptor_calc.spectral_not_found_warning'))
                            st.stop()
                        else:
                            bundle = qspr_core.qspr_build_descriptor_matrix_from_sources(
                                current_df=current_df,
                                target_col=target_col,
                                use_molecular=True,
                                molecular_desc_df=bundle["df_desc"],
                                molecular_valid_indices=bundle["valid_indices"],
                                use_spectral=True,
                                spectral_desc_df=spectral_df_for_bundle,
                                smiles_col=smiles_col_current,
                                restrict_to_spectral_subset=True,
                            )

                            if source_label == "molecular_plus_xtb":
                                bundle["report"]["descriptor_source"] = "molecular_xtb_plus_spectral"
                            elif source_label == "xtb_quantum_descriptors":
                                bundle["report"]["descriptor_source"] = "xtb_plus_spectral"
                            elif source_label == "morfeus_3d_descriptors":
                                bundle["report"]["descriptor_source"] = "morfeus_plus_spectral"
                            elif "morfeus" in str(source_label):
                                bundle["report"]["descriptor_source"] = f"{source_label}_plus_spectral"

                            source_label = bundle["report"]["descriptor_source"]
                            bundle = qspr_filter_bundle_to_required_descriptor_rows(
                                bundle,
                                descriptor_source_selection,
                                descriptor_source_row_sets,
                            )
                            store_descriptor_bundle(bundle, source_label)
                            qspr_store_descriptor_coverage(
                                current_df=current_df,
                                target_col=target_col,
                                smiles_col=smiles_col_current,
                                selected_sources=descriptor_source_selection,
                                source_row_sets=descriptor_source_row_sets,
                                bundle=bundle,
                            )

                            st.session_state.descriptor_calculation_mode = "spectral_or_combined"
                            source_code = descriptor_source_code(source_label)
                            st.session_state.custom_descriptor_source = source_code
                            st.session_state.descriptor_source_code = source_code
                            st.session_state.descriptor_source_label = str(
                                bundle.get("report", {}).get("descriptor_source_label", source_code)
                            )
                            st.session_state.descriptor_source_type = descriptor_source_type(source_code)
                            st.session_state.custom_descriptors_used = (
                                st.session_state.descriptor_source_type
                                != DESCRIPTOR_SOURCE_CALCULATED_MOLECULAR
                            )
                        pass
                    else:
                        # --- ОСНОВНОЙ ПУТЬ (без спектральных дескрипторов) ---
                        if bundle is None:
                            st.error(t("descriptor_calc.bundle_none_error"))
                            st.stop()

                        bundle = qspr_filter_bundle_to_required_descriptor_rows(
                            bundle,
                            descriptor_source_selection,
                            descriptor_source_row_sets,
                        )
                        store_descriptor_bundle(bundle, source_label)
                        qspr_store_descriptor_coverage(
                            current_df=current_df,
                            target_col=target_col,
                            smiles_col=smiles_col_current,
                            selected_sources=descriptor_source_selection,
                            source_row_sets=descriptor_source_row_sets,
                            bundle=bundle,
                        )
                        st.session_state.update({
                            "molecular_descriptors_ready": True,
                            "molecular_df_desc": st.session_state.df_desc,
                            "molecular_valid_indices": list(bundle["valid_indices"]),
                            "molecular_desc_names": list(bundle["desc_names"]),
                            "molecular_X_all": st.session_state.X_all,
                            "molecular_y_all": st.session_state.y_all,
                            "molecular_descriptor_source": source_label,
                        })

                        st.session_state.descriptor_calculation_mode = source_label
                        st.session_state.molecular_descriptor_calculation_mode = (
                            mode if mode is not None else source_label
                        )

                        # Проверка, что флаг установлен (дополнительная защита)
                        if not st.session_state.desc_calculated:
                            st.error(t("descriptor_calc.desc_calculated_flag_error"))
                            st.stop()

                    # ---- ОБЩИЙ КОД (выполняется в обеих ветках) ----
                    descriptors_df = bundle["df_desc"].copy()
                    descriptors_df["SMILES"] = data[smiles_col_current].iloc[
                        bundle["valid_indices"]
                    ].values
                    descriptors_df[target_col] = bundle["y_all"]

                    cols = ["SMILES", target_col] + [
                        c for c in descriptors_df.columns
                        if c not in ["SMILES", target_col]
                    ]

                    descriptors_df = descriptors_df[cols]

                    qspr_core.qspr_save_results_auto(
                        descriptors_df,
                        "descriptors",
                        target_col,
                        len(bundle["y_all"])
                    )
                    del descriptors_df
                    overall_progress_bar.progress(1.0)
                    overall_progress_text.caption(t('descriptor_calc.progress_all_done'))

                    st.success(t('descriptor_calc.success_collected',
                        n_desc=len(bundle['desc_names']),
                        n_compounds=len(bundle['y_all']),
                        source=source_label
                    ))

                    structural_filter_core.qspr_show_descriptor_meaning_table(
                        desc_names=bundle["desc_names"],
                        title=t('descriptor_calc.meaning_table_title'),
                        status_label=t('descriptor_calc.meaning_table_status'),
                        expanded=False,
                        key_prefix="calculated_descriptor_meanings"
                    )

                    add_log(t('descriptor_calc.log_collected',
                        source=source_label,
                        n_desc=len(bundle['desc_names'])
                    ))
                    if comparison_sets:
                        st.rerun()

                except Exception as e:
                    if comparison_created:
                        st.session_state.descriptor_comparison_build_error = t('descriptor_calc.error_calculation', error=e)
                        st.rerun()
                    st.error(t('descriptor_calc.error_calculation', error=e))


# ------------------------------------------------------------------
# Пользовательские дескрипторы / МНК

render_tool_badge()
with st.container():
    st.subheader(t('incremental.expander_title'))
    st.markdown(t('incremental.description'))

    if data is None or data.empty:
        st.info(t('incremental.no_data'))

    else:
        # ------------------------------------------------------------
        # 1. Поиск числовых колонок-кандидатов

        numeric_candidate_cols = []

        for col in data.columns:
            if col == target_col:
                continue

            if col == smiles_col_current:
                continue

            try:
                test_series = incremental_to_numeric(data[col])

                if test_series.notna().sum() > 0:
                    numeric_candidate_cols.append(col)

            except Exception:
                pass

        if not numeric_candidate_cols:
            st.warning(t('incremental.no_candidates'))

        else:
            st.caption(t('incremental.found_candidates_caption'))

            # ------------------------------------------------------------
            # 2. Автоматическое предложение исключить служебные колонки

            auto_exclude_cols = []

            for col in numeric_candidate_cols:
                col_lower = str(col).lower()

                if col == target_col:
                    auto_exclude_cols.append(col)

                elif col_lower in [
                    "№",
                    "index",
                    "id",
                    "compound_id",
                    "source_line_number",
                    "pubchem_cid",
                    "cas"
                ]:
                    auto_exclude_cols.append(col)

                elif "id" in col_lower:
                    auto_exclude_cols.append(col)

                elif "index" in col_lower:
                    auto_exclude_cols.append(col)

                elif "number" in col_lower and "carbon" not in col_lower:
                    auto_exclude_cols.append(col)

                elif col_lower in [
                    "mw",
                    "molecular_weight",
                    "molecular_weight_g_mol"
                ]:
                    auto_exclude_cols.append(col)

            exclude_table = pd.DataFrame({
                t('incremental.column'): numeric_candidate_cols,
                t('incremental.exclude'): [
                    c in auto_exclude_cols
                    for c in numeric_candidate_cols
                ]
            })

            edited_exclude_table = st.data_editor(
                exclude_table,
                column_config={
                    t('incremental.column'): st.column_config.TextColumn(
                        t('incremental.column'),
                        disabled=True
                    ),
                    t('incremental.exclude'): st.column_config.CheckboxColumn(
                        t('incremental.exclude_from_calculation'),
                        default=False
                    ),
                },
                disabled=[t('incremental.column')],
                hide_index=True,
                width="stretch",
                height=420,
                key="incremental_exclude_table_editor"
            )

            exclude_increment_cols = (
                edited_exclude_table
                .loc[edited_exclude_table[t('incremental.exclude')] == True, t('incremental.column')]
                .tolist()
            )

            increment_cols = [
                c for c in numeric_candidate_cols
                if c not in exclude_increment_cols
            ]

            st.session_state.incremental_cols = increment_cols

            st.info(t('incremental.used_features_info',
                count=len(increment_cols),
                total=len(numeric_candidate_cols)
            ))

            with st.expander(t('incremental.show_features_expander'), expanded=False):
                st.dataframe(
                    pd.DataFrame({t('incremental.feature_label'): increment_cols}),
                    width="stretch",
                    hide_index=True
                )

            # ------------------------------------------------------------
            # 3. Выбор режима работы

            transfer_custom_desc_action = st.button(
                t('incremental.transfer_button'),
                type="primary",
                key="send_custom_descriptors_to_qspr_direct"
            )

            use_mnk_here = st.checkbox(
                t('incremental.calc_mnk_checkbox'),
                value=False,
                key="custom_desc_use_mnk",
                help=t('incremental.calc_mnk_help')
            )

            if use_mnk_here:
                use_intercept = st.checkbox(
                    t('incremental.use_intercept_checkbox'),
                    value=bool(st.session_state.get("incremental_use_intercept", True)),
                    key="incremental_use_intercept_checkbox"
                )

                st.session_state.incremental_use_intercept = use_intercept

                with st.expander(t('incremental.intercept_help_expander'), expanded=False):
                    st.markdown(t('incremental.intercept_help_text'))

            else:
                use_intercept = True

                st.info(t('incremental.mnk_disabled_info'))

            # ------------------------------------------------------------
            # 4. Кнопка запуска в зависимости от режима

            if use_mnk_here:
                run_mnk_action = st.button(
                    t('incremental.calc_mnk_button'),
                    key="run_incremental_model"
                )
            else:
                run_mnk_action = False

            run_custom_desc_action = transfer_custom_desc_action

            # ------------------------------------------------------------
            # 5. Выполнение действия

            if run_custom_desc_action:
                if not increment_cols:
                    st.error(t('incremental.error_no_columns'))
                    st.stop()

                try:
                    leakage_df = qspr_detect_data_leakage_columns(
                        descriptor_cols=increment_cols,
                        target_col=target_col,
                        data=data,
                        y=pd.to_numeric(
                            data[target_col].astype(str).str.replace(",", ".", regex=False),
                            errors="coerce"
                        ),
                        language_cache_key=st.session_state.get("lang", "ru"),
                    )

                    if qspr_leakage_has_blockers(leakage_df):
                        qspr_show_data_leakage_warning(
                            leakage_df,
                            title=t('incremental.leakage_stopped_title')
                        )
                        st.error(t('incremental.leakage_stopped_error'))
                        st.stop()
                    prepared = qspr_core.qspr_prepare_custom_descriptors_from_file(
                        data=data,
                        target_col=target_col,
                        descriptor_cols=increment_cols,
                        smiles_col=smiles_col_current
                    )

                    store_descriptor_bundle(
                        prepared,
                        "custom_descriptors"
                    )
                    st.session_state.descriptor_calculation_mode = "custom_descriptors"

                    add_log(t('incremental.log_transferred', n=len(increment_cols)))

                    st.success(t('incremental.success_transferred',
                        n_desc=len(prepared['desc_names']),
                        n_compounds=len(prepared['y_all'])
                    ))

                    st.rerun()

                except Exception as e:
                    st.error(t('incremental.error_transfer', error=e))

            if run_mnk_action:
                if not increment_cols:
                    st.error(t('incremental.error_no_columns'))
                    st.stop()

                try:
                    inc_result = fit_incremental_contributions(
                        data=data,
                        target_col=target_col,
                        increment_cols=increment_cols,
                        use_intercept=use_intercept
                    )

                    st.session_state.incremental_result = inc_result

                    add_log(t('incremental.log_mnk_calculated', n=len(increment_cols)))

                    st.success(t('incremental.success_mnk_calculated'))

                except Exception as e:
                    st.error(t('incremental.error_mnk_calculation', error=e))

            # ------------------------------------------------------------
            # 6. Показ результатов МНК

            inc_result = st.session_state.get("incremental_result")

            if use_mnk_here and inc_result is not None:
                st.subheader(t('incremental.equation_subheader'))
                st.code(inc_result["equation"])

                st.subheader(t('incremental.coef_table_subheader'))

                st.dataframe(
                    inc_result["coef_table"],
                    width="stretch",
                    hide_index=True
                )

                col_inc_1, col_inc_2, col_inc_3, col_inc_4 = st.columns(4)

                with col_inc_1:
                    st.metric(t('incremental.metric_r2'), f"{inc_result['metrics']['R2']:.3f}")

                with col_inc_2:
                    st.metric(t('incremental.metric_rmse'), f"{inc_result['metrics']['RMSE']:.3f}")

                with col_inc_3:
                    st.metric(t('incremental.metric_mae'), f"{inc_result['metrics']['MAE']:.3f}")

                with col_inc_4:
                    st.metric(t('incremental.metric_mape'), f"{inc_result['metrics']['MAPE_percent']:.2f}")

                st.subheader(t('incremental.plots_subheader'))

                col_inc_plot_1, col_inc_plot_2 = st.columns(2)

                with col_inc_plot_1:
                    fig_inc, ax_inc = plt.subplots(figsize=(4, 4))

                    y = inc_result["y"]
                    y_pred = inc_result["y_pred"]

                    min_y = min(np.nanmin(y), np.nanmin(y_pred))
                    max_y = max(np.nanmax(y), np.nanmax(y_pred))
                    pad_y = (max_y - min_y) * 0.05 if max_y > min_y else 1.0

                    ax_inc.scatter(
                        y,
                        y_pred,
                        alpha=0.7,
                        s=35
                    )

                    ax_inc.plot(
                        [min_y - pad_y, max_y + pad_y],
                        [min_y - pad_y, max_y + pad_y],
                        "r--",
                        lw=1.5
                    )

                    ax_inc.set_xlabel(t('incremental.plot_exp_label'))
                    ax_inc.set_ylabel(t('incremental.plot_pred_label'))
                    ax_inc.set_title(t('incremental.plot_title'))
                    ax_inc.grid(True, alpha=0.3)

                    fig_inc.tight_layout()
                    st.pyplot(fig_inc)

                with col_inc_plot_2:
                    fig_inc_err, ax_inc_err = plt.subplots(figsize=(4, 3))

                    errors = inc_result["errors"]

                    safe_histplot(ax_inc_err, errors, bins=30, kde=True, color='steelblue', edgecolor='black', alpha=0.7)

                    ax_inc_err.set_xlabel(t('incremental.plot_error_label'))
                    ax_inc_err.set_ylabel(t('incremental.plot_count_label'))
                    ax_inc_err.set_title(t('incremental.plot_error_title'))
                    ax_inc_err.grid(True, alpha=0.3)

                    fig_inc_err.tight_layout()
                    st.pyplot(fig_inc_err)

                st.subheader(t('incremental.result_table_subheader'))

                st.dataframe(
                    inc_result["result_table"],
                    width="stretch",
                    hide_index=True
                )

                coef_csv = qspr_core.qspr_csv_download_bytes(inc_result["coef_table"])
                result_csv = qspr_core.qspr_csv_download_bytes(inc_result["result_table"])

                col_inc_download_1, col_inc_download_2 = st.columns(2)

                with col_inc_download_1:
                    st.download_button(
                        t('incremental.download_coef_button'),
                        coef_csv,
                        "mnk_coefficients.csv",
                        "text/csv"
                    )

                with col_inc_download_2:
                    st.download_button(
                        t('incremental.download_result_button'),
                        result_csv,
                        "mnk_predictions.csv",
                        "text/csv"
                    )

                # ------------------------------------------------------------
                # 7. Передача этих же признаков в основной QSPR

                if st.button(
                    t('incremental.transfer_these_descriptors_button'),
                    key="use_incremental_as_descriptors"
                ):
                    try:
                        prepared = qspr_core.qspr_prepare_custom_descriptors_from_file(
                            data=data,
                            target_col=target_col,
                            descriptor_cols=inc_result["increment_cols"],
                            smiles_col=smiles_col_current
                        )

                        store_descriptor_bundle(
                            prepared,
                            "custom_descriptors"
                        )
                        st.session_state.descriptor_calculation_mode = "custom_descriptors"

                        add_log(t('incremental.log_transferred_from_mnk', n=len(inc_result['increment_cols'])))

                        st.success(t('incremental.success_transferred_from_mnk'))

                        st.rerun()

                    except Exception as e:
                        st.error(t('incremental.error_transfer_from_mnk', error=e))

# ------------------------------------------------------------------
# QSPR modelling

if not st.session_state.desc_calculated:
    if st.session_state.get("pending_qspr_descriptor_bundle_ready", False):
        st.info(t('desc_calc.pending_bundle_info'))
    elif isinstance(st.session_state.get("spectral_descriptors_df"), pd.DataFrame):
        st.info(t('desc_calc.spectral_ready_info'))
    else:
        st.info(t('desc_calc.calc_or_connect_info'))
    st.stop()

X_all = st.session_state.X_all
y_all = st.session_state.y_all
valid_indices = st.session_state.valid_indices
desc_names = st.session_state.desc_names
df_desc = st.session_state.df_desc
desc_names_current = st.session_state.desc_names

descriptor_source_message()

descriptor_quality_view = st.session_state.get("descriptor_quality_df")
if isinstance(descriptor_quality_view, pd.DataFrame) and not descriptor_quality_view.empty:
    descriptor_rows_included = descriptor_quality_view.get(
        "descriptor_row_included",
        pd.Series(False, index=descriptor_quality_view.index),
    ).map(_qspr_bool_setting)
    excluded_descriptor_rows = int(
        (~descriptor_rows_included).sum()
    )
    with st.expander(t("descriptor_settings.row_quality_title"), expanded=excluded_descriptor_rows > 0):
        if excluded_descriptor_rows:
            st.warning(
                t("descriptor_settings.row_quality_excluded", rows=excluded_descriptor_rows)
            )
        show_descriptor_quality_details = st.checkbox(
            t("descriptor_settings.row_quality_show_details"),
            value=False,
            key="show_descriptor_quality_details",
        )
        if show_descriptor_quality_details:
            st.dataframe(
                _streamlit_safe_table_data(descriptor_quality_view),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption(t("descriptor_settings.row_quality_details_deferred"))
        st.download_button(
            t("descriptor_settings.row_quality_download"),
            qspr_core.qspr_csv_download_bytes(descriptor_quality_view),
            "descriptor_quality.csv",
            "text/csv",
            key="download_descriptor_quality_csv",
        )

# ------------------------------------------------------------------
# Data leakage control

st.subheader(t('leakage_control.title'))

try:
    leakage_df = qspr_detect_data_leakage_columns(
        descriptor_cols=desc_names_current,
        target_col=target_col,
        data=df_desc if isinstance(df_desc, pd.DataFrame) else None,
        y=y_all,
        language_cache_key=st.session_state.get("lang", "ru"),
    )

    has_leakage_blockers = qspr_leakage_has_blockers(leakage_df)
    if leakage_df.empty:
        st.success(t('leakage_control.success'))
    else:
        qspr_show_data_leakage_warning(
            leakage_df,
            title=t('leakage_control.warning_title')
        )
        if has_leakage_blockers:
            st.error(t('leakage_control.error_text'))
        else:
            st.info(t("leakage_control.strong_predictors_only"))

        if has_leakage_blockers:
            allow_leakage_training = st.checkbox(
                t('leakage_control.checkbox_label'),
                value=False,
                key="allow_training_with_possible_leakage"
            )

            if not allow_leakage_training:
                st.stop()

except Exception as e:
    st.warning(t('leakage_control.failed', error=e))

# ------------------------------------------------------------------
# Auto descriptor selection and tuning settings

render_auto_selection_settings({**globals(), **locals()})

# ------------------------------------------------------------------
# Descriptor diagnostics

st.subheader(t('descriptor_diagnostics.title'))

show_markdown_help(
    t('descriptor_diagnostics.comparison_help_title'),
    os.path.join(HELP_DIR, "descriptor_diagnostics_comparison_help.md"),
    expanded=False,
)

fig_mahal = None
fig_corr_heat = None
mahal_table_for_view = None
corr_table = pd.DataFrame()

mahal_message = None
mahal_message_type = "info"
descriptor_diagnostics_rows = int(getattr(X_all, "shape", [0, 0])[0] or 0)
descriptor_diagnostics_features = int(getattr(X_all, "shape", [0, 0])[1] or 0)
run_descriptor_diagnostics = True
st.caption(
    t(
        "descriptor_diagnostics.auto_caption",
        rows=descriptor_diagnostics_rows,
        descriptors=descriptor_diagnostics_features,
    )
)

descriptor_selection_preview = st.session_state.get("descriptor_selection_preview")
selected_preview_names = (
    list(descriptor_selection_preview.get("selected_desc_names", []) or [])
    if isinstance(descriptor_selection_preview, dict)
    else []
)
descriptor_name_to_index = {
    str(name): index
    for index, name in enumerate(desc_names_current)
}
selected_preview_names = [
    name for name in selected_preview_names
    if str(name) in descriptor_name_to_index
]


def _descriptor_diagnostic_snapshot(matrix, names, target):
    frame = pd.DataFrame(np.asarray(matrix, dtype=float), columns=list(names))
    frame = frame.replace([np.inf, -np.inf], np.nan)
    missing_mask = frame.isna()
    unique_counts = frame.nunique(dropna=True)
    target_series = pd.Series(np.asarray(target, dtype=float), index=frame.index)
    correlations = frame.corrwith(target_series, method="pearson")
    correlations = correlations.replace([np.inf, -np.inf], np.nan).dropna().abs()
    return {
        "rows": int(frame.shape[0]),
        "descriptors": int(frame.shape[1]),
        "constant": int((unique_counts <= 1).sum()),
        "with_missing": int(missing_mask.any(axis=0).sum()),
        "missing_percent": float(missing_mask.to_numpy().mean() * 100.0) if frame.size else 0.0,
        "median_abs_target_corr": float(correlations.median()) if not correlations.empty else np.nan,
        "max_abs_target_corr": float(correlations.max()) if not correlations.empty else np.nan,
        "correlations": correlations.sort_values(ascending=False),
    }


if selected_preview_names:
    selected_preview_indices = [
        descriptor_name_to_index[str(name)]
        for name in selected_preview_names
    ]
    X_after_preview = np.asarray(X_all, dtype=float)[:, selected_preview_indices]
    diagnostics_before = _descriptor_diagnostic_snapshot(
        X_all,
        desc_names_current,
        y_all,
    )
    diagnostics_after = _descriptor_diagnostic_snapshot(
        X_after_preview,
        selected_preview_names,
        y_all,
    )

    st.markdown(t('descriptor_diagnostics.comparison_title'))
    st.success(t(
        'descriptor_diagnostics.comparison_ready',
        before=diagnostics_before["descriptors"],
        after=diagnostics_after["descriptors"],
    ))

    diagnostic_metrics = [
        ("rows", t('descriptor_diagnostics.metric_rows'), 0),
        ("descriptors", t('descriptor_diagnostics.metric_descriptors'), 0),
        ("constant", t('descriptor_diagnostics.metric_constant'), 0),
        ("with_missing", t('descriptor_diagnostics.metric_with_missing'), 0),
        ("missing_percent", t('descriptor_diagnostics.metric_missing_percent'), 3),
        ("median_abs_target_corr", t('descriptor_diagnostics.metric_median_corr'), 3),
        ("max_abs_target_corr", t('descriptor_diagnostics.metric_max_corr'), 3),
    ]
    diagnostic_comparison_rows = []
    for metric_key, metric_label, digits in diagnostic_metrics:
        before_value = diagnostics_before[metric_key]
        after_value = diagnostics_after[metric_key]
        if isinstance(before_value, (float, np.floating)):
            before_display = round(float(before_value), digits) if np.isfinite(before_value) else None
            after_display = round(float(after_value), digits) if np.isfinite(after_value) else None
        else:
            before_display = int(before_value)
            after_display = int(after_value)
        diagnostic_comparison_rows.append({
            t('descriptor_diagnostics.col_indicator'): metric_label,
            t('descriptor_diagnostics.col_before'): before_display,
            t('descriptor_diagnostics.col_after'): after_display,
        })
    st.dataframe(
        pd.DataFrame(diagnostic_comparison_rows),
        width="stretch",
        hide_index=True,
    )

    selection_summary_preview = descriptor_selection_preview.get("selection_summary", {}) or {}
    selection_stages = [
        (t('descriptor_diagnostics.stage_initial'), diagnostics_before["descriptors"]),
        (
            t('descriptor_diagnostics.stage_after_constant'),
            int(selection_summary_preview.get(
                "n_after_constant_filter",
                diagnostics_before["descriptors"] - diagnostics_before["constant"],
            )),
        ),
        (
            t('descriptor_diagnostics.stage_after_correlation'),
            int(selection_summary_preview.get(
                "n_after_correlation_filter",
                diagnostics_after["descriptors"],
            )),
        ),
        (t('descriptor_diagnostics.stage_final'), diagnostics_after["descriptors"]),
    ]
    selection_stages_df = pd.DataFrame(
        selection_stages,
        columns=[
            t('descriptor_diagnostics.col_stage'),
            t('descriptor_diagnostics.col_descriptor_count'),
        ],
    )

    comparison_plot_col_1, comparison_plot_col_2 = st.columns(2)
    with comparison_plot_col_1:
        fig_selection_stages, ax_selection_stages = plt.subplots(figsize=(7, 4))
        stage_colors = ["#4C78A8", "#72B7B2", "#F2CF5B", "#54A24B"]
        ax_selection_stages.bar(
            selection_stages_df[t('descriptor_diagnostics.col_stage')],
            selection_stages_df[t('descriptor_diagnostics.col_descriptor_count')],
            color=stage_colors,
        )
        ax_selection_stages.set_ylabel(t('descriptor_diagnostics.col_descriptor_count'))
        ax_selection_stages.set_title(t('descriptor_diagnostics.stages_chart_title'))
        ax_selection_stages.tick_params(axis="x", labelrotation=20)
        ax_selection_stages.grid(axis="y", alpha=0.25)
        fig_selection_stages.tight_layout()
        st.pyplot(fig_selection_stages)
        plt.close(fig_selection_stages)
        st.dataframe(selection_stages_df, width="stretch", hide_index=True)

    with comparison_plot_col_2:
        before_corr_values = diagnostics_before["correlations"].to_numpy(dtype=float)
        after_corr_values = diagnostics_after["correlations"].to_numpy(dtype=float)
        if len(before_corr_values) and len(after_corr_values):
            fig_corr_comparison, ax_corr_comparison = plt.subplots(figsize=(7, 4))
            ax_corr_comparison.boxplot(
                [before_corr_values, after_corr_values],
                labels=[
                    t('descriptor_diagnostics.col_before'),
                    t('descriptor_diagnostics.col_after'),
                ],
                patch_artist=True,
                boxprops={"facecolor": "#72B7B2"},
                medianprops={"color": "#C44E52", "linewidth": 2},
            )
            ax_corr_comparison.set_ylabel(t('descriptor_diagnostics.metric_abs_target_corr'))
            ax_corr_comparison.set_title(t('descriptor_diagnostics.correlation_chart_title'))
            ax_corr_comparison.grid(axis="y", alpha=0.25)
            fig_corr_comparison.tight_layout()
            st.pyplot(fig_corr_comparison)
            plt.close(fig_corr_comparison)

        top_before_corr = diagnostics_before["correlations"].head(10)
        top_after_corr = diagnostics_after["correlations"].head(10)
        max_top_corr_rows = max(len(top_before_corr), len(top_after_corr))
        top_corr_comparison = pd.DataFrame({
            t('descriptor_diagnostics.col_rank'): range(1, max_top_corr_rows + 1),
            t('descriptor_diagnostics.col_descriptor_before'): list(top_before_corr.index)
            + [""] * (max_top_corr_rows - len(top_before_corr)),
            t('descriptor_diagnostics.col_corr_before'): [round(float(value), 3) for value in top_before_corr.values]
            + [None] * (max_top_corr_rows - len(top_before_corr)),
            t('descriptor_diagnostics.col_descriptor_after'): list(top_after_corr.index)
            + [""] * (max_top_corr_rows - len(top_after_corr)),
            t('descriptor_diagnostics.col_corr_after'): [round(float(value), 3) for value in top_after_corr.values]
            + [None] * (max_top_corr_rows - len(top_after_corr)),
        })
        st.dataframe(top_corr_comparison, width="stretch", hide_index=True)
else:
    st.info(t('descriptor_diagnostics.comparison_pending'))

st.markdown(t('descriptor_diagnostics.full_matrix_details_title'))

show_markdown_help(
    t('mahalanobis.help_title'),
    os.path.join(HELP_DIR, "mahalanobis_help.md"),
    expanded=False,
)

# ------------------------------------------------------------
# 1. Расчёт Махаланобиса

if run_descriptor_diagnostics and len(y_all) > X_all.shape[1] + 10:
    try:
        scaler_maha = StandardScaler()
        X_scaled_maha = scaler_maha.fit_transform(X_all)

        cov = np.cov(X_scaled_maha.T)
        cov_inv = np.linalg.pinv(cov)
        mean_vec = np.mean(X_scaled_maha, axis=0)

        mahal_dist = np.array([
            mahalanobis(x, mean_vec, cov_inv)
            for x in X_scaled_maha
        ])

        dof = X_all.shape[1]
        thresh = np.sqrt(chi2.ppf(0.95, dof))
        outliers_mahal = np.where(mahal_dist > thresh)[0]

        fig_mahal, ax_mahal = plt.subplots(figsize=(6, 4))

        ax_mahal.scatter(
            range(len(mahal_dist)),
            mahal_dist,
            alpha=0.65,
            s=22
        )

        ax_mahal.axhline(
            y=thresh,
            color="r",
            linestyle="--",
            label=t('mahalanobis.threshold_label')
        )

        ax_mahal.set_xlabel(t('mahalanobis.xlabel'))
        ax_mahal.set_ylabel(t('mahalanobis.ylabel'))
        ax_mahal.set_title(t('mahalanobis.title'))
        ax_mahal.legend(fontsize=8)
        ax_mahal.grid(True, alpha=0.25)
        fig_mahal.tight_layout()

        if len(outliers_mahal) > 0:
            outlier_rows = []

            possible_name_cols = [
                "Name",
                "name",
                "Название",
                "Compound",
                "compound",
                "Molecule",
                "molecule"
            ]

            name_col_for_outliers = None

            for name_candidate in possible_name_cols:
                if name_candidate in data.columns:
                    name_col_for_outliers = name_candidate
                    break

            for local_pos in outliers_mahal:
                original_index = valid_indices[local_pos]
                smiles_value = str(data[smiles_col_current].iloc[original_index])

                if name_col_for_outliers is not None:
                    compound_name = data[name_col_for_outliers].iloc[original_index]
                else:
                    compound_name = ""

                try:
                    mol_for_inchi = Chem.MolFromSmiles(smiles_value)

                    if mol_for_inchi is not None:
                        inchikey_value = Chem.MolToInchiKey(mol_for_inchi)
                    else:
                        inchikey_value = ""

                except Exception:
                    inchikey_value = ""

                mahal_value = float(mahal_dist[local_pos])

                reason_text = t('mahalanobis.reason_text', mahal=mahal_value, thresh=thresh)

                outlier_rows.append({
                    t('mahalanobis.col_num'): len(outlier_rows) + 1,
                    t('mahalanobis.col_original_row'): int(original_index) + 1,
                    t('mahalanobis.col_smiles'): smiles_value,
                    t('mahalanobis.col_name'): compound_name,
                    t('mahalanobis.col_inchikey'): inchikey_value,
                    t('mahalanobis.col_property', col=target_col): y_all[local_pos],
                    t('mahalanobis.col_distance'): mahal_value,
                    t('mahalanobis.col_threshold'): float(thresh),
                    t('mahalanobis.col_reason'): reason_text
                })

            mahal_table_for_view = pd.DataFrame(outlier_rows)

            mahal_message = t('mahalanobis.outliers_found', count=len(outliers_mahal))
            mahal_message_type = "warning"

        else:
            mahal_message = t('mahalanobis.no_outliers')
            mahal_message_type = "success"

    except Exception as e:
        mahal_message = t('mahalanobis.error', error=e)
        mahal_message_type = "warning"
elif run_descriptor_diagnostics:
    mahal_message = t('mahalanobis.insufficient_data')
    mahal_message_type = "info"

# ------------------------------------------------------------
# 2. Расчёт корреляций

corr_values = []

y_series_for_corr = pd.Series(y_all).reset_index(drop=True)

df_desc_corr = None

if run_descriptor_diagnostics:
    df_desc_corr = df_desc.reset_index(drop=True)
    numeric_corr_frame = df_desc_corr.apply(pd.to_numeric, errors="coerce")
    y_numeric_corr = pd.to_numeric(y_series_for_corr, errors="coerce")
    valid_target_mask = y_numeric_corr.notna()
    if valid_target_mask.sum() >= 3:
        corr_series = numeric_corr_frame.loc[valid_target_mask].corrwith(
            y_numeric_corr.loc[valid_target_mask],
            axis=0,
            method="pearson",
        )
        corr_series = corr_series.replace([np.inf, -np.inf], np.nan).dropna()
        corr_values = [
            (col, abs(float(corr)), float(corr))
            for col, corr in corr_series.items()
            if np.isfinite(corr)
        ]

corr_values.sort(key=lambda x: x[1], reverse=True)
top_corr = corr_values[:20]

corr_table = pd.DataFrame({
    "№": range(1, len(top_corr) + 1),
    t('corr_table.descriptor'): [c[0] for c in top_corr],
    t('corr_table.abs_corr'): [round(c[1], 3) for c in top_corr],
    t('corr_table.corr'): [round(c[2], 3) for c in top_corr],
    t('corr_table.sign'): ["+" if c[2] >= 0 else "-" for c in top_corr]
})

# ------------------------------------------------------------
# 2.1. Отбор дескрипторов для тепловой карты
# Берём сильные по связи со свойством, но убираем почти дублирующие друг друга.

candidate_desc = [c[0] for c in corr_values]

selected_heatmap_desc = []
max_inter_descriptor_corr = 0.95

for desc in candidate_desc:
    if len(selected_heatmap_desc) >= 15:
        break

    if df_desc_corr is None or desc not in df_desc_corr.columns:
        continue

    if not selected_heatmap_desc:
        selected_heatmap_desc.append(desc)
        continue

    is_too_similar = False

    for selected_desc in selected_heatmap_desc:
        try:
            c_pair = df_desc_corr[desc].corr(df_desc_corr[selected_desc])

            if np.isfinite(c_pair) and abs(c_pair) >= max_inter_descriptor_corr:
                is_too_similar = True
                break

        except Exception:
            pass

    if not is_too_similar:
        selected_heatmap_desc.append(desc)

# Если после фильтра осталось слишком мало, fallback: обычный топ-15.
if len(selected_heatmap_desc) < 2:
    selected_heatmap_desc = candidate_desc[:15]

fig_corr_heat = None

if len(selected_heatmap_desc) >= 2:
    heat_df = df_desc_corr[selected_heatmap_desc].copy()
    heat_df[target_col] = y_series_for_corr.values

    heat_df = heat_df.apply(pd.to_numeric, errors="coerce")
    heat_df = heat_df.replace([np.inf, -np.inf], np.nan)

    corr_matrix = heat_df.corr(method="pearson", numeric_only=True)

    # Для компактности: свойство ставим первым.
    ordered_cols = [target_col] + [c for c in corr_matrix.columns if c != target_col]
    corr_matrix = corr_matrix.loc[ordered_cols, ordered_cols]

    fig_corr_heat, ax_corr_heat = plt.subplots(figsize=(7, 5.5))

    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 6},
        square=True,
        linewidths=0.3,
        cbar_kws={"label": "r"},
        ax=ax_corr_heat
    )

    ax_corr_heat.set_title(t('corr_heatmap.title'))
    ax_corr_heat.tick_params(axis="x", labelrotation=90)
    ax_corr_heat.tick_params(axis="y", labelrotation=0)

    fig_corr_heat.tight_layout()
# ------------------------------------------------------------
# 3. Первая строка: два графика

col_plot_1, col_plot_2 = st.columns(2)

with col_plot_1:
    st.markdown(t('mahalanobis.plot_section_title'))

    if fig_mahal is not None:
        st.pyplot(fig_mahal)
    else:
        st.info(t('mahalanobis.plot_not_built'))

    if mahal_message_type == "warning":
        st.warning(mahal_message)
    elif mahal_message_type == "success":
        st.success(mahal_message)
    else:
        st.info(mahal_message)

with col_plot_2:
    st.markdown(t('corr_heatmap.section_title'))

    if fig_corr_heat is not None:
        st.pyplot(fig_corr_heat)
        st.caption(t('corr_heatmap.caption'))
    else:
        st.info(t('corr_heatmap.insufficient_descriptors'))

# ------------------------------------------------------------
# 4. Вторая строка: две таблицы

col_table_1, col_table_2 = st.columns(2)

with col_table_1:
    st.markdown(t('mahalanobis.outliers_section_title'))

    if mahal_table_for_view is not None and not mahal_table_for_view.empty:
        st.dataframe(
            mahal_table_for_view,
            width="stretch",
            hide_index=True
        )

        with st.expander(t('mahalanobis.interpret_expander'), expanded=False):
            st.markdown(t('mahalanobis.interpret_text'))
    else:
        st.info(t('mahalanobis.outliers_table_empty'))

with col_table_2:
    st.markdown(t('corr_table.section_title'))

    if corr_table is not None and not corr_table.empty:
        st.dataframe(
            corr_table,
            width="stretch",
            hide_index=True
        )
    else:
        st.info(t('corr_table.not_calculated'))

# ------------------------------------------------------------
# 5. Ниже на всю ширину: структуры веществ

if mahal_table_for_view is not None and not mahal_table_for_view.empty:
    show_molecule_grid_from_table(
        table_df=mahal_table_for_view,
        title=t('mahalanobis.structures_title'),
        target_col=t('mahalanobis.col_property', col=target_col),
        smiles_col="SMILES",
        max_molecules=100,
        key_prefix="mahalanobis_outliers_full_width"
    )

# ------------------------------------------------------------------
# Descriptor coverage

descriptor_coverage_view = st.session_state.get("descriptor_coverage_df")
descriptor_coverage_summary_view = st.session_state.get("descriptor_coverage_summary_df")
if isinstance(descriptor_coverage_view, pd.DataFrame) and not descriptor_coverage_view.empty:
    final_col = t("descriptor_coverage.final_column")
    included_count = int(
        descriptor_coverage_view[final_col]
        .astype(str)
        .eq(t("descriptor_coverage.status_included"))
        .sum()
    ) if final_col in descriptor_coverage_view.columns else len(valid_indices or [])
    excluded_count = int(len(descriptor_coverage_view) - included_count)

    with st.expander(t("descriptor_coverage.title"), expanded=excluded_count > 0):
        c_cov_1, c_cov_2, c_cov_3 = st.columns(3)
        c_cov_1.metric(t("descriptor_coverage.metric_total"), len(descriptor_coverage_view))
        c_cov_2.metric(t("descriptor_coverage.metric_included"), included_count)
        c_cov_3.metric(t("descriptor_coverage.metric_excluded"), excluded_count)

        if isinstance(descriptor_coverage_summary_view, pd.DataFrame) and not descriptor_coverage_summary_view.empty:
            st.dataframe(
                _streamlit_safe_table_data(descriptor_coverage_summary_view),
                width="stretch",
                hide_index=True,
            )

        show_descriptor_coverage_details = st.checkbox(
            t("descriptor_coverage.show_details"),
            value=False,
            key="show_descriptor_coverage_details",
        )
        if show_descriptor_coverage_details:
            st.dataframe(
                _streamlit_safe_table_data(descriptor_coverage_view),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption(t("descriptor_coverage.details_deferred"))
        st.download_button(
            t("descriptor_coverage.download"),
            qspr_core.qspr_csv_download_bytes(descriptor_coverage_view),
            "descriptor_coverage.csv",
            "text/csv",
            key="download_descriptor_coverage_csv",
        )

mark_target_extremes_choice = st.checkbox(
    t("target_extremes.mark_checkbox"),
    help=t("target_extremes.mark_help"),
)

X_all_current = X_all
y_all_current = y_all
valid_indices_current = list(valid_indices)
df_desc_current = df_desc

if mark_target_extremes_choice:
    q1, q3 = np.percentile(y_all_current, [25, 75])
    iqr = q3 - q1
    lower_iqr = q1 - 1.5 * iqr
    upper_iqr = q3 + 1.5 * iqr

    std_y = np.std(y_all_current)

    if std_y <= 1e-12:
        z_scores = np.zeros_like(y_all_current)
    else:
        z_scores = np.abs((y_all_current - np.mean(y_all_current)) / std_y)

    outliers_iqr = np.where((y_all_current < lower_iqr) | (y_all_current > upper_iqr))[0]
    outliers_z = np.where(z_scores > 3)[0]
    outlier_iqr_set = set(outliers_iqr.tolist())
    outlier_z_set = set(outliers_z.tolist())
    outliers_any = np.array(sorted(outlier_iqr_set | outlier_z_set), dtype=int)
    outliers_both = np.array(sorted(outlier_iqr_set & outlier_z_set), dtype=int)
    outlier_policy = st.radio(
        t("target_extremes.action_label"),
        ["mark_only", "remove_any", "remove_both", "manual_select"],
        index=0,
        horizontal=True,
        format_func=lambda value: {
            "mark_only": t("target_extremes.action_mark_only"),
            "remove_any": t("target_extremes.action_remove_any"),
            "remove_both": t("target_extremes.action_remove_both"),
            "manual_select": t("target_extremes.action_manual_select"),
        }.get(value, value),
        key="target_extreme_value_policy",
    )
    outliers_all = outliers_any

    if len(outliers_all) > 0:
        marked_rows = []
        for local_pos in outliers_all:
            reasons = []
            if local_pos in outlier_iqr_set:
                reasons.append("IQR")
            if local_pos in outlier_z_set:
                reasons.append("z_score_gt_3")
            source_index = valid_indices_current[int(local_pos)]
            marked_rows.append({
                "local_position": int(local_pos),
                "source_index": source_index,
                "target_value": float(y_all_current[int(local_pos)]),
                "z_score": float(z_scores[int(local_pos)]),
                "reason": "; ".join(reasons),
            })
        marked_outliers_df = pd.DataFrame(marked_rows)
        st.warning(
            t("target_extremes.removal_warning")
        )
        st.dataframe(marked_outliers_df, width="stretch", hide_index=True)
        if outlier_policy == "remove_both":
            removal_candidates = outliers_both
        elif outlier_policy == "manual_select":
            selected_labels = st.multiselect(
                t("target_extremes.rows_to_remove"),
                marked_outliers_df["local_position"].astype(int).tolist(),
                default=[],
                key="manual_target_extreme_rows_to_remove",
            )
            removal_candidates = np.array(sorted(set(map(int, selected_labels))), dtype=int)
        elif outlier_policy == "remove_any":
            removal_candidates = outliers_any
        else:
            removal_candidates = np.array([], dtype=int)
        st.caption(
            t(
                "target_extremes.marked_summary",
                any_count=len(outliers_any),
                both_count=len(outliers_both),
                selected_count=len(removal_candidates),
            )
        )
        confirm_extreme_removal = st.checkbox(
            t("target_extremes.confirm_removal"),
            value=False,
            disabled=len(removal_candidates) == 0,
            key="confirm_remove_marked_target_extremes",
        )
        if confirm_extreme_removal and st.button(
            t("target_extremes.apply_removal"),
            key="apply_remove_marked_target_extremes",
        ):
            keep = np.ones(len(y_all_current), dtype=bool)
            keep[removal_candidates] = False
            new_bundle = {
                "df_desc": df_desc_current.iloc[keep].reset_index(drop=True),
                "X_all": X_all_current[keep],
                "y_all": y_all_current[keep],
                "valid_indices": [
                    valid_indices_current[i]
                    for i in range(len(valid_indices_current))
                    if keep[i]
                ],
                "desc_names": list(desc_names_current),
                "row_positions": [
                    valid_indices_current[i]
                    for i in range(len(valid_indices_current))
                    if keep[i]
                ],
                "source_indices": [],
                "record_ids": [],
                "report": {
                    "descriptor_source_label": st.session_state.get(
                        "descriptor_source_label",
                        st.session_state.get("descriptor_source_code", "rows_filtered"),
                    )
                },
            }
            store_descriptor_bundle(
                new_bundle,
                st.session_state.get("descriptor_source_code", "rows_filtered"),
            )
            st.session_state["last_rows_removed_reason"] = "target_extreme_values_reviewed"
            st.session_state["last_rows_removed_policy"] = outlier_policy
            st.success(t('outliers_remove.removed_success', removed=len(removal_candidates), remaining=int(keep.sum())))
            st.rerun()
    else:
        st.info(t('outliers_remove.no_outliers_to_remove'))

# ------------------------------------------------------------------
# Model training

st.header(t('model_selection.header'))

training_mode = st.radio(
    t("post_descriptor_flow.mode_label"),
    ["single", "compare"],
    horizontal=True,
    key="post_descriptor_training_mode",
    format_func=lambda mode: (
        t("post_descriptor_flow.mode_single")
        if mode == "single"
        else t("post_descriptor_flow.mode_compare")
    ),
)

training_context = {}
if training_mode == "single":
    training_context = render_training_section({
        **globals(),
        **locals(),
        "skip_model_selection_header": True,
        "skip_auto_select_settings": True,
    })
    globals().update(training_context)
else:
    render_model_comparison_section({**globals(), **locals()})
    st.info(t("post_descriptor_flow.compare_mode_info"))
    st.stop()

current_trained_model_name = training_context.get(
    "model_name",
    st.session_state.get("last_model_algorithm", ""),
)
if current_trained_model_name not in st.session_state.get("trained_models", {}):
    st.info(t("post_descriptor_flow.train_first_info"))
    st.stop()

# ------------------------------------------------------------------
# Validation

render_validation_section({**globals(), **locals()})
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# Model diagnostics

if model_name in st.session_state.trained_models:
    render_model_diagnostics_section({**globals(), **locals()})

# Chemical error profiling

render_error_analysis_section({**globals(), **locals()})

# Save verified model

if model_name in st.session_state.trained_models:
    verified_model_data = st.session_state.trained_models[model_name]
    verified_validation_status = qspr_model_validation_status(model_name)
    verified_validation_completed = verified_validation_status in {
        VALIDATION_COMPLETED,
        VALIDATION_ACCEPTABLE,
    }
    if verified_validation_status in {VALIDATION_FAILED, VALIDATION_PARTIAL}:
        st.warning(
            f"Validation status for {model_name}: {verified_validation_status}. "
            "The model can be saved, but it should not be treated as verified."
        )
    render_verified_model_save(
        model_name=model_name,
        model_data=verified_model_data,
        target_col=target_col,
        smiles_col=smiles_col_current,
        descriptor_names=desc_names_current,
        X_train=X_all_current,
        y_train=y_all_current,
        train_smiles=(
            data[smiles_col_current]
            .iloc[list(valid_indices_current)]
            .astype(str)
            .tolist()
        ),
        validation_completed=verified_validation_completed,
        add_log=add_log,
    )

# ------------------------------------------------------------------
# Prognostic model

prognostic_model_core.qspr_show_prognostic_training_section(
    data=data,
    model_name=model_name,
    target_col=target_col,
    smiles_col_current=smiles_col_current,
    desc_names_current=desc_names_current,
    X_all_current=X_all_current,
    y_all_current=y_all_current,
    valid_indices_current=valid_indices_current,
    get_model_params_from_session=get_model_params_from_session,
    add_log=add_log,
)

# ------------------------------------------------------------------
# Final statistics

with st.expander(t("final_stats.expander_title"), expanded=False):
    render_final_statistics_summary({**globals(), **locals()})

# ------------------------------------------------------------------
# Report

render_report_section({**globals(), **locals()})
