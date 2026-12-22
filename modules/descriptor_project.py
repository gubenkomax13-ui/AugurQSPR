"""Portable, data-only snapshot of the current Streamlit descriptor project."""

import io
from datetime import date, datetime
import json

import numpy as np
import pandas as pd

from .qspr_core import (
    qspr_descriptor_record_ids, qspr_has_rdkit_charge_features,
    qspr_ipc_version_for_schema, qspr_rdkit_feature_name, qspr_parse_numeric_value,
)

FORMAT = "augur-qspr-descriptor-project"
VERSION = 1
MAX_BYTES = 32 * 1024 * 1024


def _encode(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Project tables must have unique columns.")
    encoded = {
        "columns": frame.columns.tolist(),
        "data": frame.astype(object).where(frame.notna(), None).to_numpy().tolist(),
    }
    date_columns = {name: str(dtype) for name, dtype in frame.dtypes.items()
                    if pd.api.types.is_datetime64_any_dtype(dtype)}
    if date_columns:
        encoded["datetime_columns"] = date_columns
    return encoded


def _json_scalar(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise ValueError(f"Unsupported project value: {type(value).__name__}.")


def _decode(table):
    if not isinstance(table, dict) or not {"columns", "data"} <= table.keys() or (
        table.keys() - {"columns", "data", "datetime_columns"}
    ):
        raise ValueError("Invalid project table.")
    frame = pd.DataFrame(table["data"], columns=table["columns"])
    if not frame.columns.is_unique or not all(isinstance(col, str) for col in frame.columns):
        raise ValueError("Invalid project column names.")
    for name, dtype in table.get("datetime_columns", {}).items():
        expected = pd.api.types.pandas_dtype(dtype)
        if name not in frame or not pd.api.types.is_datetime64_any_dtype(expected):
            raise ValueError("Invalid project datetime column.")
        timezone = getattr(expected, "tz", None)
        dates = pd.to_datetime(frame[name], errors="raise", utc=timezone is not None)
        frame[name] = dates.dt.tz_convert(timezone) if timezone is not None else dates.astype(expected)
    return frame


def _check_target_alignment(data, target_col, positions, target):
    observed = data[target_col].iloc[positions].map(
        lambda value: qspr_parse_numeric_value(value)["value"]
    ).to_numpy(dtype=float)
    if not np.allclose(observed, target, rtol=1e-12, atol=0):
        raise ValueError("The saved dataset target differs from the active model target.")


def _aligned_positions(data, ids):
    positions = {record_id: i for i, record_id in enumerate(qspr_descriptor_record_ids(data))}
    if not ids or len(set(ids)) != len(ids) or any(record_id not in positions for record_id in ids):
        raise ValueError("Descriptor IDs do not align with the project dataset.")
    return [positions[record_id] for record_id in ids]


def save_descriptor_project(data, bundle, *, smiles_col, target_col, descriptor_mode=""):
    positions = _aligned_positions(data, bundle["record_ids"])
    descriptors = bundle["df_desc"]
    target = np.asarray(bundle["y_all"], dtype=float)
    if not isinstance(descriptors, pd.DataFrame) or descriptors.empty or (
        len(descriptors) != len(positions) or target.shape != (len(positions),)
    ):
        raise ValueError("Descriptor project dimensions do not match.")
    if not descriptors.index.equals(pd.RangeIndex(len(positions))):
        raise ValueError("Descriptor rows must be in the verified, zero-based bundle order.")
    if not np.isfinite(target).all():
        raise ValueError("Descriptor project targets must be finite.")
    if positions != list(bundle["valid_indices"]):
        raise ValueError("The active descriptor matrix is out of sync with the dataset.")
    if not target_col or smiles_col not in data:
        raise ValueError("The project must have a selected SMILES and target column.")
    if target_col not in data:
        # Activity transformations can create the effective target outside session.data.
        data = data.copy()
        observed = np.full(len(data), np.nan)
        observed[positions] = bundle["y_all"]
        data[target_col] = observed
    _check_target_alignment(data, target_col, positions, bundle["y_all"])
    diagnostics = bundle.get("rdkit_charge_diagnostics")
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "data": _encode(data),
        "descriptors": _encode(descriptors),
        "target": _encode(pd.DataFrame({"target": target})),
        "record_ids": list(bundle["record_ids"]),
        "diagnostics": _encode(diagnostics) if isinstance(diagnostics, pd.DataFrame) else None,
        "smiles_col": smiles_col,
        "target_col": target_col,
        "descriptor_mode": descriptor_mode,
        "geometry_settings": bundle.get("geometry_settings", {}),
        "source": bundle.get("source_code", "molecular_calculated"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=_json_scalar).encode("utf-8")
    if len(encoded) > MAX_BYTES:
        raise ValueError("Descriptor project exceeds the 32 MiB file limit.")
    return encoded


def load_descriptor_project(content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Descriptor project must be between 1 byte and 32 MiB.")
    payload = json.load(io.BytesIO(content))
    if not isinstance(payload, dict) or payload.get("format") != FORMAT or payload.get("version") != VERSION:
        raise ValueError("Unsupported descriptor project format or version.")
    try:
        data = _decode(payload["data"])
        values = _decode(payload["descriptors"]).apply(pd.to_numeric, errors="raise")
        target = _decode(payload["target"])["target"].to_numpy(dtype=float)
        ids = payload["record_ids"]
        if not isinstance(ids, list) or not all(isinstance(record_id, str) for record_id in ids):
            raise ValueError("Invalid project descriptor record IDs.")
        positions = _aligned_positions(data, ids)
        if values.empty or len(values) != len(target) or len(values) != len(ids):
            raise ValueError("Descriptor project dimensions do not match.")
        if np.isinf(values.to_numpy()).any() or not np.isfinite(target).all():
            raise ValueError("Invalid numeric values in descriptor project.")
        if payload["smiles_col"] not in data or payload["target_col"] not in data:
            raise ValueError("Project dataset is missing the saved SMILES or target column.")
        _check_target_alignment(data, payload["target_col"], positions, target)
        qspr_ipc_version_for_schema(values.columns)
        diagnostics = payload.get("diagnostics")
        if diagnostics is not None:
            diagnostics = _decode(diagnostics)
            if not diagnostics.empty:
                diag_ids = diagnostics["record_id"]
                if diag_ids.duplicated().any() or not diag_ids.isin(qspr_descriptor_record_ids(data)).all():
                    raise ValueError("Descriptor diagnostics do not align with project records.")
                if not diagnostics["blocked_descriptors"].map(lambda value: isinstance(value, dict)).all():
                    raise ValueError("Malformed blocked-descriptor diagnostics.")
                positions_by_id = {record_id: pos for pos, record_id in enumerate(qspr_descriptor_record_ids(data))}
                diagnostics["row_position"] = diag_ids.map(positions_by_id)
        if qspr_has_rdkit_charge_features(values.columns):
            if not isinstance(diagnostics, pd.DataFrame) or "record_id" not in diagnostics:
                raise ValueError("This descriptor project is missing RDKit charge provenance.")
            if not set(ids).issubset(diagnostics["record_id"]):
                raise ValueError("Some project records are missing RDKit charge provenance.")
        if isinstance(diagnostics, pd.DataFrame) and not diagnostics.empty:
            blocked_by_id = diagnostics.set_index("record_id")["blocked_descriptors"].to_dict()
            for pos, record_id in enumerate(ids):
                blocked = blocked_by_id.get(record_id, {})
                for col_index, name in enumerate(values.columns):
                    if name in blocked or qspr_rdkit_feature_name(name) in blocked:
                        values.iat[pos, col_index] = np.nan
    except (TypeError, KeyError, AttributeError, OverflowError) as error:
        raise ValueError("Malformed descriptor project.") from error

    bundle = {
        "df_desc": values, "X_all": values.to_numpy(dtype=float), "y_all": target,
        "valid_indices": positions, "row_positions": positions, "record_ids": ids,
        "source_indices": data.iloc[positions].get("source_index", pd.Series(positions)).tolist(),
        "desc_names": values.columns.tolist(), "rdkit_charge_diagnostics": diagnostics,
        "geometry_settings": payload.get("geometry_settings", {}),
    }
    return data, bundle, {
        key: payload[key] for key in ("smiles_col", "target_col", "descriptor_mode", "source")
    }


def restore_descriptor_project_session(st, data, bundle, settings, *, reset, store, dataset_signature):
    """Install a validated snapshot without allowing a stale upload to replace it."""
    reset()
    state = st.session_state
    state.data = data
    state.uploaded_file_name = "augur-descriptor-project.json"
    state.uploaded_file_size = 0
    state.dataset_signature = dataset_signature(data, file_name=state.uploaded_file_name, file_size=0)
    state.smiles_col = settings["smiles_col"]
    state.smiles_col_current = settings["smiles_col"]
    state.target_col = settings["target_col"]
    state.target_col_select = settings["target_col"]
    state.descriptor_calculation_mode = settings["descriptor_mode"]
    state.descriptor_project_restored = True
    state.dataset_upload_generation = state.get("dataset_upload_generation", 0) + 1
    state.pop("descriptor_fold_audit", None)
    store(bundle, settings["source"])
    st.rerun()


def render_descriptor_project_controls(st, on_restore):
    with st.expander("Descriptor project"):
        st.caption("The file contains the dataset, descriptor matrix and diagnostics. Save trained models separately.")
        data = st.session_state.get("data")
        bundle = st.session_state.get("descriptor_bundle")
        if data is not None and bundle:
            try:
                snapshot = save_descriptor_project(
                    data, bundle,
                    smiles_col=st.session_state.get("smiles_col", "SMILES"),
                    target_col=st.session_state.get("target_col", ""),
                    descriptor_mode=st.session_state.get("descriptor_calculation_mode", ""),
                )
            except ValueError as error:
                st.warning(str(error))
            else:
                st.download_button(
                    "Save descriptor project", snapshot, "augur-descriptor-project.json",
                    "application/json", key="save_descriptor_project",
                )
        uploaded = st.file_uploader(
            "Descriptor project file", type=["json"], key="descriptor_project_upload",
        )
        if st.button("Restore descriptor project", key="restore_descriptor_project", disabled=uploaded is None):
            try:
                restored = load_descriptor_project(uploaded.getvalue())
            except (ValueError, UnicodeError) as error:
                st.error(f"Descriptor project could not be restored: {error}")
            else:
                on_restore(*restored)
