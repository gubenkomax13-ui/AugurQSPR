"""Compare row availability for calculated descriptor sources."""
from itertools import combinations
import numpy as np
import pandas as pd


def compare_source_combinations(data, target_col, smiles_col, sources):
    """Return each nonempty source combination and its eligible row positions."""
    if target_col not in data or smiles_col not in data:
        raise ValueError('Target and SMILES columns are required.')
    if len(sources) > 8:
        raise ValueError('At most eight sources can be compared.')
    from modules.qspr_core import qspr_to_numeric
    target = qspr_to_numeric(data[target_col]).to_numpy(dtype=float)
    eligible = {i for i, value in enumerate(target) if np.isfinite(value)}
    limit = set(range(len(data)))
    rows = []
    for size in range(1, len(sources) + 1):
        for names in combinations(sources, size):
            positions = sorted(eligible.intersection(*(set(sources[name]) & limit for name in names)))
            rows.append({'sources': names, 'positions': positions, 'count': len(positions)})
    return rows


def spectral_available_positions(frame, positions):
    """Return rows containing at least one finite per-spectrum descriptor."""
    if frame is None or frame.empty:
        return set()
    if len(frame) != len(positions):
        raise ValueError('Spectral positions and rows must align.')
    cols = [c for c in frame if str(c).upper().startswith(('IR_GRID_', 'IR_BIN_', 'IR_BAND_', 'MASS_GRID_', 'MASS_BIN_', 'MASS_BAND_'))]
    if not cols:
        return set()
    values = frame[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    return {int(pos) for pos, present in zip(positions, np.isfinite(values).any(axis=1)) if present}


def exploratory_only_spectral_sources(frame):
    """Find spectral blocks with finite cohort SVD but no usable per-spectrum features."""
    if frame is None or frame.empty:
        return []
    result = []
    for source in ("IR", "Mass"):
        prefix = source.upper() + "_"
        names = [str(c).upper() for c in frame.columns]
        svd_cols = [c for c, name in zip(frame.columns, names) if name.startswith(prefix + "SVD_")]
        other_cols = [c for c, name in zip(frame.columns, names)
                      if name.startswith(tuple(prefix + k for k in ("GRID_", "BIN_", "BAND_")))]
        def has_finite(columns):
            if not columns:
                return False
            values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            return bool(np.isfinite(values).any())
        if has_finite(svd_cols) and not has_finite(other_cols):
            result.append(source)
    return result
